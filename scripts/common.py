from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np
import pandas as pd


def fail(message: str) -> None:
    print(json.dumps({"error": message}), file=sys.stderr)
    raise SystemExit(2)


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def emit(result: dict) -> None:
    print(json.dumps(clean(result), indent=2))


def add_input_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--csv", required=True, help="Path to the CSV file")
    parser.add_argument("--treatment-col", required=True, help="Column with 1 for treated, 0 for control")
    parser.add_argument("--dropna", action="store_true", help="Drop rows with missing values in the used columns")
    parser.add_argument("--unit-col", help="Column that names the user, when a user can have several rows")


def add_per_unit_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--per-unit",
        choices=["sum", "mean", "max"],
        help="With --unit-col: how a user's rows become one outcome. max means 'converted at least once'",
    )
    parser.add_argument(
        "--denominator-col",
        help="For a ratio of totals such as clicks per page view: the column to divide the outcome by",
    )


def one_row_per_unit(
    df: pd.DataFrame, unit_col: str, treatment_col: str, outcome_col: str | None = None, per_unit: str | None = None,
    denominator_col: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Several rows of one user are not independent. Counting them as such makes every interval too narrow."""
    if denominator_col:
        if per_unit not in (None, "sum"):
            fail("--denominator-col divides totals, so a user's rows are always summed. Leave --per-unit out.")
        per_unit = "sum"
    if outcome_col and not per_unit:
        fail("--unit-col also needs --per-unit sum, mean or max: how should a user's rows become one outcome?")
    groups = df.groupby(unit_col, sort=False)
    crossed = int((groups[treatment_col].nunique() > 1).sum())
    if crossed:
        fail(f"{crossed} user(s) in '{unit_col}' have rows in both arms. Find out why before reading any effect.")
    covariates = [c for c in df.columns if c not in (unit_col, treatment_col, outcome_col, denominator_col)]
    how = {treatment_col: "first", **{c: "mean" for c in covariates}}
    if outcome_col:
        how[outcome_col] = per_unit
    if denominator_col:
        how[denominator_col] = "sum"
    units = groups.agg(how).reset_index(drop=True)
    info = {"units": len(units), "max_rows_per_unit": int(groups.size().max())}
    if outcome_col:
        info["outcome_per_unit"] = per_unit
    if covariates:
        info["covariates_that_vary_within_a_unit"] = [c for c in covariates if (groups[c].nunique() > 1).any()]
    return units, info


def split_columns(text: str | None) -> list[str]:
    if not text:
        return []
    return [part.strip() for part in text.split(",") if part.strip()]


def load_frame(
    path: str, columns: list[str], dropna: bool = False, unit_col: str | None = None
) -> tuple[pd.DataFrame, dict]:
    if unit_col in columns:
        fail(f"'{unit_col}' cannot be the user column and an analysis column at the same time")
    numeric = list(dict.fromkeys(columns))
    columns = [*numeric, unit_col] if unit_col else numeric
    try:
        header = list(pd.read_csv(path, nrows=0).columns)
    except FileNotFoundError:
        fail(f"File not found: {path}")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        fail(f"Could not read the CSV: {error}")
    missing = [c for c in columns if c not in header]
    if missing:
        fail(f"Columns not found in the CSV: {missing}. Available columns: {header}")
    # Read as text, so that the users 7 and 007 stay two users.
    df = pd.read_csv(path, usecols=columns, dtype={unit_col: str} if unit_col else None)
    rows_read = len(df)
    if rows_read == 0:
        fail("The CSV has no rows")
    non_numeric = [c for c in numeric if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        fail(f"Columns must be numeric: {non_numeric}. Encode categories as 0/1 columns first, leaving one level out.")
    rows_missing = int(df.isna().any(axis=1).sum())
    if rows_missing and not dropna:
        fail(f"{rows_missing} rows have missing values in the used columns. Fix them or pass --dropna.")
    if rows_missing:
        df = df.dropna()
    return df.reset_index(drop=True), {"rows_read": rows_read, "rows_dropped": rows_missing if dropna else 0}


def treatment_array(df: pd.DataFrame, column: str) -> np.ndarray:
    values = df[column].to_numpy()
    if not np.isin(values, [0, 1]).all():
        fail(f"{column} must contain only 0 and 1")
    t = values.astype(int)
    if t.min() == t.max():
        fail("Both treatment and control rows are required")
    return t
