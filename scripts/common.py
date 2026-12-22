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


def split_columns(text: str | None) -> list[str]:
    if not text:
        return []
    return [part.strip() for part in text.split(",") if part.strip()]


def load_frame(path: str, columns: list[str], dropna: bool = False) -> tuple[pd.DataFrame, dict]:
    columns = list(dict.fromkeys(columns))
    try:
        header = list(pd.read_csv(path, nrows=0).columns)
    except FileNotFoundError:
        fail(f"File not found: {path}")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        fail(f"Could not read the CSV: {error}")
    missing = [c for c in columns if c not in header]
    if missing:
        fail(f"Columns not found in the CSV: {missing}. Available columns: {header}")
    df = pd.read_csv(path, usecols=columns)
    rows_read = len(df)
    if rows_read == 0:
        fail("The CSV has no rows")
    non_numeric = [c for c in columns if not pd.api.types.is_numeric_dtype(df[c])]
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
