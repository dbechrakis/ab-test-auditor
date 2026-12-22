from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd
from scipy import stats

import common


MAX_LOG_LIFT_WIDTH = math.log(1000)  # an interval that spans a factor of 1000 on each side


def raw_effect(y: np.ndarray, t: np.ndarray, alpha: float = 0.05) -> dict:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    treated = y[t == 1].astype(float)
    control = y[t == 0].astype(float)
    n_t, n_c = len(treated), len(control)
    if n_t < 2 or n_c < 2:
        raise ValueError("Each arm needs at least two rows")
    mean_t, mean_c = float(treated.mean()), float(control.mean())
    var_t, var_c = float(treated.var(ddof=1)), float(control.var(ddof=1))
    effect = mean_t - mean_c
    se = math.sqrt(var_t / n_t + var_c / n_c)
    z_crit = float(stats.norm.ppf(1 - alpha / 2))
    z = effect / se if se > 0 else 0.0
    result = {
        "n_treated": n_t,
        "n_control": n_c,
        "mean_treated": mean_t,
        "mean_control": mean_c,
        "effect": effect,
        "std_error": se,
        "ci_low": effect - z_crit * se,
        "ci_high": effect + z_crit * se,
        "confidence_level": 1 - alpha,
        "z_statistic": z,
        "p_value": float(2 * stats.norm.sf(abs(z))),
        "relative_lift": None,
        "relative_lift_ci_low": None,
        "relative_lift_ci_high": None,
    }
    if mean_t > 0 and mean_c > 0:
        ratio = mean_t / mean_c
        se_log = math.sqrt(var_t / (n_t * mean_t**2) + var_c / (n_c * mean_c**2))
        # With a mean close to zero a relative lift says nothing and its interval can overflow, so it is left out.
        if z_crit * se_log < MAX_LOG_LIFT_WIDTH:
            result["relative_lift"] = ratio - 1
            result["relative_lift_ci_low"] = ratio * math.exp(-z_crit * se_log) - 1
            result["relative_lift_ci_high"] = ratio * math.exp(z_crit * se_log) - 1
    return result


def linearized_ratio(num: np.ndarray, den: np.ndarray, t: np.ndarray) -> np.ndarray:
    """One value per user whose mean in each arm is that arm's ratio of totals.

    Users with more page views weigh more in clicks / page views, so the ratio is not a mean over users and
    its plain standard error is wrong. The variance of these values gives the delta-method standard error.
    """
    num, den = num.astype(float), den.astype(float)
    if (den < 0).any():
        raise ValueError("The denominator must not be negative")
    out = np.empty(len(num))
    for arm in (0, 1):
        rows = t == arm
        total = den[rows].sum()
        if total == 0:
            raise ValueError("The denominator adds up to zero in one of the arms")
        ratio = num[rows].sum() / total
        out[rows] = ratio + (num[rows] - ratio * den[rows]) / den[rows].mean()
    return out


COLLINEAR_TOLERANCE = 1e-8


def refuse_collinear(x: np.ndarray, t: np.ndarray, names: list[str]) -> None:
    """Raise if a covariate is constant, or an exact linear combination of earlier ones, within an arm.

    The adjusted model fits separate slopes in each arm, so it has one solution only when the
    covariates are linearly independent in both. A near-singular matrix does not make numpy raise,
    it returns wrong numbers, so this is checked before anything is estimated.
    """
    for arm, label in ((1, "treated"), (0, "control")):
        rows = x[t == arm]
        basis = np.empty((len(rows), 0))
        for j, name in enumerate(names):
            if np.ptp(rows[:, j]) == 0:
                raise ValueError(f"Covariate '{name}' is constant among {label} rows. Remove it.")
            column = rows[:, j] - rows[:, j].mean()
            column = column / np.linalg.norm(column)
            for _ in range(2):  # the second pass removes the rounding error left by the first
                column = column - basis @ (basis.T @ column)
            size = np.linalg.norm(column)
            if size < COLLINEAR_TOLERANCE:
                raise ValueError(
                    f"Covariate '{name}' is an exact combination of the covariates before it among {label} rows. "
                    "Remove it. For a category encoded as 0/1 columns, leave one level out."
                )
            basis = np.column_stack([basis, column / size])


def adjusted_effect(
    y: np.ndarray, t: np.ndarray, x: np.ndarray, alpha: float = 0.05, names: list[str] | None = None
) -> dict:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    y = y.astype(float)
    t = t.astype(float)
    n = len(y)
    k = 2 + 2 * x.shape[1]
    if min((t == 1).sum(), (t == 0).sum()) <= x.shape[1] + 1:
        raise ValueError("Not enough rows in each arm for this many covariates")
    refuse_collinear(x, t, names or [f"column {j + 1}" for j in range(x.shape[1])])
    # Rescaling a covariate does not change the effect, and it keeps the solve accurate when units differ widely.
    centered = (x - x.mean(axis=0)) / x.std(axis=0)
    design = np.column_stack([np.ones(n), t, centered, centered * t[:, None]])
    q, r = np.linalg.qr(design)
    r_inv = np.linalg.inv(r)
    beta = r_inv @ (q.T @ y)
    resid = y - design @ beta
    weighted = q * resid[:, None]
    cov = r_inv @ (weighted.T @ weighted) @ r_inv.T * (n / (n - k))
    effect = float(beta[1])
    se = float(np.sqrt(cov[1, 1]))
    z_crit = float(stats.norm.ppf(1 - alpha / 2))
    z = effect / se if se > 0 else 0.0
    treated, control = y[t == 1], y[t == 0]
    raw = float(treated.mean() - control.mean())
    raw_se = float(np.sqrt(treated.var(ddof=1) / len(treated) + control.var(ddof=1) / len(control)))
    return {
        "n": n,
        "n_covariates": x.shape[1],
        "adjusted_effect": effect,
        "std_error": se,
        "ci_low": effect - z_crit * se,
        "ci_high": effect + z_crit * se,
        "confidence_level": 1 - alpha,
        "p_value": float(2 * stats.norm.sf(abs(z))),
        "unadjusted_effect": raw,
        "unadjusted_std_error": raw_se,
        "adjusted_minus_unadjusted": effect - raw,
        "variance_reduction": 1 - (se / raw_se) ** 2 if raw_se > 0 else 0.0,
    }


def analyze(
    df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    covariates: list[str],
    alpha: float = 0.05,
    denominator_col: str | None = None,
) -> dict:
    t = df[treatment_col].to_numpy().astype(int)
    y = df[outcome_col].to_numpy()
    outcome = outcome_col
    if denominator_col:
        y = linearized_ratio(y, df[denominator_col].to_numpy(), t)
        outcome = f"total {outcome_col} / total {denominator_col}"
    result = {"check": "effect", "outcome": outcome, "raw": raw_effect(y, t, alpha)}
    if covariates:
        result["adjusted"] = adjusted_effect(y, t, df[covariates].to_numpy(float), alpha, covariates)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Raw and covariate-adjusted treatment effect")
    common.add_input_args(parser)
    common.add_per_unit_arg(parser)
    parser.add_argument("--outcome-col", required=True, help="Numeric outcome, binary or continuous")
    parser.add_argument("--covariates", help="Comma-separated numeric pre-treatment columns")
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()
    covariates = common.split_columns(args.covariates)
    outcomes = [c for c in (args.outcome_col, args.denominator_col) if c]
    df, info = common.load_frame(args.csv, [args.treatment_col, *outcomes, *covariates], args.dropna, args.unit_col)
    common.treatment_array(df, args.treatment_col)
    if args.unit_col:
        df, units = common.one_row_per_unit(
            df, args.unit_col, args.treatment_col, args.outcome_col, args.per_unit, args.denominator_col
        )
        info.update(units)
    try:
        result = analyze(df, args.treatment_col, args.outcome_col, covariates, args.alpha, args.denominator_col)
    except ValueError as error:
        common.fail(str(error))
    result.update(info)
    common.emit(result)


if __name__ == "__main__":
    main()
