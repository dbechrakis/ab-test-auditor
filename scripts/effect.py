from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd
from scipy import stats

import common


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
        result["relative_lift"] = ratio - 1
        result["relative_lift_ci_low"] = ratio * math.exp(-z_crit * se_log) - 1
        result["relative_lift_ci_high"] = ratio * math.exp(z_crit * se_log) - 1
    return result


def adjusted_effect(
    y: np.ndarray, t: np.ndarray, x: np.ndarray, alpha: float = 0.05
) -> dict:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    y = y.astype(float)
    t = t.astype(float)
    n = len(y)
    centered = x - x.mean(axis=0)
    design = np.column_stack([np.ones(n), t, centered, centered * t[:, None]])
    k = design.shape[1]
    if n <= k + 1:
        raise ValueError("Not enough rows for this many covariates")
    gram = design.T @ design
    try:
        gram_inv = np.linalg.inv(gram)
    except np.linalg.LinAlgError:
        raise ValueError("The covariates are collinear. Remove duplicated or constant columns.")
    beta = gram_inv @ (design.T @ y)
    resid = y - design @ beta
    weighted = design * resid[:, None]
    meat = weighted.T @ weighted
    cov = gram_inv @ meat @ gram_inv * (n / (n - k))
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
) -> dict:
    t = df[treatment_col].to_numpy().astype(int)
    y = df[outcome_col].to_numpy()
    result = {"check": "effect", "outcome": outcome_col, "raw": raw_effect(y, t, alpha)}
    if covariates:
        result["adjusted"] = adjusted_effect(y, t, df[covariates].to_numpy(float), alpha)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Raw and covariate-adjusted treatment effect")
    common.add_input_args(parser)
    parser.add_argument("--outcome-col", required=True, help="Numeric outcome, binary or continuous")
    parser.add_argument("--covariates", help="Comma-separated numeric pre-treatment columns")
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()
    covariates = common.split_columns(args.covariates)
    df, info = common.load_frame(args.csv, [args.treatment_col, args.outcome_col, *covariates], args.dropna)
    common.treatment_array(df, args.treatment_col)
    try:
        result = analyze(df, args.treatment_col, args.outcome_col, covariates, args.alpha)
    except ValueError as error:
        common.fail(str(error))
    result.update(info)
    common.emit(result)


if __name__ == "__main__":
    main()
