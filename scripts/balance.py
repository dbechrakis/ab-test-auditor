from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats

import common

SMD_THRESHOLD = 0.1


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def covariate_balance(
    df: pd.DataFrame,
    treatment_col: str,
    covariates: list[str],
    alpha: float = 0.05,
    smd_threshold: float = SMD_THRESHOLD,
) -> dict:
    if not covariates:
        raise ValueError("Provide at least one covariate")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    treated = df[df[treatment_col] == 1]
    control = df[df[treatment_col] == 0]
    if len(treated) < 2 or len(control) < 2:
        raise ValueError("Each arm needs at least two rows")
    raw = []
    for name in covariates:
        a = treated[name].to_numpy(float)
        b = control[name].to_numpy(float)
        pooled_sd = float(np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2))
        smd = float((a.mean() - b.mean()) / pooled_sd) if pooled_sd > 0 else 0.0
        p_value = 1.0 if pooled_sd == 0 else float(stats.ttest_ind(a, b, equal_var=False).pvalue)
        raw.append((name, float(a.mean()), float(b.mean()), smd, p_value))
    adjusted = benjamini_hochberg([r[4] for r in raw])
    rows = [
        {
            "covariate": name,
            "mean_treated": mean_t,
            "mean_control": mean_c,
            "smd": smd,
            "p_value": p_value,
            "p_value_fdr": float(p_adj),
            "over_threshold": bool(abs(smd) > smd_threshold),
            "significant_after_fdr": bool(p_adj < alpha),
        }
        for (name, mean_t, mean_c, smd, p_value), p_adj in zip(raw, adjusted)
    ]
    return {
        "check": "covariate_balance",
        "n_treated": len(treated),
        "n_control": len(control),
        "smd_threshold": smd_threshold,
        "alpha": alpha,
        "max_abs_smd": max(abs(r["smd"]) for r in rows),
        "covariates_over_threshold": sum(r["over_threshold"] for r in rows),
        "covariates_significant_after_fdr": sum(r["significant_after_fdr"] for r in rows),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Covariate balance between treatment and control")
    common.add_input_args(parser)
    parser.add_argument("--covariates", required=True, help="Comma-separated numeric columns")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--smd-threshold", type=float, default=SMD_THRESHOLD)
    args = parser.parse_args()
    covariates = common.split_columns(args.covariates)
    df, info = common.load_frame(args.csv, [args.treatment_col, *covariates], args.dropna, args.unit_col)
    common.treatment_array(df, args.treatment_col)
    if args.unit_col:
        df, units = common.one_row_per_unit(df, args.unit_col, args.treatment_col)
        info.update(units)
    try:
        result = covariate_balance(df, args.treatment_col, covariates, args.alpha, args.smd_threshold)
    except ValueError as error:
        common.fail(str(error))
    result.update(info)
    common.emit(result)


if __name__ == "__main__":
    main()
