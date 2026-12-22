from __future__ import annotations

import argparse

from scipy import stats

import common


def sample_ratio_check(
    n_treated: int, n_control: int, expected_share: float = 0.5, alpha: float = 0.001
) -> dict:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if not 0 < expected_share < 1:
        raise ValueError("expected_share must be between 0 and 1")
    total = n_treated + n_control
    if total == 0:
        raise ValueError("No rows to check")
    expected = [total * expected_share, total * (1 - expected_share)]
    chi2, p_value = stats.chisquare([n_treated, n_control], f_exp=expected)
    return {
        "check": "sample_ratio",
        "n_treated": int(n_treated),
        "n_control": int(n_control),
        "observed_share_treated": n_treated / total,
        "expected_share_treated": expected_share,
        "chi2_statistic": float(chi2),
        "p_value": float(p_value),
        "alpha": alpha,
        "mismatch": bool(p_value < alpha),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample ratio mismatch check")
    common.add_input_args(parser)
    parser.add_argument("--expected-share", type=float, default=0.5, help="Planned share of treated users")
    parser.add_argument("--alpha", type=float, default=0.001)
    args = parser.parse_args()
    df, info = common.load_frame(args.csv, [args.treatment_col], args.dropna, args.unit_col)
    common.treatment_array(df, args.treatment_col)
    if args.unit_col:
        df, units = common.one_row_per_unit(df, args.unit_col, args.treatment_col)
        info.update(units)
    t = common.treatment_array(df, args.treatment_col)
    try:
        result = sample_ratio_check(int((t == 1).sum()), int((t == 0).sum()), args.expected_share, args.alpha)
    except ValueError as error:
        common.fail(str(error))
    result.update(info)
    common.emit(result)


if __name__ == "__main__":
    main()
