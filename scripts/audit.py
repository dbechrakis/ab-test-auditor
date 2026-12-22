from __future__ import annotations

import argparse

import common
from balance import covariate_balance
from effect import analyze
from srm import sample_ratio_check
from verdict import verdict


def run_audit(
    df,
    treatment_col: str,
    outcome_col: str,
    covariates: list[str],
    expected_share: float = 0.5,
    alpha: float = 0.05,
    one_row_per_user: bool = False,
    denominator_col: str | None = None,
) -> dict:
    t = df[treatment_col].to_numpy().astype(int)
    result = {
        "srm": sample_ratio_check(int((t == 1).sum()), int((t == 0).sum()), expected_share),
        "effect": analyze(df, treatment_col, outcome_col, covariates, alpha, denominator_col),
    }
    if covariates:
        result["balance"] = covariate_balance(df, treatment_col, covariates, alpha)
    return {"verdict": verdict(result["srm"], result["effect"], result.get("balance"), one_row_per_user), **result}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the sample ratio, balance and effect checks together")
    common.add_input_args(parser)
    common.add_per_unit_arg(parser)
    parser.add_argument("--outcome-col", required=True)
    parser.add_argument("--covariates", help="Comma-separated numeric pre-treatment columns")
    parser.add_argument("--expected-share", type=float, default=0.5)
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
        result = run_audit(
            df,
            args.treatment_col,
            args.outcome_col,
            covariates,
            args.expected_share,
            args.alpha,
            one_row_per_user=bool(args.unit_col),
            denominator_col=args.denominator_col,
        )
    except ValueError as error:
        common.fail(str(error))
    result["input"] = info
    common.emit(result)


if __name__ == "__main__":
    main()
