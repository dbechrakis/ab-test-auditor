from __future__ import annotations

import argparse
import math

from scipy import optimize, stats

import common


def _check_rate(name: str, value: float) -> None:
    if not 0 < value < 1:
        raise ValueError(f"{name} must be strictly between 0 and 1")


def _check_design(alpha: float, power: float, treated_share: float) -> None:
    _check_rate("alpha", alpha)
    _check_rate("power", power)
    _check_rate("treated_share", treated_share)


def _total_n(p0: float, p1: float, alpha: float, power: float, share: float) -> float:
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_power = stats.norm.ppf(power)
    pooled = share * p1 + (1 - share) * p0
    null_sd = math.sqrt(pooled * (1 - pooled) * (1 / share + 1 / (1 - share)))
    alt_sd = math.sqrt(p1 * (1 - p1) / share + p0 * (1 - p0) / (1 - share))
    return (z_alpha * null_sd + z_power * alt_sd) ** 2 / (p1 - p0) ** 2


def _result(mode: str, p0: float, p1: float, alpha: float, power: float, share: float, n_t: int, n_c: int) -> dict:
    return {
        "mode": mode,
        "baseline_rate": p0,
        "treated_rate": p1,
        "absolute_effect": p1 - p0,
        "relative_effect": (p1 - p0) / p0,
        "alpha": alpha,
        "power": power,
        "treated_share": share,
        "n_total": n_t + n_c,
        "n_treated": n_t,
        "n_control": n_c,
    }


def required_sample_size(
    baseline_rate: float,
    relative_lift: float | None = None,
    absolute_lift: float | None = None,
    alpha: float = 0.05,
    power: float = 0.8,
    treated_share: float = 0.5,
) -> dict:
    _check_design(alpha, power, treated_share)
    _check_rate("baseline_rate", baseline_rate)
    if (relative_lift is None) == (absolute_lift is None):
        raise ValueError("Provide exactly one of relative_lift or absolute_lift")
    delta = absolute_lift if absolute_lift is not None else baseline_rate * relative_lift
    if delta == 0:
        raise ValueError("The effect must be non-zero")
    treated_rate = baseline_rate + delta
    _check_rate("treated rate", treated_rate)
    n_float = _total_n(baseline_rate, treated_rate, alpha, power, treated_share)
    n_t = math.ceil(n_float * treated_share)
    n_c = math.ceil(n_float * (1 - treated_share))
    return _result("required_sample_size", baseline_rate, treated_rate, alpha, power, treated_share, n_t, n_c)


def minimum_detectable_effect(
    baseline_rate: float,
    n_total: int,
    alpha: float = 0.05,
    power: float = 0.8,
    treated_share: float = 0.5,
) -> dict:
    _check_design(alpha, power, treated_share)
    _check_rate("baseline_rate", baseline_rate)
    if n_total < 10:
        raise ValueError("n_total must be at least 10")

    def gap(delta: float) -> float:
        return _total_n(baseline_rate, baseline_rate + delta, alpha, power, treated_share) - n_total

    upper = (1 - baseline_rate) * 0.999999
    if gap(upper) > 0:
        raise ValueError("The sample is too small to detect any effect up to 100%")
    delta = optimize.brentq(gap, 1e-12, upper, xtol=1e-14)
    n_t = math.ceil(n_total * treated_share)
    return _result(
        "minimum_detectable_effect",
        baseline_rate,
        baseline_rate + delta,
        alpha,
        power,
        treated_share,
        n_t,
        int(n_total) - n_t,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample size and minimum detectable effect for a conversion-rate test")
    sub = parser.add_subparsers(dest="mode", required=True)
    size = sub.add_parser("sample-size", help="Users needed to detect a given lift")
    size.add_argument("--baseline-rate", type=float, required=True)
    size.add_argument("--relative-lift", type=float)
    size.add_argument("--absolute-lift", type=float)
    mde = sub.add_parser("mde", help="Smallest lift detectable with a given sample")
    mde.add_argument("--baseline-rate", type=float, required=True)
    mde.add_argument("--n-total", type=int, required=True)
    for p in (size, mde):
        p.add_argument("--alpha", type=float, default=0.05)
        p.add_argument("--power", type=float, default=0.8)
        p.add_argument("--treated-share", type=float, default=0.5)
    args = parser.parse_args()
    try:
        if args.mode == "sample-size":
            result = required_sample_size(
                args.baseline_rate, args.relative_lift, args.absolute_lift, args.alpha, args.power, args.treated_share
            )
        else:
            result = minimum_detectable_effect(
                args.baseline_rate, args.n_total, args.alpha, args.power, args.treated_share
            )
    except ValueError as error:
        common.fail(str(error))
    common.emit(result)


if __name__ == "__main__":
    main()
