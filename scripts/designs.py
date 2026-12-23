"""Simulate three designs for when a plain A/B test does not fit, and what each one costs.

clusters    whole groups (cities, shops) get one arm, because people in a group affect each other
switchback  the whole market switches between the arms over time, because everyone shares it
bandit      traffic moves towards the arm that is winning, because losing sales during the test hurts
"""

from __future__ import annotations

import argparse
import math

import numpy as np
from scipy import signal, stats

import common


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _check_common(alpha: float, n_sims: int) -> None:
    _check(0 < alpha < 1, "alpha must be between 0 and 1")
    _check(n_sims >= 100, "Use at least 100 simulations")


def _rates(baseline_rate: float, relative_lift: float) -> tuple[float, float]:
    treated = baseline_rate * (1 + relative_lift)
    _check(0 < baseline_rate < 1 and 0 < treated < 1, "Rates must stay strictly between 0 and 1")
    return baseline_rate, treated


def _z_test(wins_a: np.ndarray, n_a, wins_b: np.ndarray, n_b) -> np.ndarray:
    """z of the difference in two conversion rates, as if every user were independent."""
    a, b = wins_a / n_a, wins_b / n_b
    se = np.sqrt(a * (1 - a) / n_a + b * (1 - b) / n_b)
    return np.divide(b - a, se, out=np.zeros_like(se), where=se > 0)


# Groups


def groups_needed(p0: float, p1: float, size: int, icc: float, alpha: float, power: float) -> int:
    """Groups per arm for a t test on group rates. The spread of a group's rate has a part that size cannot shrink."""
    variance = sum(p * (1 - p) * (1 + (size - 1) * icc) / size for p in (p0, p1))
    n = 2
    while True:
        df = 2 * n - 2
        shift = abs(p1 - p0) / math.sqrt(variance / n)
        if stats.nct.sf(stats.t.ppf(1 - alpha / 2, df), df, shift) >= power:
            return n
        n += max(1, n // 200)
        _check(n < 200_000, "This needs more than 200,000 groups per arm. Look for a larger effect or another design.")


def clusters(
    baseline_rate: float, relative_lift: float, cluster_size: int, icc: float, clusters_per_arm: int | None = None,
    alpha: float = 0.05, power: float = 0.8, n_sims: int = 2000, seed: int = 42,
) -> dict:
    _check_common(alpha, n_sims)
    _check(0 < power < 1, "power must be between 0 and 1")
    _check(cluster_size >= 2, "cluster-size must be at least 2")
    _check(0 < icc < 1, "icc must be between 0 and 1")
    _check(relative_lift != 0, "relative-lift is the effect to plan for, so it cannot be 0")
    p0, p1 = _rates(baseline_rate, relative_lift)
    needed = groups_needed(p0, p1, cluster_size, icc, alpha, power)
    n = clusters_per_arm or needed
    _check(n >= 2, "Use at least 2 groups per arm")
    _check(n * n_sims <= 50_000_000, "Too many groups to simulate. Lower --sims.")
    rng = np.random.default_rng(seed)
    strength = (1 - icc) / icc  # a beta distribution with this strength gives exactly this ICC

    def arm(p: float) -> np.ndarray:
        return rng.binomial(cluster_size, rng.beta(p * strength, (1 - p) * strength, (n_sims, n)))

    found = {}
    for name, treated in (("false_positive_rate", p0), ("power", p1)):
        a, b = arm(p0), arm(treated)
        by_user = np.abs(_z_test(a.sum(1), n * cluster_size, b.sum(1), n * cluster_size)) >= stats.norm.ppf(1 - alpha / 2)
        spread = np.sqrt((a.var(1, ddof=1) + b.var(1, ddof=1)) / n) / cluster_size
        gap = (b.mean(1) - a.mean(1)) / cluster_size
        t = np.divide(gap, spread, out=np.zeros_like(gap), where=spread > 0)
        by_group = np.abs(t) >= stats.t.ppf(1 - alpha / 2, 2 * n - 2)
        found[name] = {"counting_users": by_user.mean(), "counting_groups": by_group.mean()}
    return {
        "check": "clusters",
        "reading": "counting_groups is the valid analysis. counting_users shows what happens when the groups are ignored, "
        "so its power is not real power.",
        "baseline_rate": p0, "treated_rate": p1, "cluster_size": cluster_size, "icc": icc,
        "design_effect": 1 + (cluster_size - 1) * icc,
        "groups_needed_per_arm": needed, "users_needed_per_arm": needed * cluster_size,
        "simulated_groups_per_arm": n, "alpha": alpha, "target_power": power,
        **found, "n_sims": n_sims, "seed": seed, "monte_carlo_se_max": 0.5 / math.sqrt(n_sims),
    }


# Switchback


def _switchback_hours(
    rng, p0: float, lift: float, days: int, period: int, users_per_hour: int, half_life: float, noise: float,
    memory: float, n_sims: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Conversions per hour and the arm of each hour. Periods come in pairs, and a coin gives each pair its order."""
    hours = days * 24
    pairs = hours // (2 * period)
    first = rng.integers(0, 2, (n_sims, pairs))
    arm = np.repeat(np.stack([first, 1 - first], axis=2).reshape(n_sims, -1), period, axis=1)
    hours = arm.shape[1]
    keep = 0.5 ** (1 / half_life) if half_life > 0 else 0.0
    # Share of the full effect that is present: it builds up and fades instead of jumping
    start = keep * (1 - arm[:, :1])
    present = signal.lfilter([1 - keep], [1, -keep], arm.astype(float), axis=1, zi=start)[0]
    shocks = rng.normal(0, noise * math.sqrt(1 - memory**2), (n_sims, hours))
    shocks[:, 0] = rng.normal(0, noise, n_sims)
    market = signal.lfilter([1.0], [1, -memory], shocks, axis=1)
    rate = np.clip(p0 * np.exp(market - noise**2 / 2) * (1 + lift * present), 0, 1)
    return rng.binomial(users_per_hour, rate), arm


def _switchback_tests(wins: np.ndarray, arm: np.ndarray, period: int, users: int, washout: int, alpha: float) -> dict:
    n_sims, hours = wins.shape
    n_b = arm.sum(1) * users
    z = _z_test((wins * (1 - arm)).sum(1), hours * users - n_b, (wins * arm).sum(1), n_b)
    blocks = wins.reshape(n_sims, -1, period)[:, :, washout:].mean(2) / users
    is_b = arm[:, ::period]
    signed = np.where(is_b == 1, blocks, -blocks).reshape(n_sims, -1, 2).sum(2)  # B minus A within each pair
    pairs = signed.shape[1]
    gap, se = signed.mean(1), signed.std(1, ddof=1) / math.sqrt(pairs)
    t = np.divide(gap, se, out=np.zeros_like(gap), where=se > 0)
    return {
        "users": np.abs(z) >= stats.norm.ppf(1 - alpha / 2),
        "periods": np.abs(t) >= stats.t.ppf(1 - alpha / 2, pairs - 1),
        "gap": gap,
    }


def switchback(
    baseline_rate: float, relative_lift: float, days: int, users_per_hour: int, period_hours: list[int],
    carryover_half_life: float = 1.0, washout_hours: int = 0, market_noise: float = 0.2, market_memory: float = 0.9,
    alpha: float = 0.05, n_sims: int = 2000, seed: int = 42,
) -> dict:
    _check_common(alpha, n_sims)
    _check(relative_lift != 0, "relative-lift is the effect to look for, so it cannot be 0")
    p0, p1 = _rates(baseline_rate, relative_lift)
    _check(users_per_hour >= 1 and days >= 1, "days and users-per-hour must be at least 1")
    _check(carryover_half_life >= 0 and washout_hours >= 0, "Carry-over and washout cannot be negative")
    _check(market_noise >= 0 and 0 <= market_memory < 1, "market-noise cannot be negative and market-memory must be in [0, 1)")
    _check(bool(period_hours) and min(period_hours) >= 1, "period-hours must be a list of positive whole hours")
    _check(days * 24 * n_sims <= 20_000_000, "Too long to simulate. Lower --sims.")
    table = {}
    for period in period_hours:
        _check(days * 24 // (2 * period) >= 3, f"{days} days hold fewer than 3 pairs of {period}-hour periods")
        _check(washout_hours < period, f"A washout of {washout_hours} hours leaves nothing of a {period}-hour period")
        cells = {}
        for name, lift in (("false_positive_rate", 0.0), ("power", relative_lift)):
            rng = np.random.default_rng([seed, period, int(lift != 0)])
            wins, arm = _switchback_hours(
                rng, p0, lift, days, period, users_per_hour, carryover_half_life, market_noise, market_memory, n_sims)
            tests = _switchback_tests(wins, arm, period, users_per_hour, washout_hours, alpha)
            cells[name] = {"counting_users": tests["users"].mean(), "counting_periods": tests["periods"].mean()}
        cells["share_of_true_effect_measured"] = tests["gap"].mean() / (p1 - p0)
        table[str(period)] = {"pairs_of_periods": days * 24 // (2 * period), **cells}
    return {
        "check": "switchback",
        "reading": "counting_periods is the valid analysis. Short periods give more of them but measure less of the effect, "
        "because each period still carries some of the one before.",
        "baseline_rate": p0, "treated_rate": p1, "days": days, "users_per_hour": users_per_hour,
        "carryover_half_life_hours": carryover_half_life, "washout_hours": washout_hours,
        "market_noise": market_noise, "market_memory": market_memory, "alpha": alpha, "by_period_hours": table,
        "n_sims": n_sims, "seed": seed, "monte_carlo_se_max": 0.5 / math.sqrt(n_sims),
    }


# Bandit


def _run_arms(rng, rates: np.ndarray, users: int, batches: int, n_sims: int, adaptive: bool) -> tuple[np.ndarray, np.ndarray]:
    """Users and conversions per arm. Thompson sampling gives each arm the traffic of its chance of being the best."""
    arms, size = len(rates), users // batches
    seen, won = np.zeros((n_sims, arms), int), np.zeros((n_sims, arms), int)
    for _ in range(batches):
        if adaptive:
            draws = rng.beta(1 + won[:, None], 1 + (seen - won)[:, None], (n_sims, 200, arms))
            chance = np.eye(arms)[draws.argmax(2)].mean(1)
        else:
            chance = np.full((n_sims, arms), 1 / arms)
        sent = rng.multinomial(size, chance)
        seen += sent
        won += rng.binomial(sent, rates)
    return seen, won


def bandit(rates: list[float], users: int, batches: int = 28, alpha: float = 0.05, n_sims: int = 2000, seed: int = 42) -> dict:
    _check_common(alpha, n_sims)
    _check(2 <= len(rates) <= 10, "Give 2 to 10 conversion rates, the current version first")
    _check(all(0 < r < 1 for r in rates), "Rates must stay strictly between 0 and 1")
    _check(batches >= 2 and users // batches >= 10 * len(rates), "Each batch needs at least 10 users per arm")
    true = np.array(rates)
    best = int(true.argmax())
    challenger = 1 + int(true[1:].argmax())
    z = stats.norm.ppf(1 - alpha / 2)
    designs = {}
    for name, adaptive in (("equal_split", False), ("bandit", True)):
        rng = np.random.default_rng([seed, int(adaptive)])
        seen, won = _run_arms(rng, true, users, batches, n_sims, adaptive)
        rate = (won + 1) / (seen + 2)
        total = seen.sum(1)
        a, b = won[:, 0] / np.maximum(seen[:, 0], 1), won[:, challenger] / np.maximum(seen[:, challenger], 1)
        se = np.sqrt(a * (1 - a) / np.maximum(seen[:, 0], 1) + b * (1 - b) / np.maximum(seen[:, challenger], 1))
        lift = true[challenger] - true[0]
        same = np.full(len(true), true[0])
        seen0, won0 = _run_arms(np.random.default_rng([seed, 2 + int(adaptive)]), same, users, batches, n_sims, adaptive)
        flat = np.abs(_z_test(won0[:, 0], np.maximum(seen0[:, 0], 1), won0[:, challenger], np.maximum(seen0[:, challenger], 1)))
        designs[name] = {
            "conversions": won.sum(1).mean(),
            "conversions_lost_to_testing": (total * true[best] - seen @ true).mean(),
            "users_sent_to_best": (seen[:, best] / total).mean(),
            "ends_with_the_best_arm_ahead": (rate.argmax(1) == best).mean() if (true == true[best]).sum() == 1 else None,
            "estimated_minus_true_lift": (b - a - lift).mean(),
            "interval_covers_true_lift": (np.abs(b - a - lift) <= z * se).mean(),
            "power": (np.abs(b - a) > z * se).mean() if lift else None,
            "false_positive_rate_if_all_arms_equal": (flat >= z).mean(),
        }
    return {
        "check": "bandit",
        "reading": "The bandit loses fewer conversions while it runs. The price is a worse measurement: compare the lift error, "
        "the interval coverage and the power of the two designs. Intervals are the ordinary ones, which assume a fixed split.",
        "rates": list(rates), "compared_with_current": challenger, "users": users // batches * batches, "batches": batches, "alpha": alpha,
        "designs": designs, "n_sims": n_sims, "seed": seed, "monte_carlo_se_max": 0.5 / math.sqrt(n_sims),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="design", required=True)

    def add(name: str, text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=text)
        sub.add_argument("--alpha", type=float, default=0.05)
        sub.add_argument("--sims", type=int, default=2000)
        sub.add_argument("--seed", type=int, default=42)
        return sub

    c = add("clusters", "Assign whole groups to an arm")
    c.add_argument("--baseline-rate", type=float, required=True)
    c.add_argument("--relative-lift", type=float, required=True)
    c.add_argument("--cluster-size", type=int, required=True, help="Users in a typical group")
    c.add_argument("--icc", type=float, required=True, help="Share of the variation that lies between groups")
    c.add_argument("--clusters-per-arm", type=int, help="Simulate this many instead of the number needed")
    c.add_argument("--power", type=float, default=0.8)

    s = add("switchback", "Switch the whole market between the arms over time")
    s.add_argument("--baseline-rate", type=float, required=True)
    s.add_argument("--relative-lift", type=float, required=True)
    s.add_argument("--days", type=int, required=True)
    s.add_argument("--users-per-hour", type=int, required=True)
    s.add_argument("--period-hours", default="1,4,12,24", help="Comma-separated period lengths to compare")
    s.add_argument("--carryover-half-life", type=float, default=1.0, help="Hours until half of a switch has taken effect")
    s.add_argument("--washout-hours", type=int, default=0, help="Hours dropped at the start of each period")
    s.add_argument("--market-noise", type=float, default=0.2, help="How far the hourly rate wanders, as a share of itself")
    s.add_argument("--market-memory", type=float, default=0.9, help="How much one hour resembles the next, 0 to 1")

    b = add("bandit", "Move traffic towards the arm that is winning")
    b.add_argument("--rates", required=True, help="Comma-separated conversion rates to assume, the current version first")
    b.add_argument("--users", type=int, required=True, help="Users in the whole test")
    b.add_argument("--batches", type=int, default=28, help="How many times the split is updated")

    a = parser.parse_args()
    try:
        if a.design == "clusters":
            result = clusters(a.baseline_rate, a.relative_lift, a.cluster_size, a.icc, a.clusters_per_arm, a.alpha, a.power, a.sims, a.seed)
        elif a.design == "switchback":
            result = switchback(
                a.baseline_rate, a.relative_lift, a.days, a.users_per_hour, [int(p) for p in common.split_columns(a.period_hours)],
                a.carryover_half_life, a.washout_hours, a.market_noise, a.market_memory, a.alpha, a.sims, a.seed)
        else:
            result = bandit([float(r) for r in common.split_columns(a.rates)], a.users, a.batches, a.alpha, a.sims, a.seed)
    except ValueError as error:
        common.fail(str(error))
    common.emit(result)


if __name__ == "__main__":
    main()
