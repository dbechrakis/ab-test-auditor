from __future__ import annotations

import argparse
from functools import lru_cache

import numpy as np
from scipy import optimize, special, stats

import common

RULES = ("fixed", "peek", "bonferroni", "pocock", "obf")
GRID_POINTS = 600
TAIL_CAP = 8.0


def _midpoint_grid(half_width: float) -> tuple[np.ndarray, float]:
    edges = np.linspace(-half_width, half_width, GRID_POINTS + 1)
    return (edges[:-1] + edges[1:]) / 2, float(edges[1] - edges[0])


def _first_density(t_first: float, half_width: float) -> tuple[np.ndarray, np.ndarray, float]:
    nodes, step = _midpoint_grid(half_width)
    return nodes, stats.norm.pdf(nodes, scale=np.sqrt(t_first)), step


def _next_density(
    nodes: np.ndarray, density: np.ndarray, step: float, time_step: float, half_width: float
) -> tuple[np.ndarray, np.ndarray, float]:
    new_nodes, new_step = _midpoint_grid(half_width)
    sd = np.sqrt(time_step)
    kernel = stats.norm.pdf((new_nodes[None, :] - nodes[:, None]) / sd) / sd
    return new_nodes, (density * step) @ kernel, new_step


def _continue_mass(
    nodes: np.ndarray, density: np.ndarray, step: float, time_step: float, half_width: float
) -> float:
    sd = np.sqrt(time_step)
    inside = special.ndtr((half_width - nodes) / sd) - special.ndtr((-half_width - nodes) / sd)
    return float(np.sum(density * step * inside))


def _surviving_mass(c, first, nodes, density, step, time_step, root_t) -> float:
    if first:
        return float(2 * special.ndtr(c) - 1)
    return _continue_mass(nodes, density, step, time_step, c * root_t)


def _boundaries_for_spending(information: np.ndarray, cumulative_spend: np.ndarray) -> np.ndarray:
    bounds = np.empty(len(information))
    nodes = density = None
    step = 0.0
    surviving = 1.0
    for k, t in enumerate(information):
        spent = cumulative_spend[k] - (cumulative_spend[k - 1] if k else 0.0)
        target = surviving - spent
        root_t = np.sqrt(t)
        time_step = t - information[k - 1] if k else t
        args = (k == 0, nodes, density, step, time_step, root_t)
        if _surviving_mass(TAIL_CAP, *args) <= target:
            bound = TAIL_CAP
        else:
            bound = float(
                optimize.brentq(
                    lambda c, args=args, target=target: _surviving_mass(c, *args) - target,
                    1e-9,
                    TAIL_CAP,
                    xtol=1e-10,
                )
            )
        bounds[k] = bound
        half_width = bound * root_t
        if k == 0:
            nodes, density, step = _first_density(t, half_width)
        else:
            nodes, density, step = _next_density(nodes, density, step, time_step, half_width)
        surviving = float(np.sum(density * step))
    return bounds


def _constant_survival(c: float, information: np.ndarray) -> float:
    nodes, density, step = _first_density(information[0], c * np.sqrt(information[0]))
    for k in range(1, len(information)):
        nodes, density, step = _next_density(
            nodes, density, step, information[k] - information[k - 1], c * np.sqrt(information[k])
        )
    return float(np.sum(density * step))


@lru_cache(maxsize=64)
def _cached_boundaries(information: tuple, alpha: float, kind: str) -> tuple:
    t = np.asarray(information)
    if kind == "pocock":
        if len(t) == 1:
            return (float(stats.norm.ppf(1 - alpha / 2)),)
        root = optimize.brentq(lambda c: _constant_survival(c, t) - (1 - alpha), 1.5, 6.0, xtol=1e-6)
        return tuple([float(root)] * len(t))
    if kind == "obf":
        z_half = stats.norm.ppf(1 - alpha / 2)
        spend = 2 - 2 * stats.norm.cdf(z_half / np.sqrt(t))
        return tuple(float(b) for b in _boundaries_for_spending(t, spend))
    raise ValueError("kind must be 'pocock' or 'obf'")


def spending_boundaries(information_fractions, alpha: float = 0.05, kind: str = "obf") -> np.ndarray:
    t = np.asarray(information_fractions, dtype=float)
    if t.ndim != 1 or len(t) == 0:
        raise ValueError("information_fractions must be a non-empty vector")
    if np.any(np.diff(t) <= 0) or t[0] <= 0 or abs(t[-1] - 1.0) > 1e-9:
        raise ValueError("information_fractions must increase and end at 1")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    return np.asarray(_cached_boundaries(tuple(np.round(t, 12)), float(alpha), kind))


def significance_matrix(rule: str, z: np.ndarray, alpha: float) -> np.ndarray:
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}")
    n_looks = z.shape[-1]
    if rule == "fixed":
        exceeds = np.zeros(z.shape, dtype=bool)
        exceeds[..., -1] = np.abs(z[..., -1]) >= stats.norm.ppf(1 - alpha / 2)
        return exceeds
    if rule == "peek":
        return np.abs(z) >= stats.norm.ppf(1 - alpha / 2)
    if rule == "bonferroni":
        return np.abs(z) >= stats.norm.ppf(1 - alpha / (2 * n_looks))
    information = np.arange(1, n_looks + 1) / n_looks
    return np.abs(z) >= spending_boundaries(information, alpha, rule)


def simulate_z(
    baseline_rate: float,
    n_per_arm: int,
    n_looks: int,
    n_sims: int,
    relative_lift: float,
    seed: int,
) -> np.ndarray:
    per_look = n_per_arm // n_looks
    if per_look < 10:
        raise ValueError("Each look needs at least 10 users per arm. Use fewer looks or a larger sample.")
    treated_rate = baseline_rate * (1 + relative_lift)
    if not 0 < baseline_rate < 1 or not 0 < treated_rate < 1:
        raise ValueError("Rates must stay strictly between 0 and 1")
    rng = np.random.default_rng(seed)
    control = np.cumsum(rng.binomial(per_look, baseline_rate, size=(n_sims, n_looks)), axis=1)
    treated = np.cumsum(rng.binomial(per_look, treated_rate, size=(n_sims, n_looks)), axis=1)
    n = per_look * np.arange(1, n_looks + 1)
    mean_c, mean_t = control / n, treated / n
    var_c = np.maximum(control - n * mean_c**2, 0.0) / (n - 1)
    var_t = np.maximum(treated - n * mean_t**2, 0.0) / (n - 1)
    se = np.sqrt(var_c / n + var_t / n)
    diff = mean_t - mean_c
    return np.divide(diff, se, out=np.zeros_like(diff), where=se > 0)


def simulate(
    baseline_rate: float,
    n_per_arm: int,
    looks: list[int],
    n_sims: int = 5000,
    relative_lift: float = 0.0,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if n_sims < 100:
        raise ValueError("Use at least 100 simulations")
    if not looks or min(looks) < 1:
        raise ValueError("looks must be a list of positive integers")
    table = {}
    for n_looks in looks:
        z = simulate_z(baseline_rate, n_per_arm, n_looks, n_sims, relative_lift, seed)
        table[str(n_looks)] = {
            rule: float(significance_matrix(rule, z, alpha).any(axis=1).mean()) for rule in RULES
        }
    return {
        "check": "peeking",
        "scenario": "no_true_effect" if relative_lift == 0 else "true_effect",
        "reading": "share of simulated tests that declared significance at least once. "
        "With no true effect this is the false positive rate.",
        "baseline_rate": baseline_rate,
        "n_per_arm": n_per_arm,
        "relative_lift": relative_lift,
        "alpha": alpha,
        "n_sims": n_sims,
        "seed": seed,
        "monte_carlo_se_max": 0.5 / float(np.sqrt(n_sims)),
        "by_number_of_looks": table,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate how repeated looks at a test inflate false positives")
    parser.add_argument("--baseline-rate", type=float, required=True)
    parser.add_argument("--n-per-arm", type=int, required=True, help="Final users per arm")
    parser.add_argument("--looks", default="5,20", help="Comma-separated numbers of looks to compare")
    parser.add_argument("--relative-lift", type=float, default=0.0, help="0 gives the false positive rate")
    parser.add_argument("--sims", type=int, default=5000)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        looks = [int(part) for part in common.split_columns(args.looks)]
        result = simulate(args.baseline_rate, args.n_per_arm, looks, args.sims, args.relative_lift, args.alpha, args.seed)
    except ValueError as error:
        common.fail(str(error))
    common.emit(result)


if __name__ == "__main__":
    main()
