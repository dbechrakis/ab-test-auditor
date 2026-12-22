import math

import numpy as np
import pandas as pd
import pytest

from balance import benjamini_hochberg, covariate_balance
from effect import adjusted_effect, raw_effect
from peeking import simulate, spending_boundaries
from power import minimum_detectable_effect, required_sample_size
from srm import sample_ratio_check


def test_a_perfect_split_passes_the_sample_ratio_check():
    r = sample_ratio_check(5000, 5000)
    assert r["p_value"] == pytest.approx(1.0)
    assert not r["mismatch"]


def test_a_clear_imbalance_is_flagged():
    r = sample_ratio_check(5600, 4400)
    assert r["p_value"] < 1e-20
    assert r["mismatch"]


def test_the_planned_share_is_respected():
    assert not sample_ratio_check(8500, 1500, expected_share=0.85)["mismatch"]
    assert sample_ratio_check(8500, 1500, expected_share=0.5)["mismatch"]


@pytest.mark.parametrize("kwargs", [{"alpha": 0}, {"expected_share": 1.0}])
def test_invalid_settings_are_refused(kwargs):
    with pytest.raises(ValueError):
        sample_ratio_check(10, 10, **kwargs)


def test_no_rows_is_refused():
    with pytest.raises(ValueError):
        sample_ratio_check(0, 0)


def test_the_raw_effect_is_the_difference_in_means_with_an_unpooled_error():
    y = np.array([1, 0, 1, 1, 0, 0, 0, 1, 0, 0])
    t = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    r = raw_effect(y, t)
    assert r["effect"] == pytest.approx(0.6 - 0.2)
    se = math.sqrt(np.var([1, 0, 1, 1, 0], ddof=1) / 5 + np.var([0, 0, 1, 0, 0], ddof=1) / 5)
    assert r["std_error"] == pytest.approx(se, rel=1e-6)
    assert r["ci_low"] == pytest.approx(r["effect"] - 1.959964 * se, rel=1e-4)


def test_adjustment_removes_bias_from_an_imbalanced_covariate():
    rng = np.random.default_rng(0)
    n = 40000
    x = rng.normal(size=n)
    t = (rng.random(n) < 1 / (1 + np.exp(-x))).astype(int)
    y = 0.02 * t + 0.05 * x + rng.normal(0, 0.1, n)
    raw = raw_effect(y, t)["effect"]
    adj = adjusted_effect(y, t, x.reshape(-1, 1))
    assert abs(raw - 0.02) > 0.02
    assert adj["adjusted_effect"] == pytest.approx(0.02, abs=0.004)
    assert abs(adj["adjusted_effect"] - 0.02) < 3 * adj["std_error"]


def test_a_predictive_covariate_reduces_the_variance():
    rng = np.random.default_rng(1)
    n = 20000
    x = rng.normal(size=n)
    t = rng.integers(0, 2, n)
    y = 0.01 * t + 0.3 * x + rng.normal(0, 0.1, n)
    assert adjusted_effect(y, t, x.reshape(-1, 1))["variance_reduction"] > 0.5


def experiment(seed, n=2000):
    rng = np.random.default_rng(seed)
    return rng, rng.integers(0, 2, n), rng.normal(size=n)


@pytest.mark.parametrize("seed", range(20))
def test_a_rescaled_copy_of_a_covariate_is_refused_by_name(seed):
    rng, t, a = experiment(seed)
    y = 0.1 * t + a + rng.normal(size=len(t))
    with pytest.raises(ValueError, match="'b' is an exact combination"):
        adjusted_effect(y, t, np.column_stack([a, 2 * a + 1]), names=["a", "b"])


@pytest.mark.parametrize("seed", range(20))
def test_a_full_set_of_dummies_is_refused_and_leaving_one_out_works(seed):
    rng, t, a = experiment(seed)
    dummies = np.eye(3)[rng.integers(0, 3, len(t))]
    y = 0.1 * t + dummies @ [0.0, 1.0, 2.0] + rng.normal(size=len(t))
    with pytest.raises(ValueError, match="'c' is an exact combination.*leave one level out"):
        adjusted_effect(y, t, dummies, names=["a", "b", "c"])
    kept = adjusted_effect(y, t, dummies[:, 1:])
    assert abs(kept["adjusted_effect"] - 0.1) < 5 * kept["std_error"]


def test_a_covariate_that_is_constant_in_one_arm_is_refused():
    rng, t, a = experiment(0)
    only_control = np.where(t == 0, a, 0.0)
    with pytest.raises(ValueError, match="'z' is constant among treated rows"):
        adjusted_effect(a, t, only_control.reshape(-1, 1), names=["z"])


def test_the_adjusted_effect_matches_a_separate_regression_in_each_arm():
    rng, t, a = experiment(3)
    x = np.column_stack([a, 0.9 * a + 0.1 * rng.normal(size=len(t))])
    y = 0.2 * t + x @ [1.0, -0.5] * (1 + t) + rng.normal(size=len(t))
    at_mean = {}
    for arm in (0, 1):
        rows = t == arm
        design = np.column_stack([np.ones(rows.sum()), x[rows] - x.mean(axis=0)])
        at_mean[arm] = np.linalg.lstsq(design, y[rows], rcond=None)[0][0]
    assert adjusted_effect(y, t, x)["adjusted_effect"] == pytest.approx(at_mean[1] - at_mean[0], abs=1e-10)


def test_the_units_of_a_covariate_do_not_change_the_result():
    rng, t, a = experiment(4)
    b = rng.normal(size=len(t))
    y = 0.1 * t + a + b + rng.normal(size=len(t))
    plain = adjusted_effect(y, t, np.column_stack([a, b]))
    scaled = adjusted_effect(y, t, np.column_stack([1e9 * a, 1e-6 * b + 5]))
    for key in ("adjusted_effect", "std_error"):
        assert scaled[key] == pytest.approx(plain[key], rel=1e-6)


def test_benjamini_hochberg_matches_a_worked_example():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(benjamini_hochberg(p), [0.02, 0.04, 0.04, 0.02])


def test_balance_flags_a_shifted_covariate_and_not_a_balanced_one():
    rng = np.random.default_rng(2)
    n = 10000
    t = rng.integers(0, 2, n)
    df = pd.DataFrame({"t": t, "same": rng.normal(size=n), "shifted": rng.normal(size=n) + 0.5 * t})
    r = covariate_balance(df, "t", ["same", "shifted"])
    rows = {row["covariate"]: row for row in r["rows"]}
    assert not rows["same"]["over_threshold"]
    assert rows["shifted"]["over_threshold"]
    assert rows["shifted"]["smd"] == pytest.approx(0.5, abs=0.06)


def test_required_sample_size_matches_the_textbook_case():
    r = required_sample_size(0.10, relative_lift=0.10)
    assert 14000 < r["n_treated"] < 15500
    assert r["n_treated"] == r["n_control"]


def test_the_minimum_detectable_effect_inverts_the_sample_size():
    r = required_sample_size(0.05, relative_lift=0.2)
    n_total = r["n_treated"] + r["n_control"]
    m = minimum_detectable_effect(0.05, n_total)
    assert m["treated_rate"] - 0.05 == pytest.approx(0.01, rel=0.01)


def test_sample_size_needs_exactly_one_lift():
    with pytest.raises(ValueError):
        required_sample_size(0.1)
    with pytest.raises(ValueError):
        required_sample_size(0.1, relative_lift=0.1, absolute_lift=0.01)


def test_one_look_gives_the_fixed_two_sided_boundary():
    assert spending_boundaries([1.0])[0] == pytest.approx(1.959964, abs=1e-3)


def test_obrien_fleming_boundaries_start_high_and_fall():
    b = spending_boundaries([0.2, 0.4, 0.6, 0.8, 1.0], kind="obf")
    assert np.all(np.diff(b) < 0)
    assert b[0] > 3.5 and 1.96 < b[-1] < 2.1


def test_pocock_boundaries_are_flat():
    b = spending_boundaries([0.25, 0.5, 0.75, 1.0], kind="pocock")
    assert np.ptp(b) < 0.05 and b[0] > 1.96


def test_boundaries_refuse_fractions_that_do_not_end_at_one():
    with pytest.raises(ValueError):
        spending_boundaries([0.5, 0.9])


def test_peeking_inflates_false_positives_and_the_boundaries_do_not():
    r = simulate(0.05, 20000, [20], n_sims=2000, seed=7)["by_number_of_looks"]["20"]
    assert r["fixed"] == pytest.approx(0.05, abs=0.015)
    assert r["peek"] > 0.18
    assert r["pocock"] == pytest.approx(0.05, abs=0.015)
    assert r["obf"] == pytest.approx(0.05, abs=0.015)
    assert r["bonferroni"] < 0.05
