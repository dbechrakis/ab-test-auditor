import numpy as np
import pandas as pd
import pytest

from audit import run_audit


def experiment(seed=0, n=4000, lift=0.0, share=0.5, lean=0.0, covariates=2):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, covariates))
    t = (rng.random(n) < 1 / (1 + np.exp(-np.log(share / (1 - share)) - lean * x[:, 0]))).astype(int)
    frame = pd.DataFrame(x, columns=[f"x{i}" for i in range(covariates)])
    return frame.assign(t=t, y=lift * t + rng.normal(size=n))


def audit(df, covariates=("x0", "x1")):
    return run_audit(df, "t", "y", list(covariates))["verdict"]


def test_a_sound_test_with_an_effect_can_be_read():
    v = audit(experiment(seed=1, lift=0.3))
    assert (v["decision"], v["effect_to_read"], v["effect_direction"]) == ("read_the_effect", "adjusted", "increase")
    assert audit(experiment(seed=1, lift=-0.3))["effect_direction"] == "decrease"


def test_an_interval_that_includes_zero_is_inconclusive():
    df = experiment(seed=1).assign(y=lambda d: np.arange(len(d)) % 2)
    assert audit(df)["effect_direction"] == "inconclusive"


@pytest.mark.parametrize("broken", [{"share": 0.6}, {"lean": 0.5}])
def test_a_broken_assignment_stops_and_offers_no_effect(broken):
    v = audit(experiment(lift=0.3, **broken))
    assert v["decision"] == "stop" and v["effect_to_read"] is None and v["effect_direction"] is None


def test_a_slightly_uneven_split_asks_for_a_check():
    t = np.r_[np.ones(5120, int), np.zeros(4880, int)]  # p = 0.016
    v = run_audit(pd.DataFrame({"t": t, "y": np.arange(10000) % 7}), "t", "y", [])["verdict"]
    assert v["decision"] == "check_first" and "slightly off" in v["reasons"][0]


def test_without_covariates_the_verdict_says_what_was_not_checked():
    v = audit(experiment(seed=1, lift=0.3), covariates=())
    assert v["effect_to_read"] == "raw" and "balance" in v["not_checked"][0]


def test_an_outcome_with_a_mean_near_zero_gives_no_relative_lift():
    y = np.array([1.0, 1.0, -1.0, -1.0] * 250) + 1e-6
    raw = run_audit(pd.DataFrame({"t": np.array([0, 1] * 500), "y": y}), "t", "y", [])["effect"]["raw"]
    assert raw["mean_control"] > 0 and raw["relative_lift"] is None and raw["relative_lift_ci_high"] is None


@pytest.mark.parametrize("n", [200, 2000])
def test_sound_tests_are_rarely_stopped(n):
    decisions = [audit(experiment(seed=s, n=n))["decision"] for s in range(1000)]
    assert decisions.count("stop") <= 10
