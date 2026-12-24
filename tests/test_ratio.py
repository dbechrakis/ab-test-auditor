"""A ratio of totals, such as clicks per page view, is not a mean over users."""

import json

import numpy as np
import pandas as pd
import pytest

from effect import analyze, linearized_ratio, raw_effect
from test_units import run


def sessions(rng, users=400, lift=0.0):
    """Users differ in how many pages they see and in how often they click."""
    views = 1 + rng.geometric(0.1, users)
    rate = rng.beta(0.5, 2, users)
    treatment = rng.permutation(np.arange(users) % 2)
    clicks = rng.binomial(views, np.clip(rate + lift * treatment, 0, 1))
    return pd.DataFrame({"user": np.arange(users), "treatment": treatment, "clicks": clicks, "views": views, "rate": rate})


def test_the_means_are_the_ratios_of_totals():
    frame = sessions(np.random.default_rng(0), lift=0.1)
    raw = analyze(frame, "treatment", "clicks", [], denominator_col="views")["raw"]
    totals = frame.groupby("treatment")[["clicks", "views"]].sum()
    ratios = totals["clicks"] / totals["views"]
    assert raw["mean_treated"] == pytest.approx(ratios[1]) and raw["mean_control"] == pytest.approx(ratios[0])
    assert raw["effect"] == pytest.approx(ratios[1] - ratios[0])
    assert raw["effect"] != pytest.approx(
        (frame["clicks"] / frame["views"]).groupby(frame["treatment"]).mean().diff().iloc[-1], abs=1e-4
    )


def test_a_denominator_of_one_gives_the_plain_mean():
    frame = sessions(np.random.default_rng(1))
    y, t = frame["clicks"].to_numpy(), frame["treatment"].to_numpy()
    assert linearized_ratio(y, np.ones(len(y)), t) == pytest.approx(y)


def test_the_standard_error_agrees_with_a_bootstrap_over_users():
    rng = np.random.default_rng(2)
    frame = sessions(rng, users=1000)
    raw = analyze(frame, "treatment", "clicks", [], denominator_col="views")["raw"]
    draws = []
    arms = [frame.loc[frame["treatment"] == arm, ["clicks", "views"]].to_numpy() for arm in (0, 1)]
    for _ in range(2000):
        control, treated = (arm[rng.integers(len(arm), size=len(arm))].sum(axis=0) for arm in arms)
        draws.append(treated[0] / treated[1] - control[0] / control[1])
    assert raw["std_error"] == pytest.approx(np.std(draws), rel=0.06)


def test_covariates_narrow_the_interval_without_moving_it_far():
    frame = sessions(np.random.default_rng(3), users=2000, lift=0.05)
    adjusted = analyze(frame, "treatment", "clicks", ["rate"], denominator_col="views")["adjusted"]
    assert adjusted["variance_reduction"] > 0.5
    assert adjusted["ci_low"] < 0.05 < adjusted["ci_high"]


def test_page_views_counted_as_users_invent_effects():
    """400 tests without any effect."""
    rng = np.random.default_rng(7)
    found = 0
    for _ in range(400):
        frame = sessions(rng)
        clicked = np.concatenate([np.repeat([1, 0], [c, v - c]) for c, v in zip(frame["clicks"], frame["views"])])
        found += raw_effect(clicked, np.repeat(frame["treatment"].to_numpy(), frame["views"]))["p_value"] < 0.05
    assert 170 <= found <= 195  # the 45% in docs/guide.md


def test_the_ratio_over_users_keeps_the_planned_false_positive_rate():
    """4,000 tests without any effect."""
    rng = np.random.default_rng(99)
    found = 0
    for _ in range(4000):
        found += analyze(sessions(rng), "treatment", "clicks", [], denominator_col="views")["raw"]["p_value"] < 0.05
    assert found == 213  # the 5.3% in docs/guide.md


def test_the_command_line_sums_a_users_rows(tmp_path):
    frame = sessions(np.random.default_rng(4))
    halves = pd.concat([frame.assign(views=frame["views"] - 1), frame.assign(clicks=0, views=1)])
    args = ["--outcome-col", "clicks", "--denominator-col", "views"]
    whole = json.loads(run("audit.py", frame, tmp_path, *args).stdout)
    split = json.loads(run("audit.py", halves, tmp_path, *args, "--unit-col", "user").stdout)
    alone = json.loads(run("effect.py", frame, tmp_path, *args).stdout)
    assert whole["effect"]["outcome"] == "total clicks / total views"
    assert split["effect"]["raw"] == pytest.approx(whole["effect"]["raw"])
    assert alone["raw"] == whole["effect"]["raw"]
    assert split["input"]["outcome_per_unit"] == "sum"


def test_wrong_denominators_are_refused(tmp_path):
    frame = sessions(np.random.default_rng(5))
    args = ["--outcome-col", "clicks", "--denominator-col", "views"]
    out = run("effect.py", frame, tmp_path, *args, "--unit-col", "user", "--per-unit", "mean")
    assert out.returncode == 2 and "always summed" in out.stderr
    for views, message in ((-1, "must not be negative"), (0, "adds up to zero")):
        broken = frame.assign(views=np.where(frame["treatment"] == 1, views, 1))
        out = run("audit.py", broken, tmp_path, *args)
        assert out.returncode == 2 and message in out.stderr
