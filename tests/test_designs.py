import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import designs
import power

ROOT = Path(__file__).resolve().parents[1]


def run(*args: str) -> dict:
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "designs.py"), *args], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


@pytest.fixture(scope="module")
def quoted():
    """The three commands of docs/guide.md, as they are written there."""
    text = (ROOT / "docs" / "guide.md").read_text(encoding="utf-8")
    lines = [line.split("designs.py ")[1].split() for line in text.splitlines() if line.startswith("python scripts/designs.py")]
    return text, {line[0]: run(*line) for line in lines}


def test_the_guide_quotes_what_the_commands_print(quoted):
    """Random draws differ between NumPy versions, so the quoted numbers may be off by the error of the simulation."""
    text, r = quoted
    c, s, b = r["clusters"], r["switchback"]["by_period_hours"], r["bandit"]["designs"]

    def said(pattern: str) -> list[float]:
        found = re.search(pattern, text)
        assert found, pattern
        return [float(g) for g in found.groups()]

    assert said(r"needs (\d+) cities per arm") == [c["groups_needed_per_arm"]]
    percent = {
        r"in about (\d+)% of the tests": [c["false_positive_rate"]["counting_users"]],
        r"only about (\d+)% of the effect and 12-hour periods about (\d+)%": [s[h]["share_of_true_effect_measured"] for h in ("1", "12")],
        r"about (\d+)% of the time with 12-hour": [s["12"]["false_positive_rate"]["counting_users"]],
        r"in about (\d+)% instead of 5%": [b["bandit"]["false_positive_rate_if_all_arms_equal"]],
    }
    for pattern, values in percent.items():
        assert said(pattern) == pytest.approx([100 * v for v in values], abs=4)
    lost = [b[d]["conversions_lost_to_testing"] for d in ("equal_split", "bandit")]
    assert said(r"from about (\d+) to about (\d+)") == pytest.approx(lost, abs=4)


def test_groups_of_unrelated_users_need_about_as_many_users_as_a_plain_test():
    r = designs.clusters(0.05, 0.1, 100, 1e-6, n_sims=100)
    plain = power.required_sample_size(0.05, relative_lift=0.1)["n_treated"]
    assert r["users_needed_per_arm"] == pytest.approx(plain, rel=0.02)


def test_the_simulated_groups_have_the_icc_that_was_asked_for():
    p, icc, m = 0.05, 0.02, 200
    rates = np.random.default_rng(0).beta(p * (1 - icc) / icc, (1 - p) * (1 - icc) / icc, 400_000)
    assert rates.var() / (p * (1 - p)) == pytest.approx(icc, rel=0.03)
    assert designs.clusters(p, 0.1, m, icc, n_sims=100)["design_effect"] == pytest.approx(1 + 199 * 0.02)


def test_counting_groups_keeps_the_error_rate_and_reaches_the_target_power():
    r = designs.clusters(0.05, 0.2, 500, 0.01, n_sims=4000)
    assert r["false_positive_rate"]["counting_groups"] == pytest.approx(0.05, abs=0.015)
    assert r["false_positive_rate"]["counting_users"] > 0.3
    assert r["power"]["counting_groups"] == pytest.approx(0.8, abs=0.04)


def test_switchback_without_carryover_measures_the_whole_effect():
    r = designs.switchback(0.05, 0.2, 28, 500, [1, 12], carryover_half_life=0, n_sims=1000)["by_period_hours"]
    for cell in r.values():
        assert cell["share_of_true_effect_measured"] == pytest.approx(1, abs=0.05)
        assert cell["false_positive_rate"]["counting_periods"] == pytest.approx(0.05, abs=0.025)


def test_carryover_hides_part_of_the_effect_and_a_washout_brings_most_of_it_back():
    args = dict(carryover_half_life=2.0, n_sims=600)
    short, long = (designs.switchback(0.05, 0.3, 28, 500, [p], **args)["by_period_hours"][str(p)] for p in (2, 24))
    washed = designs.switchback(0.05, 0.3, 28, 500, [24], washout_hours=8, **args)["by_period_hours"]["24"]
    share = "share_of_true_effect_measured"
    assert short[share] < 0.6 < long[share] < washed[share]
    assert washed[share] == pytest.approx(1, abs=0.06)


def test_a_bandit_loses_less_and_measures_worse():
    r = designs.bandit([0.05, 0.06], 20_000, n_sims=1000)["designs"]
    fixed, moving = r["equal_split"], r["bandit"]
    assert moving["conversions_lost_to_testing"] < 0.7 * fixed["conversions_lost_to_testing"]
    assert fixed["conversions_lost_to_testing"] == pytest.approx(20_000 / 2 * 0.01, rel=0.02)
    assert fixed["interval_covers_true_lift"] == pytest.approx(0.95, abs=0.03)
    assert moving["interval_covers_true_lift"] < fixed["interval_covers_true_lift"]
    assert abs(moving["estimated_minus_true_lift"]) > abs(fixed["estimated_minus_true_lift"])


def test_a_bandit_with_equal_arms_names_no_winner():
    r = designs.bandit([0.05, 0.05], 5_000, n_sims=200)["designs"]["bandit"]
    assert r["ends_with_the_best_arm_ahead"] is None and r["power"] is None
    assert r["conversions_lost_to_testing"] == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("args", [
    ["clusters", "--baseline-rate", "0.05", "--relative-lift", "0", "--cluster-size", "100", "--icc", "0.01"],
    ["clusters", "--baseline-rate", "0.05", "--relative-lift", "0.1", "--cluster-size", "100", "--icc", "1.5"],
    ["switchback", "--baseline-rate", "0.05", "--relative-lift", "0.1", "--days", "2", "--users-per-hour", "10", "--period-hours", "24"],
    ["switchback", "--baseline-rate", "0.05", "--relative-lift", "0.1", "--days", "9", "--users-per-hour", "10", "--period-hours", "2",
     "--washout-hours", "2"],
    ["bandit", "--rates", "0.05", "--users", "1000"],
    ["bandit", "--rates", "0.05,x", "--users", "1000"],
    ["bandit", "--rates", "0.05,0.06", "--users", "100"],
])
def test_impossible_plans_exit_with_code_2_and_one_line(args):
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "designs.py"), *args], capture_output=True, text=True)
    assert out.returncode == 2
    assert len(out.stderr.strip().splitlines()) == 1
