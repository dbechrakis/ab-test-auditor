"""Several rows of one user are not independent, so they count once."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from common import one_row_per_unit
from effect import raw_effect

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

VISITS = pd.DataFrame(
    {
        "user": ["7", "7", "007", "a", "a", "a", "b", "c"],
        "treatment": [1, 1, 1, 0, 0, 0, 0, 1],
        "converted": [0, 1, 0, 1, 1, 0, 0, 1],
        "age": [30, 30, 41, 25, 25, 25, 52, 38],
    }
)


def run(script, frame, tmp_path, *extra):
    path = tmp_path / "visits.csv"
    frame.to_csv(path, index=False)
    return subprocess.run(
        [sys.executable, str(SCRIPTS / script), "--csv", str(path), "--treatment-col", "treatment", *extra],
        capture_output=True, text=True,
    )


@pytest.mark.parametrize("how,treated,control", [("sum", [1, 0, 1], [2, 0]), ("mean", [0.5, 0, 1], [2 / 3, 0]), ("max", [1, 0, 1], [1, 0])])
def test_each_user_becomes_one_row(how, treated, control):
    units, info = one_row_per_unit(VISITS, "user", "treatment", "converted", how)
    assert units.loc[units["treatment"] == 1, "converted"].tolist() == pytest.approx(treated)
    assert units.loc[units["treatment"] == 0, "converted"].tolist() == pytest.approx(control)
    assert info["units"] == 5 and info["max_rows_per_unit"] == 3
    assert info["covariates_that_vary_within_a_unit"] == []


def test_users_that_look_like_numbers_keep_their_leading_zeros(tmp_path):
    out = run("srm.py", VISITS, tmp_path, "--unit-col", "user")
    r = json.loads(out.stdout)
    assert (r["n_treated"], r["n_control"], r["rows_read"]) == (3, 2, 8)


def test_a_user_in_both_arms_stops_every_check(tmp_path):
    both = pd.concat([VISITS, VISITS.iloc[[0]].assign(treatment=0)])
    for script, extra in {
        "srm.py": [],
        "balance.py": ["--covariates", "age"],
        "effect.py": ["--outcome-col", "converted", "--per-unit", "max"],
        "audit.py": ["--outcome-col", "converted", "--per-unit", "max"],
    }.items():
        out = run(script, both, tmp_path, "--unit-col", "user", *extra)
        assert out.returncode == 2 and "1 user(s)" in out.stderr and "both arms" in out.stderr, script


def test_the_way_to_combine_rows_is_asked_for_and_never_assumed(tmp_path):
    out = run("audit.py", VISITS, tmp_path, "--unit-col", "user", "--outcome-col", "converted")
    assert out.returncode == 2 and "--per-unit" in out.stderr


def test_the_audit_says_when_nobody_checked_for_repeated_users(tmp_path):
    args = ["--outcome-col", "converted", "--covariates", "age"]
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({"user": np.repeat(np.arange(200), 3), "treatment": np.repeat(np.arange(200) % 2, 3)})
    frame["converted"], frame["age"] = rng.integers(0, 2, 600), np.repeat(rng.normal(40, 9, 200), 3)
    plain = json.loads(run("audit.py", frame, tmp_path, *args).stdout)
    per_user = json.loads(run("audit.py", frame, tmp_path, *args, "--unit-col", "user", "--per-unit", "mean").stdout)
    assert "--unit-col" in plain["verdict"]["not_checked"][-1]
    assert per_user["verdict"]["not_checked"] == []
    assert plain["effect"]["raw"]["n_treated"] == 300 and per_user["effect"]["raw"]["n_treated"] == 100


def test_counting_rows_as_users_invents_effects_and_counting_users_does_not():
    """400 tests without any effect: 200 users with 10 visits each, and users differ in how often they convert."""
    rng = np.random.default_rng(7)
    users, visits = 200, 10
    by_row = by_user = 0
    for _ in range(400):
        rate = np.repeat(rng.beta(0.5, 2, users), visits)
        frame = pd.DataFrame(
            {
                "user": np.repeat(np.arange(users), visits),
                "treatment": np.repeat(rng.permutation(np.arange(users) % 2), visits),
                "converted": (rng.random(users * visits) < rate).astype(int),
            }
        )
        by_row += raw_effect(frame["converted"].to_numpy(), frame["treatment"].to_numpy())["p_value"] < 0.05
        units, _ = one_row_per_unit(frame, "user", "treatment", "converted", "mean")
        by_user += raw_effect(units["converted"].to_numpy(), units["treatment"].to_numpy())["p_value"] < 0.05
    assert by_row == 116 and by_user == 22  # the 29% and 5.5% in the README and docs/guide.md
