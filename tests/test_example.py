import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from audit import run_audit

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "example.csv"


def test_the_numbers_quoted_in_the_readme_come_from_the_example():
    df = pd.read_csv(EXAMPLE)
    r = run_audit(df, "treatment", "converted", ["prior_visits", "age"])
    raw = r["effect"]["raw"]
    adj = r["effect"]["adjusted"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"+{raw['effect'] * 100:.2f} points" in readme
    assert f"{raw['ci_low'] * 100:.2f} to {raw['ci_high'] * 100:.2f}" in readme
    assert f"+{adj['adjusted_effect'] * 100:.2f} points" in readme
    assert f"{adj['ci_low'] * 100:.2f} to {adj['ci_high'] * 100:.2f}" in readme
    smd = {row["covariate"]: row["smd"] for row in r["balance"]["rows"]}
    assert f"SMD {smd['prior_visits']:.2f}" in readme
    assert f"p = {r['srm']['p_value']:.4f}" in readme
    for reason in r["verdict"]["reasons"]:
        assert reason in readme
    assert f"The verdict is therefore `{r['verdict']['decision']}`" in readme


ARGS = {
    "audit.py": ["--outcome-col", "converted"],
    "srm.py": [],
    "effect.py": ["--outcome-col", "converted"],
    "balance.py": ["--covariates", "age"],
}


@pytest.mark.parametrize("script", sorted(ARGS))
def test_a_missing_column_exits_with_code_2_and_one_line(script):
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), "--csv", str(EXAMPLE), "--treatment-col", "nope", *ARGS[script]],
        capture_output=True, text=True,
    )
    assert out.returncode == 2
    assert len(out.stderr.strip().splitlines()) == 1


def test_the_cli_prints_valid_json():
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "power.py"), "sample-size", "--baseline-rate", "0.05", "--relative-lift", "0.1"],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(out.stdout)["n_treated"] > 0
