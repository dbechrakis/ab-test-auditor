# A/B Test Auditor

[![tests](https://github.com/dbechrakis/ab-test-auditor/actions/workflows/tests.yml/badge.svg)](https://github.com/dbechrakis/ab-test-auditor/actions/workflows/tests.yml)

**Can you trust this A/B test?** Give an AI agent the CSV, and this skill checks the experiment before anyone reads its result. Scripts compute every number. The agent only runs them and explains.

**[Get it free on Agensi](https://agensi.io/skills/ab-test-auditor)** · [Guide with every check](docs/guide.md) · [Skill file](SKILL.md)

## What it looks like

```bash
python scripts/audit.py --csv examples/example.csv --treatment-col treatment --outcome-col converted --covariates prior_visits,age
```

```json
"verdict": {
  "decision": "stop",
  "reasons": [
    "'prior_visits' differs between the arms (SMD 0.44, corrected p = 5.8e-52).",
    "The split is slightly off: 48.12% of users are treated and the plan was 50.00% (p = 0.0078)."
  ]
}
```

At first sight this test is a win: +2.68 points (95% CI 1.43 to 3.92). But the treated users already visited more before the test. Correct for that and the gain is half, +1.34 points (0.11 to 2.57). The verdict is therefore `stop`, because a correction repairs only the differences you measured. The example is synthetic.

## What it checks

| Question | What the skill does |
|---|---|
| Did the split go as planned? | Sample ratio check |
| Were the two groups alike before the test? | Covariate balance |
| How big is the effect, really? | Raw and adjusted effect, with intervals |
| Does one user have many rows? | Counts users, not rows. Counting visits found a false "win" in 29% of simulated tests, counting users in 5.5% |
| Is somebody checking every day? | Simulates how false wins grow, and which stopping rules prevent them |
| How many users do I need? | Sample size, or the smallest effect you can detect |
| Is a plain A/B test the wrong design? | Simulates tests on whole cities, switchbacks and bandits |

## Install

Copy this folder into your agent's skills directory. It needs Python 3.11 or newer with numpy, pandas and scipy. It ships no real data and needs no network.

## Tested

108 tests check the statistics against known answers, and check that the numbers quoted here and in the guide are what the scripts print.

```bash
python -m pytest
```

## Limits

- **Two groups only,** and covariates measured before the test.
- **Power, peeking and design tools assume a yes or no outcome.**

The full list is in [`SKILL.md`](SKILL.md). The methods come from [Uplift Analyzer](https://github.com/dbechrakis/uplift-analyzer), which applies them to 14 million users.

Built by [Dimitris Bechrakis](https://github.com/dbechrakis) · [MIT License](LICENSE)
