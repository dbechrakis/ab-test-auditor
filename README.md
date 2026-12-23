# ab-test-auditor

[![tests](https://github.com/dbechrakis/ab-test-auditor/actions/workflows/tests.yml/badge.svg)](https://github.com/dbechrakis/ab-test-auditor/actions/workflows/tests.yml)

An agent skill that audits an A/B test from a CSV. It checks whether the experiment can be trusted before anyone reads the lift.

It runs six things:

- **Sample ratio check.** Did the split match the plan?
- **Covariate balance.** Do treated and control users look alike before the treatment?
- **Raw and adjusted effect.** The plain difference next to a covariate-adjusted one, with confidence intervals.
- **Power planner.** Users needed for a given lift, or the smallest lift a given sample can detect.
- **Other designs.** What a test on whole cities, a switchback or a bandit costs, simulated before you run it.
- **Peeking simulation.** How fast false positives grow when a test is checked every day, and which stopping rules keep them in check.

The agent runs the scripts and explains the output. It never computes the statistics itself.

## Install

Copy the `ab-test-auditor` folder into your agent's skills directory. You need Python 3.11 or newer with numpy, pandas and scipy.

You can also get it from the [Agensi marketplace](https://agensi.io/skills/ab-test-auditor), where it is listed for free and can be loaded straight into a connected agent. The Agensi listing ships a shorter 300-row example file. This repository has the full 5,000-row example used for the numbers below.

## Try it

```
python scripts/audit.py --csv examples/example.csv --treatment-col treatment --outcome-col converted --covariates prior_visits,age
```

On the synthetic example, the raw effect is +2.68 points (95% CI 1.43 to 3.92). Adjusted for prior visits and age it drops to +1.34 points (0.11 to 2.57). The balance check shows why: treated users had many more prior visits (SMD 0.44), because assignment in this fake test leaned on that variable. The sample ratio p-value is 0.008, which does not cross the 0.001 alarm line but is worth a look. The verdict is therefore `stop`: adjusting repairs only the differences you measured.

```
python scripts/peeking.py --baseline-rate 0.05 --n-per-arm 20000 --looks 5,20
```

With no true effect, checking at every one of 20 looks and stopping at the first significant result gives a false positive rate near 25%. The Pocock and O'Brien-Fleming boundaries stay near the planned 5%.

## Scripts

### Several rows per user

If the file has one row per visit or order, name the user column and every check counts users instead of rows:

```
python scripts/audit.py --csv visits.csv --treatment-col treatment --outcome-col converted --unit-col user_id --per-unit max
```

This matters. In 400 simulated tests with no effect (200 users, 10 visits each), counting visits as users found a "significant" difference in 29% of them. Counting users found one in 5.5%.

### Ratios such as clicks per page view

```
python scripts/audit.py --csv sessions.csv --treatment-col treatment --outcome-col clicks --denominator-col page_views --unit-col user_id
```

The standard error comes from the delta method, over users. In simulated tests with no effect (400 users who see 11 pages on average), treating page views as independent found a "significant" difference in 45% of 400 tests. This way found one in 5.3% of 4,000.

### When a plain A/B test does not fit

Three simulations show what another design costs before anyone runs it. The numbers move by a point or two between NumPy versions.

**Whole cities or shops.** If people in the same city affect each other, the city has to be the unit:

```
python scripts/designs.py clusters --baseline-rate 0.05 --relative-lift 0.1 --cluster-size 1000 --icc 0.01
```

This needs 345 cities per arm. If the cities are ignored and users are counted, a test with no effect looks "significant" in about 56% of the tests.

**One shared market.** When every buyer sees the same prices or stock, the whole market can switch between the versions over time:

```
python scripts/designs.py switchback --baseline-rate 0.05 --relative-lift 0.1 --days 28 --users-per-hour 200
```

If half of a switch takes an hour to be felt, one-hour periods measure only about 38% of the effect and 12-hour periods about 88%. Counting users instead of periods raises a false alarm about 25% of the time with 12-hour periods.

**Losing sales during the test hurts.** A bandit moves traffic to the version that is winning:

```
python scripts/designs.py bandit --rates 0.05,0.055 --users 40000
```

It cuts the conversions lost during the test from about 100 to about 37. The price is the measurement: with no real difference, an ordinary significance test on its data finds one in about 13% instead of 5%. Use a bandit to earn, and an equal split to learn.

| Script | Purpose |
|---|---|
| `scripts/audit.py` | Sample ratio, balance and effect in one call, with a verdict: stop, check first, or read the effect |
| `scripts/srm.py` | Sample ratio mismatch check |
| `scripts/balance.py` | Standardized mean differences with FDR-corrected p-values |
| `scripts/effect.py` | Raw and covariate-adjusted effect |
| `scripts/power.py` | Sample size and minimum detectable effect |
| `scripts/peeking.py` | Simulation of repeated looks |
| `scripts/designs.py` | Simulation of group, switchback and bandit designs |

Every script prints JSON and exits with code 2 and a one-line error when the input is wrong.

108 tests check the statistics against known answers (a fixed boundary of 1.96 at one look, a textbook sample size, bias removed by adjustment) and check that every number quoted above comes from the example file. Run them with `python -m pytest`.

## Scope

Binary treatment, independent users (repeated rows are combined with `--unit-col`), pre-treatment covariates. Power, peeking and design tools assume a binary outcome. The full list of limits is in `SKILL.md`.

The methods are a trimmed, generalized version of the validation layer in [uplift-analyzer](https://github.com/dbechrakis/uplift-analyzer), which applies them to the Criteo uplift dataset. This skill ships no data and needs no network.

## License

MIT. See `LICENSE`.
