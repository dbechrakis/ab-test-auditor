---
name: ab-test-auditor
description: Audit an A/B test or randomized experiment from a CSV. Runs sample ratio, covariate balance, raw versus covariate-adjusted effect, sample size planning, a peeking simulation and simulations of group, switchback and bandit designs, using scripts so the numbers are computed and never guessed.
---

# AB Test Auditor

Use this skill when someone has results from an A/B test or any randomized experiment and wants to know whether they can trust them. It also covers planning: how many users a test needs, and what happens to false positives when people check results every day.

The statistics live in the scripts. Your job is to run them, read the output, and explain it in plain language.

## Rules for the agent

1. Never compute a statistic yourself. Run the script and quote its output.
2. Report every effect with its confidence interval, not only the point estimate.
3. State the limits next to each claim. If a check fails or the data does not fit the assumptions below, say so before giving any conclusion.
4. Do not call a result significant because a p-value is small. Check the sample ratio and the balance first. A broken assignment makes the effect meaningless.
5. Ask the user which columns are the treatment, the outcome and the covariates. Do not guess.
6. Ask whether one user can have several rows, for example one per visit or order. If so, use `--unit-col`. Never read an effect from rows that were counted as users.

## Requirements

Python 3.11 or newer with numpy, pandas and scipy. The skill does not install anything. If an import fails, tell the user which package is missing and let them install it.

## Input

One CSV file, one row per user (or per randomization unit), or several rows per user together with a column that names the user.

- A treatment column containing only 1 (treated) and 0 (control).
- A numeric outcome column. Binary (0/1) or continuous both work for the effect check.
- Optional numeric covariates measured before the treatment. Encode categories as 0/1 columns first and leave one level out, because a full set always adds up to 1. A covariate that is constant or an exact combination of the others stops the scripts with its name.

Rows with missing values stop the scripts with a clear message. Pass `--dropna` to drop those rows. The output reports how many were dropped.

## Workflow

Run all commands from this skill's folder. Every script prints JSON.

### 1. Audit the experiment you already ran

```
python scripts/audit.py --csv data.csv --treatment-col treatment --outcome-col converted --covariates prior_visits,age
```

This runs the sample ratio check, the balance check and the effect estimates together, and starts with a `verdict`. To run them one at a time use `scripts/srm.py`, `scripts/balance.py` and `scripts/effect.py`. They take the same `--csv` and `--treatment-col` arguments.

When a user can have several rows, add the column that names the user and say how the rows become one outcome:

```
python scripts/audit.py --csv visits.csv --treatment-col treatment --outcome-col converted --unit-col user_id --per-unit max
```

`max` answers "did the user convert at least once", `sum` is the user's total (orders, revenue) and `mean` is the average over the user's rows. They are different questions, so ask the user which one they mean. Every check then counts users and not rows. The scripts stop if a user has rows in both arms. A covariate is averaged over the user's rows, and any covariate that changes within a user is listed under `covariates_that_vary_within_a_unit`: ask whether it was really measured before the treatment.

For a ratio of totals, such as clicks per page view or revenue per order, name both columns:

```
python scripts/audit.py --csv sessions.csv --treatment-col treatment --outcome-col clicks --denominator-col page_views --unit-col user_id
```

The effect is then the difference between the two arms' ratios, with a standard error that counts users (delta method). A user's rows are summed, so leave `--per-unit` out. Ask the user whether the treatment can change the denominator itself. If it can, check that column as an outcome of its own too, because a ratio can rise only because the denominator fell.

Use `--expected-share 0.5` to set the planned share of treated users. The default is 0.5.

### 2. Plan the next test

```
python scripts/power.py sample-size --baseline-rate 0.05 --relative-lift 0.1
python scripts/power.py mde --baseline-rate 0.05 --n-total 40000
```

`sample-size` returns the users needed to detect a lift. `mde` returns the smallest lift a given sample can detect. Both are for conversion-rate (binary) outcomes. The defaults are alpha 0.05, power 0.8 and a 50/50 split.

### 3. Show what peeking costs

```
python scripts/peeking.py --baseline-rate 0.05 --n-per-arm 20000 --looks 5,20
```

This simulates tests with no true effect and checks the result at every look. It compares five rules: one look at the end (`fixed`), a naive check at every look (`peek`), a Bonferroni correction, and the Pocock and O'Brien-Fleming group sequential boundaries. Add `--relative-lift 0.1` to see power instead of false positives. The default seed is 42, so output is reproducible. Change it with `--seed`.

### 4. Choose another design when a plain A/B test does not fit

Ask first why a plain test does not fit. Then run the matching simulation with the user's own numbers:

```
python scripts/designs.py clusters --baseline-rate 0.05 --relative-lift 0.1 --cluster-size 1000 --icc 0.01
python scripts/designs.py switchback --baseline-rate 0.05 --relative-lift 0.1 --days 28 --users-per-hour 200 --period-hours 1,4,12,24
python scripts/designs.py bandit --rates 0.05,0.055 --users 40000
```

- `clusters`: people in the same city or shop affect each other, so the whole group gets one arm. `--icc` is the share of the variation that lies between groups. Ask for past data to estimate it, and if there is none, run a low and a high value. `--clusters-per-arm` shows what a fixed number of groups can do.
- `switchback`: everyone shares one market (prices, stock, drivers), so the whole market switches between the arms. `--carryover-half-life` is the hours until half of a switch is felt, and `--washout-hours` drops the start of each period.
- `bandit`: losing sales during the test matters more than measuring the effect. The first rate is the current version.

## How to read the output

- **Verdict.** Lead your answer with it and give its reasons.
  - `stop`: the assignment or the logging looks broken. Do not present any effect as the result of the test, even though the numbers are in the output.
  - `check_first`: something is unusual but can happen by chance. Name it, ask the user whether they can explain it, then give the effect with that caveat.
  - `read_the_effect`: no check raised a flag. Read the estimate named in `effect_to_read`. If `effect_direction` is `inconclusive`, the interval includes zero: say the test did not settle the question, not that there is no effect.
  - Repeat anything listed under `not_checked`.
- **Sample ratio.** The check compares the observed treated share with the planned share. `mismatch: true` at alpha 0.001 means the assignment or the logging is probably broken. Stop and investigate before reading anything else. A p-value between 0.001 and 0.05 is not a failure, but mention it.
- **Balance.** The standardized mean difference (SMD) shows how far the arms differ on each covariate. Above 0.1 is the usual flag. The FDR column corrects the p-values for testing many covariates. Imbalance in a properly randomized test is rare, so a flag is a reason to look at how users were assigned.
- **Effect.** The raw effect is the plain difference in means. The adjusted effect controls for the covariates you gave and is computed with a model that lets the covariate effects differ by arm, with robust standard errors. When the two disagree by more than their uncertainty, assignment probably depended on those covariates. Say so, and prefer the adjusted number only when the covariates were measured before the treatment.
- **Peeking.** With no true effect, a rule that works keeps the rate near alpha. The naive `peek` rule does not. The simulation has Monte Carlo error, reported as `monte_carlo_se_max`.

- **Other designs.** In `clusters` and `switchback`, quote the numbers under `counting_groups` or `counting_periods`. The `counting_users` numbers show the mistake, not an option. In `switchback`, weigh `share_of_true_effect_measured` against `power`: short periods have more of them but miss part of the effect. In `bandit`, give both sides: fewer `conversions_lost_to_testing`, and a worse `interval_covers_true_lift` and false positive rate.

## Limits to state when relevant

- The design simulations answer "if the world looks like this". Their inputs (ICC, carry-over, market noise, rates) are assumptions, so name them next to every number. Groups are equal in size, a switchback has one market with no time-of-day pattern, and the bandit is Thompson sampling with rates that do not change over time.
- Treatment must be binary and assigned to individual units. Tests that assign whole groups (shops, cities) to an arm can use `--unit-col` with the group, but need many groups. `scripts/designs.py clusters` plans such a test. Network experiments need other methods.
- Users are assumed independent. Several rows per user break the standard errors unless you pass `--unit-col`.
- `--denominator-col` and `--per-unit mean` answer different questions. The first weighs users by how much they did, the second gives every user the same weight.
- Adjustment is only valid for covariates measured before the treatment. Never adjust for something the treatment can change.
- The power and peeking tools assume a binary outcome and equal arm sizes in the simulation.
- The scripts check balance with per-covariate tests only. They do not fit a model that predicts assignment.
- The verdict covers the assignment and the interval only. It does not know whether the test was stopped early, how long it ran or what the change costs.
- A significant effect is not automatically a useful one. Report the size of the interval next to the cost or value at stake.

## What this skill touches

It reads only the CSV path the user provides. It does not use the network, run other programs, read environment variables or write files. All output goes to the terminal.

A small synthetic file is in `examples/example.csv` with columns `treatment`, `converted`, `prior_visits` and `age`.
