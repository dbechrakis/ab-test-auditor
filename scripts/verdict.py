"""One decision from the three checks: may the effect be read at all?"""

from __future__ import annotations

STOP = "stop"
CHECK_FIRST = "check_first"
READ = "read_the_effect"
WATCH_ALPHA = 0.05  # a sample ratio p-value under this, but above the alarm line, is worth a look


def verdict(srm: dict, effect: dict, balance: dict | None, one_row_per_user: bool = False) -> dict:
    """The balance alarm uses the sample ratio check's strict alpha, so a sound test is rarely stopped by chance."""
    stop, look = [], []
    share = f"{srm['observed_share_treated']:.2%} of users are treated and the plan was {srm['expected_share_treated']:.2%}"
    if srm["mismatch"]:
        stop.append(f"Sample ratio mismatch: {share} (p = {srm['p_value']:.2g}).")
    elif srm["p_value"] < WATCH_ALPHA:
        look.append(f"The split is slightly off: {share} (p = {srm['p_value']:.2g}).")
    for row in balance["rows"] if balance else []:
        gap = f"'{row['covariate']}' differs between the arms (SMD {row['smd']:.2f}, corrected p = {row['p_value_fdr']:.2g})."
        if row["over_threshold"] and row["p_value_fdr"] < srm["alpha"]:
            stop.append(gap)
        elif row["over_threshold"] or row["significant_after_fdr"]:
            look.append(gap)
    decision = STOP if stop else CHECK_FIRST if look else READ
    estimate = effect.get("adjusted", effect["raw"])
    low, high = estimate["ci_low"], estimate["ci_high"]
    direction = "increase" if low > 0 else "decrease" if high < 0 else "inconclusive"
    not_checked = [] if balance else ["Covariate balance, because no covariates were given."]
    if not one_row_per_user:
        not_checked.append("Whether a user has several rows, because no --unit-col was given.")
    return {
        "decision": decision,
        "reasons": stop + look or ["No check raised a flag."],
        "effect_to_read": None if stop else "adjusted" if "adjusted" in effect else "raw",
        "effect_direction": None if stop else direction,
        "not_checked": not_checked,
    }
