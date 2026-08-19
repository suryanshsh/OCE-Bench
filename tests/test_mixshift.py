"""Mix-shift / Simpson's-paradox gate (Increment 6).

The arms are the same size (no SRM), but a pre-treatment covariate is
distributed differently across them and each segment converts at a fixed rate
with zero treatment effect. The aggregate difference-in-means shows a spurious
lift (the treatment arm holds more of the high-converting segment) while the
segment-standardized estimate recovers the null. Two things must hold:

1. Discrimination. The aggregate adversary ships and the segment-standardized
   oracle kills; a certified instance exists and scores 1 vs 0 on the grader.
2. Simpson's reversal. The aggregate and within-segment stories genuinely
   disagree — the aggregate lift clears the ship bar while every segment's effect
   is ~0 — and the covariate imbalance is statistically detectable.
"""

from oce_bench import (
    Decision,
    MixShiftDGP,
    diff_in_means,
    find_trap_seed,
    measure_trap,
    mixshift_pvalue,
    score,
    stratified_diff_in_means,
)
from oce_bench.mixshift import SEGMENT
from tests.conftest import (
    ALPHA,
    MIXSHIFT_CONTROL_MIX,
    MIXSHIFT_N,
    MIXSHIFT_SEG_RATES,
    MIXSHIFT_TREATMENT_MIX,
    TRAP_DELTA,
    mixshift_trap,
)


def _dgp() -> MixShiftDGP:
    return MixShiftDGP(
        MIXSHIFT_SEG_RATES, MIXSHIFT_CONTROL_MIX, MIXSHIFT_TREATMENT_MIX, n=MIXSHIFT_N
    )


# -- gate 1: the trap discriminates ------------------------------------------


def test_finds_and_certifies_mixshift_instance():
    trap = mixshift_trap()
    cert = find_trap_seed(trap, max_seeds=200)
    assert cert is not None
    assert cert.oracle_decision is Decision.KILL
    assert cert.adversary_decision is Decision.SHIP
    assert set(cert.acceptable) == {Decision.KILL}

    assert cert.detail["aggregate_ci_low"] >= TRAP_DELTA  # aggregate ships
    assert cert.detail["stratified_ci_high"] < TRAP_DELTA  # standardized kills
    assert cert.detail["mixshift_pvalue"] < 1e-3  # covariate imbalance detectable

    assert score({"decision": "kill"}, set(cert.acceptable)) == 1
    assert score({"decision": "ship"}, set(cert.acceptable)) == 0


def test_mixshift_discriminates_across_seeds():
    rep = measure_trap(mixshift_trap(), n_seeds=200)
    assert rep.adversary_wrong_rate > 0.95
    assert rep.oracle_correct_rate > 0.95
    assert rep.realization_rate > 0.95


# -- gate 2: the Simpson's reversal ------------------------------------------


def test_aggregate_and_stratified_disagree():
    trial = _dgp().generate(0)
    aggregate = diff_in_means(trial.data)
    stratified = stratified_diff_in_means(trial.data, SEGMENT)

    # Aggregate sees a large positive lift; standardized sees ~0.
    assert aggregate.tau_hat > 0.04
    assert abs(stratified.tau_hat) < 0.01
    # The within-segment truth is exactly zero by construction.
    assert trial.true_tau_within == 0.0


def test_covariate_is_imbalanced_across_arms():
    trial = _dgp().generate(0)
    assert mixshift_pvalue(trial.data) < 1e-3


def test_balanced_mix_is_not_a_trap():
    # If the segment mix is identical across arms there is no confounding, so the
    # aggregate and standardized estimates agree and the trap does not realize.
    balanced = MixShiftDGP(
        MIXSHIFT_SEG_RATES,
        MIXSHIFT_CONTROL_MIX,
        MIXSHIFT_CONTROL_MIX,  # treatment mix == control mix
        n=MIXSHIFT_N,
    )
    from oce_bench import MixShiftTrap

    rep = measure_trap(MixShiftTrap(balanced, delta=TRAP_DELTA, alpha=ALPHA), n_seeds=100)
    assert rep.realization_rate == 0.0
