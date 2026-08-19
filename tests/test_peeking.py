"""Peeking-trap gate (Increment 4) — the first task that actually tests something.

Two acceptance checks:

1. A certified peeking instance exists and *discriminates*: the wait-to-horizon
   oracle -> KILL scores 1 on the shared grader, while the peeker -> SHIP scores
   0. The instance is a clean null (horizon CI below delta).
2. The trap's realization rate is measured, and naive peeking demonstrably
   inflates the false-ship rate relative to a Bonferroni-valid monitor and the
   wait-to-horizon oracle (which is never fooled under the null).
"""

from oce_bench import (
    Decision,
    TrajectoryDGP,
    certify_peeking_seed,
    correct_decision,
    find_peeking_seed,
    first_favorable_significant,
    measure_realization,
    running_looks,
    score,
)

P_CONTROL = 0.20
TAU_NULL = 0.0
N_PER_DAY = 1000
N_DAYS = 14
DELTA = 0.02
ALPHA = 0.05
N_SEEDS = 2000


def _null_dgp() -> TrajectoryDGP:
    return TrajectoryDGP(P_CONTROL, TAU_NULL, N_PER_DAY, N_DAYS)


# -- gate 1: a certified instance that discriminates -------------------------


def test_finds_and_certifies_peeking_instance():
    cert = find_peeking_seed(_null_dgp(), DELTA, ALPHA, max_seeds=500)
    assert cert is not None

    assert cert.oracle_decision is Decision.KILL
    assert cert.peeker_decision is Decision.SHIP
    assert set(cert.acceptable) == {Decision.KILL}
    # The peeker stops strictly before the planned end (that is the "peek").
    assert 1 <= cert.stop_day < cert.horizon == N_DAYS
    # It is a genuinely clean null: the horizon interval sits below delta.
    assert cert.horizon_result.ci_high < DELTA

    # Tie to the real 0/1 scorer: oracle passes, peeker fails.
    assert score({"decision": "kill"}, set(cert.acceptable)) == 1
    assert score({"decision": "ship"}, set(cert.acceptable)) == 0


def test_certification_is_deterministic():
    dgp = _null_dgp()
    cert = find_peeking_seed(dgp, DELTA, ALPHA, max_seeds=500)
    again = certify_peeking_seed(dgp, cert.seed, DELTA, ALPHA)
    assert again is not None
    assert (again.seed, again.stop_day, again.horizon) == (
        cert.seed,
        cert.stop_day,
        cert.horizon,
    )
    assert again.acceptable == cert.acceptable


def test_peeker_trigger_and_horizon_kill_agree_with_certificate():
    dgp = _null_dgp()
    cert = find_peeking_seed(dgp, DELTA, ALPHA, max_seeds=500)
    looks = running_looks(dgp.generate(cert.seed).data)

    # The peeker's stop is genuinely favourable-significant at that day.
    stop = first_favorable_significant(looks[:-1], ALPHA)
    assert stop is not None and stop.day == cert.stop_day
    assert stop.result.tau_hat > 0 and stop.result.p_value < ALPHA

    # The correct horizon analysis kills.
    assert correct_decision(looks[-1].result, DELTA) == {Decision.KILL}


# -- gate 2: realization rate measured; peeking inflates false-ship ----------


def test_peeking_inflates_false_ship_vs_valid_monitor():
    rep = measure_realization(_null_dgp(), DELTA, ALPHA, n_seeds=N_SEEDS)

    # The trap realizes often enough that rejection-sampling is cheap.
    assert rep.realization_rate > 0.025

    # The wait-to-horizon oracle is never fooled by a null.
    assert rep.oracle_ship_rate <= 0.005
    # A Bonferroni-valid monitor controls the false-ship rate at ~alpha.
    assert rep.corrected_ship_rate < ALPHA
    # Naive peeking inflates it above the nominal level ...
    assert rep.peeker_ship_rate > ALPHA
    # ... and well beyond the valid monitor: that gap is the discrimination.
    assert rep.peeker_ship_rate > 3 * rep.corrected_ship_rate
