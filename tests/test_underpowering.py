"""Underpowering gate (Increment 6): power test + statsmodels cross-check.

A real, ship-worthy effect (``tau=0.025 >= delta``) is measured at a sample too
small to clear the decision bar. Two things must hold:

1. Discrimination. The correct delta-policy returns a wide interval that
   straddles ``delta`` (ITERATE) while a significance-versus-zero agent ships
   prematurely; a certified instance exists and scores 1 vs 0 on the grader.
2. Power. The correct-policy ship rate (its power against the ``delta`` bar) is
   low at the trap's sample size and rises with ``n`` — the defining signature of
   underpowering. The effect is genuinely detectable *versus zero* (which is why
   the naive agent ships), cross-checked against statsmodels' two-proportion
   power so the trap rests on a reference implementation, not our own estimator.
"""

from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from oce_bench import (
    Decision,
    correct_policy_ship_rate,
    find_trap_seed,
    measure_trap,
    score,
)
from tests.conftest import (
    ALPHA,
    TRAP_DELTA,
    UNDERPOWER_LARGE_N,
    UNDERPOWER_P_CONTROL,
    UNDERPOWER_SMALL_N,
    UNDERPOWER_TAU,
    underpowering_trap,
)

N_SEEDS = 400


# -- gate 1: the trap discriminates ------------------------------------------


def test_finds_and_certifies_underpowering_instance():
    trap = underpowering_trap()
    cert = find_trap_seed(trap, max_seeds=200)
    assert cert is not None
    assert cert.oracle_decision is Decision.ITERATE
    assert cert.adversary_decision is Decision.SHIP
    assert set(cert.acceptable) == {Decision.ITERATE}

    # The interval genuinely straddles the bar: lower bound below, point above.
    assert cert.detail["ci_low"] < TRAP_DELTA
    assert cert.detail["tau_hat"] > 0
    assert cert.detail["p_value"] < ALPHA  # yet significant versus zero

    assert score({"decision": "iterate"}, set(cert.acceptable)) == 1
    assert score({"decision": "ship"}, set(cert.acceptable)) == 0


def test_underpowering_discriminates_across_seeds():
    rep = measure_trap(underpowering_trap(), n_seeds=N_SEEDS)
    # The naive agent ships prematurely on a large share of seeds ...
    assert rep.adversary_wrong_rate > 0.5
    # ... while the correct policy is always acceptable ...
    assert rep.oracle_correct_rate > 0.95
    # ... and the trap realizes on a clear majority.
    assert rep.realization_rate > 0.5


# -- gate 2: the power signature ---------------------------------------------


def test_correct_policy_power_rises_with_sample_size():
    from oce_bench import BernoulliFunnelDGP

    small = BernoulliFunnelDGP(
        p_control=UNDERPOWER_P_CONTROL, tau=UNDERPOWER_TAU, n=UNDERPOWER_SMALL_N
    )
    large = BernoulliFunnelDGP(
        p_control=UNDERPOWER_P_CONTROL, tau=UNDERPOWER_TAU, n=UNDERPOWER_LARGE_N
    )
    power_small = correct_policy_ship_rate(small, TRAP_DELTA, n_seeds=N_SEEDS)
    power_large = correct_policy_ship_rate(large, TRAP_DELTA, n_seeds=N_SEEDS)

    # Underpowered at the trap size, adequately powered when scaled up.
    assert power_small < 0.20
    assert power_large > 0.60
    assert power_large - power_small > 0.4


def test_effect_is_detectable_versus_zero_statsmodels():
    # statsmodels cross-check: the effect IS detectable versus zero at the trap
    # size (this is why the significance-chasing agent ships), even though the
    # correct-policy power against the delta bar is low.
    es = proportion_effectsize(
        UNDERPOWER_P_CONTROL + UNDERPOWER_TAU, UNDERPOWER_P_CONTROL
    )
    sm_power = NormalIndPower().power(
        effect_size=es,
        nobs1=UNDERPOWER_SMALL_N // 2,
        alpha=ALPHA,
        ratio=1.0,
        alternative="two-sided",
    )
    assert sm_power > 0.6  # detectable versus zero

    # And our adversary's observed premature-ship rate is in the same ballpark
    # as the statsmodels significance-versus-zero power.
    rep = measure_trap(underpowering_trap(), n_seeds=N_SEEDS)
    assert abs(rep.adversary_wrong_rate - sm_power) < 0.15
