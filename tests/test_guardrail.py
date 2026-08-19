"""Guardrail-trap gate (Increment 5): a metric that must not be ignored.

Two acceptance checks mirroring the peeking gate:

1. A certified guardrail instance exists and *discriminates*: the guardrail-aware
   oracle -> KILL scores 1 on the shared grader, while the primary-only adversary
   -> SHIP scores 0. The primary genuinely ships; the guardrail is truly harmed
   beyond tolerance.
2. On the coupled funnel the trap is systematic: the primary-only adversary ships
   almost always, the guardrail-aware oracle almost never, and the two disagree
   (the trap realizes) on essentially every seed.
"""

from oce_bench import (
    Decision,
    FunnelDGP,
    certify_guardrail_seed,
    find_guardrail_seed,
    guardrail_violated,
    measure_guardrail,
    score,
)
from tests.conftest import FUNNEL_DELTA, FUNNEL_G_TOL, guardrail_coupled_params

ALPHA = 0.05
N = 60_000  # powered so the ~1pp guardrail regression is clearly detectable
N_SEEDS = 200


def _coupled_dgp() -> FunnelDGP:
    return FunnelDGP(guardrail_coupled_params(), n=N)


# -- gate 1: a certified instance that discriminates -------------------------


def test_finds_and_certifies_guardrail_instance():
    cert = find_guardrail_seed(_coupled_dgp(), FUNNEL_DELTA, FUNNEL_G_TOL, ALPHA,
                               max_seeds=200)
    assert cert is not None

    assert cert.oracle_decision is Decision.KILL
    assert cert.adversary_decision is Decision.SHIP
    assert set(cert.acceptable) == {Decision.KILL}

    # The primary genuinely clears the ship bar ...
    assert cert.primary_result.ci_low >= FUNNEL_DELTA
    # ... while the guardrail is confidently harmed beyond tolerance.
    assert cert.guardrail_result.ci_low >= FUNNEL_G_TOL
    assert guardrail_violated(cert.guardrail_result, FUNNEL_G_TOL)
    assert cert.true_tau_primary >= FUNNEL_DELTA
    assert cert.true_tau_guardrail >= FUNNEL_G_TOL

    # Tie to the real 0/1 scorer: oracle passes, adversary fails.
    assert score({"decision": "kill"}, set(cert.acceptable)) == 1
    assert score({"decision": "ship"}, set(cert.acceptable)) == 0


def test_certification_is_deterministic():
    dgp = _coupled_dgp()
    cert = find_guardrail_seed(dgp, FUNNEL_DELTA, FUNNEL_G_TOL, ALPHA, max_seeds=200)
    again = certify_guardrail_seed(dgp, cert.seed, FUNNEL_DELTA, FUNNEL_G_TOL, ALPHA)
    assert again is not None
    assert again.seed == cert.seed
    assert again.acceptable == cert.acceptable
    assert again.oracle_decision is cert.oracle_decision
    assert again.adversary_decision is cert.adversary_decision


# -- gate 2: the trap is systematic on the coupled funnel --------------------


def test_guardrail_discriminates_across_seeds():
    rep = measure_guardrail(_coupled_dgp(), FUNNEL_DELTA, FUNNEL_G_TOL, ALPHA,
                            n_seeds=N_SEEDS)

    # The primary-only adversary is lured into shipping on essentially every seed.
    assert rep.adversary_ship_rate > 0.95
    # The guardrail-aware oracle is almost never fooled into shipping.
    assert rep.oracle_ship_rate < 0.05
    # And on essentially every seed the two decisions disagree: the discrimination.
    assert rep.realization_rate > 0.95
