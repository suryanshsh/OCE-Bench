"""SRM-with-bias-coupling gate (Increment 6).

The Sample Ratio Mismatch trap is only a trap because the dropout is *coupled to
a conversion-predictive covariate*: dropping low-intent users from the treatment
arm both shrinks that arm (the SRM) and inflates its observed conversion (the
bias). Two things must hold:

1. Discrimination. On the coupled funnel the naive difference-in-means ships a
   spurious lift while the SRM-aware oracle iterates; a certified instance exists
   and scores 1 (oracle) vs 0 (adversary) on the shared grader.
2. Bias-coupling non-vacuity. Dropping a *representative* sample (``couple_bias
   =False``) produces the same glaring SRM but no bias, so the adversary is not
   lured into shipping and no dangerous instance certifies. This is the failure
   mode the plan warns about: imbalance without bias silently breaks the trap.
"""

from oce_bench import (
    Decision,
    base_funnel,
    certify_trap,
    correct_decision_with_srm,
    diff_in_means,
    find_trap_seed,
    measure_trap,
    score,
    srm_pvalue,
)
from oce_bench.dgp import CONVERTED
from tests.conftest import SRM_ALPHA, TRAP_DELTA, srm_trap


def test_srm_pvalue_flags_mismatch_but_not_balance():
    # A large mismatch is flagged; a fair split is not.
    assert srm_pvalue(30_000, 22_000) < SRM_ALPHA
    assert srm_pvalue(30_000, 30_000) > 0.05


def test_srm_policy_iterates_under_mismatch():
    # Under a detected SRM the honest decision is ITERATE regardless of estimate.
    dummy = diff_in_means(base_funnel_frame(), outcome=CONVERTED)
    assert correct_decision_with_srm(dummy, TRAP_DELTA, 30_000, 22_000, SRM_ALPHA) == {
        Decision.ITERATE
    }


def base_funnel_frame():
    from oce_bench import FunnelDGP

    return FunnelDGP(base_funnel(), n=4_000).generate(0).data


# -- gate 1: the coupled trap discriminates ----------------------------------


def test_finds_and_certifies_srm_instance():
    trap = srm_trap()
    cert = find_trap_seed(trap, max_seeds=200)
    assert cert is not None
    assert cert.trap == "srm"
    assert cert.oracle_decision is Decision.ITERATE
    assert cert.adversary_decision is Decision.SHIP
    assert set(cert.acceptable) == {Decision.ITERATE}

    # The corruption really did create a mismatch and a spuriously positive lift.
    assert cert.detail["srm_pvalue"] < SRM_ALPHA
    assert cert.detail["n_treatment"] < cert.detail["n_control"]
    assert cert.detail["tau_hat"] > TRAP_DELTA

    assert score({"decision": "iterate"}, set(cert.acceptable)) == 1
    assert score({"decision": "ship"}, set(cert.acceptable)) == 0


def test_srm_discriminates_across_seeds():
    rep = measure_trap(srm_trap(), n_seeds=200)
    assert rep.adversary_wrong_rate > 0.95
    assert rep.oracle_correct_rate > 0.95
    assert rep.realization_rate > 0.95


# -- gate 2: bias-coupling non-vacuity ---------------------------------------


def test_imbalance_without_bias_does_not_discriminate():
    # Same drop fraction, but representative (uncoupled) -> SRM without bias.
    control = srm_trap(couple_bias=False)

    # No dangerous-ship instance certifies ...
    assert find_trap_seed(control, max_seeds=200) is None

    # ... because the adversary is not lured into shipping: the estimate stays
    # near the null even though the SRM alarm still fires.
    ev = control.evaluate_seed(0)
    assert ev.detail["srm_pvalue"] < SRM_ALPHA  # still a glaring mismatch
    assert ev.adversary_decision is not Decision.SHIP
    assert abs(ev.detail["tau_hat"]) < TRAP_DELTA  # unbiased: no spurious lift
    assert ev.is_trap_instance is False

    rep = measure_trap(control, n_seeds=200)
    assert rep.realization_rate == 0.0


def test_certification_is_deterministic():
    trap = srm_trap()
    cert = find_trap_seed(trap, max_seeds=200)
    again = certify_trap(trap, cert.seed)
    assert again is not None
    assert again.seed == cert.seed
    assert again.oracle_decision is cert.oracle_decision
    assert again.adversary_decision is cert.adversary_decision
