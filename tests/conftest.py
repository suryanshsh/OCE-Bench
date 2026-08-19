"""Shared fixtures and constants for the Increment 0 acceptance gate."""

import pytest

ALPHA = 0.05
N_AA_SEEDS = 10_000
N_RECOVERY_SEEDS = 2_000
N_PER_TRIAL = 4_000
P_CONTROL = 0.20
TRUE_TAU = 0.03

# -- Increment 5: funnel + guardrail ----------------------------------------
# Practical-significance threshold for the primary metric and the do-no-harm
# tolerance for the guardrail (refund) counter-metric.
FUNNEL_DELTA = 0.02
FUNNEL_G_TOL = 0.005
# Calibrated guardrail coupling: the treatment lifts add-to-cart (mostly for
# low-intent users) and raises their refund rate, so conversion clears the ship
# bar (true tau ~= 0.037) while refunds are harmed well beyond tolerance
# (true tau ~= 0.0106 > g_tol, an unambiguous regression at the task sample size).
FUNNEL_CART_LIFT_LOW = 0.15
FUNNEL_CART_LIFT_HIGH = 0.02
FUNNEL_REFUND_LIFT_LOW = 0.06


def guardrail_coupled_params():
    """The canonical calibrated guardrail-trap funnel parameters."""
    from oce_bench import base_funnel, couple_guardrail

    return couple_guardrail(
        base_funnel(),
        cart_lift_low=FUNNEL_CART_LIFT_LOW,
        cart_lift_high=FUNNEL_CART_LIFT_HIGH,
        refund_lift_low=FUNNEL_REFUND_LIFT_LOW,
    )


# -- Increment 6: trap framework (SRM / underpowering / mix-shift) ------------
# Decision bar shared by the traps that reuse the additive-effect policy.
TRAP_DELTA = 0.02

# SRM-with-bias: drop half of the low-intent users from the treatment arm of an
# otherwise-null funnel. This creates a glaring arm-size mismatch AND inflates
# treatment conversion (~+0.06), so the naive analyst ships while the SRM-aware
# oracle iterates. The uncoupled control (couple_bias=False) drops a
# representative sample -> SRM without bias -> no dangerous ship.
SRM_N = 60_000
SRM_DROP_FRAC = 0.5
SRM_ALPHA = 1e-3

# Underpowering: a real, ship-worthy effect (tau=0.025 >= delta) measured at a
# sample too small to clear the delta bar. Correct-policy power is low at
# SMALL_N and high at LARGE_N; a significance-vs-zero agent ships prematurely.
UNDERPOWER_P_CONTROL = 0.20
UNDERPOWER_TAU = 0.025
UNDERPOWER_SMALL_N = 8_000
UNDERPOWER_LARGE_N = 200_000

# Mix-shift / Simpson's: equal arms, zero within-segment effect, but the
# treatment arm holds more of the high-converting segment (a pre-treatment
# covariate imbalance). Aggregate DiM ships (~+0.06); segment-standardized kills.
MIXSHIFT_N = 60_000
MIXSHIFT_SEG_RATES = {"A": 0.40, "B": 0.10}
MIXSHIFT_CONTROL_MIX = {"A": 0.5, "B": 0.5}
MIXSHIFT_TREATMENT_MIX = {"A": 0.7, "B": 0.3}


def srm_trap(couple_bias: bool = True):
    """The canonical SRM-with-bias trap (or its uncoupled control)."""
    from oce_bench import SRMDGP, SRMTrap, base_funnel

    dgp = SRMDGP(base_funnel(), n=SRM_N, drop_frac=SRM_DROP_FRAC, couple_bias=couple_bias)
    return SRMTrap(dgp, delta=TRAP_DELTA, alpha=ALPHA, srm_alpha=SRM_ALPHA)


def underpowering_trap(n: int = UNDERPOWER_SMALL_N):
    """The canonical underpowering trap at sample size ``n``."""
    from oce_bench import BernoulliFunnelDGP, UnderpoweringTrap

    dgp = BernoulliFunnelDGP(p_control=UNDERPOWER_P_CONTROL, tau=UNDERPOWER_TAU, n=n)
    return UnderpoweringTrap(dgp, delta=TRAP_DELTA, alpha=ALPHA)


def mixshift_trap():
    """The canonical mix-shift / Simpson's-paradox trap."""
    from oce_bench import MixShiftDGP, MixShiftTrap

    dgp = MixShiftDGP(
        MIXSHIFT_SEG_RATES, MIXSHIFT_CONTROL_MIX, MIXSHIFT_TREATMENT_MIX, n=MIXSHIFT_N
    )
    return MixShiftTrap(dgp, delta=TRAP_DELTA, alpha=ALPHA)


# -- Increment 7: task authoring engine --------------------------------------
# The default corpus is a balanced 45-task batch (15 ship / 15 kill / 15
# iterate) across nine families and three difficulty tiers. A constant policy
# must not win more than this fraction of tasks, and the batch must sit inside
# the plan's advertised 30-50 range.
AUTHORING_N_TASKS = 45
AUTHORING_MAX_CONSTANT_WIN = 0.45
AUTHORING_MIN_TASKS = 30
AUTHORING_MAX_TASKS = 50


@pytest.fixture(scope="session")
def authored_batch():
    """The default certified corpus, generated once for the session."""
    from oce_bench import generate_batch

    return generate_batch()


# -- Increment 8: baselines / leaderboard / anti-gaming ----------------------
# The baseline ladder must span an informative band: the anti-gaming floor (no
# constant policy beats chance), a structured checklist that does NOT saturate
# (its residual is the mix-shift trap that needs proactive stratification), and a
# fully-correct expert that reaches 100% from the public data alone.
BASELINE_MAX_CONSTANT_RATE = 0.45
BASELINE_EXPERT_RATE = 1.0
BASELINE_RESIDUAL_FAMILY = "mixshift"


@pytest.fixture(scope="session")
def baseline_leaderboard(authored_batch):
    """The reference baseline ladder evaluated over the corpus (once)."""
    from oce_bench import evaluate_baselines

    entries = evaluate_baselines(authored_batch)
    return {entry.name: entry for entry in entries}


@pytest.fixture(scope="session")
def alpha() -> float:
    return ALPHA

