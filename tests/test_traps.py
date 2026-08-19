"""Generic trap-framework gate (Increment 6).

Every Increment-6 trap implements the same :class:`Trap` protocol, so the shared
certification and measurement machinery must work uniformly across all of them.
These checks run once per trap:

1. Protocol conformance and determinism of ``evaluate_seed``.
2. :func:`find_trap_seed` yields a certified instance whose oracle scores 1 and
   whose adversary scores 0 on the *shared* grader (not merely the policy).
3. :func:`measure_trap` shows systematic discrimination: the oracle is almost
   always correct, the adversary almost always wrong, and the trap realizes on
   a large majority of seeds.

Per-trap mechanism-specific checks (bias coupling, power, Simpson's reversal)
live in the dedicated test modules.
"""

import pytest

from oce_bench import (
    Decision,
    Trap,
    certify_trap,
    find_trap_seed,
    measure_trap,
    score,
)
from tests.conftest import mixshift_trap, srm_trap, underpowering_trap

N_SEEDS = 200


def _traps():
    return [
        ("srm", srm_trap()),
        ("underpowering", underpowering_trap()),
        ("mixshift", mixshift_trap()),
    ]


TRAPS = _traps()
IDS = [name for name, _ in TRAPS]
INSTANCES = [trap for _, trap in TRAPS]


@pytest.mark.parametrize("trap", INSTANCES, ids=IDS)
def test_conforms_to_protocol(trap):
    assert isinstance(trap, Trap)
    assert isinstance(trap.name, str) and trap.name


@pytest.mark.parametrize("trap", INSTANCES, ids=IDS)
def test_evaluate_seed_is_deterministic(trap):
    a = trap.evaluate_seed(0)
    b = trap.evaluate_seed(0)
    assert a.oracle_decision is b.oracle_decision
    assert a.adversary_decision is b.adversary_decision
    assert a.acceptable == b.acceptable
    assert a.is_trap_instance == b.is_trap_instance


@pytest.mark.parametrize("trap", INSTANCES, ids=IDS)
def test_finds_and_certifies_instance(trap):
    cert = find_trap_seed(trap, max_seeds=N_SEEDS)
    assert cert is not None, f"no certified instance for {trap.name}"
    assert cert.trap == trap.name

    # The oracle is acceptable and the adversary is not ...
    assert cert.oracle_decision in cert.acceptable
    assert cert.adversary_decision not in cert.acceptable
    # ... and this holds on the real 0/1 scorer, not just the policy.
    assert score({"decision": cert.oracle_decision.value}, set(cert.acceptable)) == 1
    assert score({"decision": cert.adversary_decision.value}, set(cert.acceptable)) == 0

    # Re-certifying the same seed reproduces the instance (tamper-proof).
    again = certify_trap(trap, cert.seed)
    assert again is not None
    assert again.oracle_decision is cert.oracle_decision
    assert again.adversary_decision is cert.adversary_decision


@pytest.mark.parametrize("trap", INSTANCES, ids=IDS)
def test_discriminates_across_seeds(trap):
    rep = measure_trap(trap, n_seeds=N_SEEDS)
    assert rep.trap == trap.name
    # The correct oracle is almost always right ...
    assert rep.oracle_correct_rate > 0.95
    # ... the lazy adversary is wrong on a clear majority of seeds ...
    assert rep.adversary_wrong_rate > 0.5
    # ... and the trap realizes (both conditions plus a genuine instance) often.
    assert rep.realization_rate > 0.5


def test_certify_trap_rejects_non_instance():
    # A seed that is not a trap instance must not certify. Use the uncoupled SRM
    # control, whose seeds are never dangerous-ship instances.
    control = srm_trap(couple_bias=False)
    assert find_trap_seed(control, max_seeds=N_SEEDS) is None
