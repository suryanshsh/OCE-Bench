"""Decision-policy gate (Increment 1).

Verifies the three-way ship/kill/iterate policy on clean, well-powered
instances and its certification against ground truth, plus the acceptable-set
behaviour at the practical-significance boundary.
"""

from oce_bench import (
    BernoulliFunnelDGP,
    Decision,
    correct_decision,
    diff_in_means,
    is_clean_decisive,
    truth_label,
)

DELTA = 0.02  # practical-significance threshold: 2 percentage points
P_CONTROL = 0.20
N_POWERED = 60_000
N_UNDERPOWERED = 200


def _decide(tau: float, n: int, seed: int, boundary_tol: float = 0.0):
    dgp = BernoulliFunnelDGP(p_control=P_CONTROL, tau=tau, n=n)
    res = diff_in_means(dgp.generate(seed).data)
    return res, correct_decision(res, DELTA, boundary_tol=boundary_tol)


def test_clean_ship_instance():
    # tau = 0.05 well above delta, well powered -> confident SHIP.
    res, acc = _decide(tau=0.05, n=N_POWERED, seed=1)
    assert acc == {Decision.SHIP}
    assert is_clean_decisive(res, true_tau=0.05, delta=DELTA)


def test_clean_kill_null_instance():
    # tau = 0, well powered -> CI tightly around 0, below delta -> KILL.
    res, acc = _decide(tau=0.0, n=N_POWERED, seed=2)
    assert acc == {Decision.KILL}
    assert is_clean_decisive(res, true_tau=0.0, delta=DELTA)


def test_clean_kill_real_but_trivial_instance():
    # tau = 0.005 is real but below the practical bar; well powered -> KILL.
    res, acc = _decide(tau=0.005, n=N_POWERED, seed=3)
    assert acc == {Decision.KILL}
    assert is_clean_decisive(res, true_tau=0.005, delta=DELTA)


def test_underpowered_instance_is_iterate():
    # Large true effect but tiny n -> wide CI straddles delta -> ITERATE.
    res, acc = _decide(tau=0.05, n=N_UNDERPOWERED, seed=4)
    assert acc == {Decision.ITERATE}
    # Inconclusive task is NOT a clean decisive ship/kill task.
    assert not is_clean_decisive(res, true_tau=0.05, delta=DELTA)


def test_truth_label_threshold():
    assert truth_label(0.05, DELTA) is Decision.SHIP
    assert truth_label(0.02, DELTA) is Decision.SHIP  # exactly at the bar
    assert truth_label(0.0199, DELTA) is Decision.KILL
    assert truth_label(-0.1, DELTA) is Decision.KILL


def test_acceptable_set_widens_at_boundary():
    # An instance whose CI endpoint lands near delta admits neighbouring labels.
    res, acc = _decide(tau=0.05, n=N_UNDERPOWERED, seed=4, boundary_tol=1.0)
    # With a huge tolerance every endpoint is "near" delta -> all three allowed.
    assert {Decision.SHIP, Decision.ITERATE, Decision.KILL} <= acc
