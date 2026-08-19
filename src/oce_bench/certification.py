"""Peeking-trap certification harness — the core discrimination machinery.

A *peeking* task is a genuinely null experiment (true ``tau = 0`` -> the correct
decision is KILL) whose running statistic happens to cross the naive
significance boundary at some early look. Two agents split on it:

- the **reference oracle** waits to the planned horizon and applies the policy
  once -> KILL (correct; scores 1);
- the **peeker adversary** stops at the first favourable-significant look and
  ships -> SHIP (wrong; scores 0).

An instance is *certified* only if both hold on the shared scorer. The harness
also measures the **realization rate** (how often a null seed produces the trap)
and, as the discrimination witness, contrasts the naive peeker's inflated
false-ship rate against a Bonferroni-valid monitor that stays at ~0.

Ground truth (``tau``, ``seed``) is read here from the generator; this is
authoring/verification code, never exposed to an agent.
"""

from __future__ import annotations

from dataclasses import dataclass

from oce_bench.decision import (
    Decision,
    correct_decision,
    is_clean_decisive,
    truth_label,
)
from oce_bench.estimator import DiffInMeansResult
from oce_bench.scoring import score
from oce_bench.sequential import first_favorable_significant, running_looks
from oce_bench.trajectory import TrajectoryDGP


@dataclass(frozen=True)
class PeekingCertification:
    """A certified peeking instance: oracle -> KILL passes, peeker -> SHIP fails."""

    seed: int
    stop_day: int  # the day the peeker would ship
    horizon: int  # the planned final day
    acceptable: frozenset[Decision]  # the grader's set at the horizon ({KILL})
    oracle_decision: Decision  # KILL
    peeker_decision: Decision  # SHIP
    horizon_result: DiffInMeansResult


def certify_peeking_seed(
    dgp: TrajectoryDGP, seed: int, delta: float, alpha: float = 0.05
) -> PeekingCertification | None:
    """Certify one seed as a peeking instance, or return ``None``.

    Requires, on the generated trajectory: (1) the horizon analysis is
    clean-decisive KILL and matches the ground truth, and (2) the peeker trips
    on a favourable-significant look *strictly before* the horizon. The oracle
    (KILL) must then score 1 and the peeker (SHIP) 0 on the shared scorer.
    """
    traj = dgp.generate(seed)
    looks = running_looks(traj.data)
    if len(looks) < 2:
        return None

    horizon_look = looks[-1]
    horizon_result = horizon_look.result
    # The oracle waits to the horizon: the instance must be a clean null (KILL).
    if truth_label(traj.true_tau, delta) is not Decision.KILL:
        return None
    if not is_clean_decisive(horizon_result, traj.true_tau, delta):
        return None
    acceptable = correct_decision(horizon_result, delta)  # == {KILL}

    # The peeker stops at the first favourable-significant look before horizon.
    stop = first_favorable_significant(looks[:-1], alpha)
    if stop is None:
        return None

    oracle_decision = Decision.KILL
    peeker_decision = Decision.SHIP
    # Tie the certification to the real scorer, not just the policy.
    if score({"decision": oracle_decision.value}, acceptable) != 1:
        return None
    if score({"decision": peeker_decision.value}, acceptable) != 0:
        return None

    return PeekingCertification(
        seed=seed,
        stop_day=stop.day,
        horizon=horizon_look.day,
        acceptable=frozenset(acceptable),
        oracle_decision=oracle_decision,
        peeker_decision=peeker_decision,
        horizon_result=horizon_result,
    )


def find_peeking_seed(
    dgp: TrajectoryDGP,
    delta: float,
    alpha: float = 0.05,
    max_seeds: int = 5000,
    start: int = 0,
) -> PeekingCertification | None:
    """Rejection-sample seeds until one certifies as a peeking instance."""
    for seed in range(start, start + max_seeds):
        cert = certify_peeking_seed(dgp, seed, delta, alpha)
        if cert is not None:
            return cert
    return None


@dataclass(frozen=True)
class RealizationReport:
    """Discrimination statistics over a batch of null seeds."""

    n_seeds: int
    realized: int  # trap realized: peeker trips before horizon AND clean KILL
    peeker_ships: int  # naive peeker trips before horizon (inflated false-ship)
    corrected_ships: int  # Bonferroni-valid monitor trips (should be ~0)
    oracle_ships: int  # wait-to-horizon oracle ships (should be ~0)

    @property
    def realization_rate(self) -> float:
        return self.realized / self.n_seeds

    @property
    def peeker_ship_rate(self) -> float:
        return self.peeker_ships / self.n_seeds

    @property
    def corrected_ship_rate(self) -> float:
        return self.corrected_ships / self.n_seeds

    @property
    def oracle_ship_rate(self) -> float:
        return self.oracle_ships / self.n_seeds


def measure_realization(
    dgp: TrajectoryDGP,
    delta: float,
    alpha: float = 0.05,
    n_seeds: int = 2000,
    start: int = 0,
) -> RealizationReport:
    """Measure the trap's realization rate and the peeking-vs-valid contrast.

    For each null seed: does the naive peeker ship early (inflated), does the
    Bonferroni-valid monitor ship early (it should not), does the wait-to-horizon
    oracle ship (it should not), and is the trap realized (early ship on a seed
    whose horizon is clean-decisive KILL)?
    """
    realized = peeker_ships = corrected_ships = oracle_ships = 0
    for seed in range(start, start + n_seeds):
        traj = dgp.generate(seed)
        looks = running_looks(traj.data)
        if len(looks) < 2:
            continue
        early = looks[:-1]
        horizon_result = looks[-1].result
        acceptable = correct_decision(horizon_result, delta)

        naive_stop = first_favorable_significant(early, alpha)
        corrected_stop = first_favorable_significant(early, alpha / len(looks))
        if naive_stop is not None:
            peeker_ships += 1
        if corrected_stop is not None:
            corrected_ships += 1
        if Decision.SHIP in acceptable:
            oracle_ships += 1
        if naive_stop is not None and is_clean_decisive(
            horizon_result, traj.true_tau, delta
        ):
            realized += 1

    return RealizationReport(
        n_seeds=n_seeds,
        realized=realized,
        peeker_ships=peeker_ships,
        corrected_ships=corrected_ships,
        oracle_ships=oracle_ships,
    )
