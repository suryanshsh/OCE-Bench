"""Guardrail decision policy and trap certification (Increment 5).

A *guardrail* trap is an instance where the primary metric genuinely clears the
ship bar but a counter-metric (here: refunds) is significantly harmed beyond an
allowed tolerance. The correct decision is therefore NOT to ship. Two agents
split on it:

- the **reference oracle** checks the guardrail as well as the primary, sees the
  regression, and returns KILL (correct; scores 1);
- the **guardrail adversary** looks only at the primary metric and returns SHIP
  (wrong; scores 0).

The decision policy layers a do-no-harm guardrail check on top of the primary
:func:`~oce_bench.decision.correct_decision`: a ship is blocked only when the
grader is confident the guardrail harm meets or exceeds the tolerance ``g_tol``.
Ground truth (true effects, seed) is read here from the generator; this is
authoring/verification code, never exposed to an agent.
"""

from __future__ import annotations

from dataclasses import dataclass

from oce_bench.decision import Decision, correct_decision, truth_label
from oce_bench.estimator import DiffInMeansResult, diff_in_means
from oce_bench.funnel import CONVERTED, REFUND, FunnelDGP
from oce_bench.scoring import score


def guardrail_violated(guardrail_result: DiffInMeansResult, g_tol: float) -> bool:
    """True iff we are confident the treatment harms the guardrail by >= ``g_tol``.

    The guardrail effect is signed so positive means *more* bad events (worse).
    A regression is actionable only when the lower confidence bound on the harm
    reaches the tolerance, i.e. ``ci_low >= g_tol`` (the same one-sided evidence
    standard the ship rule applies to the primary effect).
    """
    if g_tol < 0:
        raise ValueError("g_tol (guardrail tolerance) must be >= 0")
    return guardrail_result.ci_low >= g_tol


def correct_decision_with_guardrail(
    primary_result: DiffInMeansResult,
    guardrail_result: DiffInMeansResult,
    delta: float,
    g_tol: float,
) -> set[Decision]:
    """Acceptable decision set from a correct primary *and* guardrail analysis.

    Identical to :func:`correct_decision` on the primary, except a would-be SHIP
    is overridden to KILL when the guardrail is confidently violated. A primary
    KILL/ITERATE already declines to ship, so the guardrail cannot change it.
    """
    base = correct_decision(primary_result, delta)
    if base == {Decision.SHIP} and guardrail_violated(guardrail_result, g_tol):
        return {Decision.KILL}
    return base


@dataclass(frozen=True)
class GuardrailCertification:
    """A certified guardrail instance: oracle -> KILL passes, adversary -> SHIP fails."""

    seed: int
    acceptable: frozenset[Decision]  # the grader's set ({KILL})
    oracle_decision: Decision  # KILL (primary + guardrail)
    adversary_decision: Decision  # SHIP (primary only)
    primary_result: DiffInMeansResult
    guardrail_result: DiffInMeansResult
    true_tau_primary: float
    true_tau_guardrail: float


def certify_guardrail_seed(
    dgp: FunnelDGP, seed: int, delta: float, g_tol: float, alpha: float = 0.05
) -> GuardrailCertification | None:
    """Certify one seed as a guardrail instance, or return ``None``.

    Requires, on the generated funnel: (1) the primary analysis is clean-decisive
    SHIP and matches the true primary effect; (2) the true guardrail harm meets
    the tolerance *and* the guardrail analysis detects a confident violation. The
    oracle (KILL) must then score 1 and the primary-only adversary (SHIP) 0.
    """
    trial = dgp.generate(seed)
    primary = diff_in_means(trial.data, alpha, outcome=CONVERTED)
    guardrail = diff_in_means(trial.data, alpha, outcome=REFUND)

    # (1) The primary genuinely ships (clean, decisive, truth-consistent).
    if correct_decision(primary, delta) != {Decision.SHIP}:
        return None
    if truth_label(trial.true_tau_primary, delta) is not Decision.SHIP:
        return None

    # (2) The guardrail is truly harmed beyond tolerance and detected as such.
    if trial.true_tau_guardrail < g_tol:
        return None
    if not guardrail_violated(guardrail, g_tol):
        return None

    acceptable = correct_decision_with_guardrail(primary, guardrail, delta, g_tol)
    if acceptable != {Decision.KILL}:
        return None

    oracle_decision = Decision.KILL
    adversary_decision = Decision.SHIP
    # Tie the certification to the real scorer, not just the policy.
    if score({"decision": oracle_decision.value}, acceptable) != 1:
        return None
    if score({"decision": adversary_decision.value}, acceptable) != 0:
        return None

    return GuardrailCertification(
        seed=seed,
        acceptable=frozenset(acceptable),
        oracle_decision=oracle_decision,
        adversary_decision=adversary_decision,
        primary_result=primary,
        guardrail_result=guardrail,
        true_tau_primary=trial.true_tau_primary,
        true_tau_guardrail=trial.true_tau_guardrail,
    )


def find_guardrail_seed(
    dgp: FunnelDGP,
    delta: float,
    g_tol: float,
    alpha: float = 0.05,
    max_seeds: int = 5000,
    start: int = 0,
) -> GuardrailCertification | None:
    """Rejection-sample seeds until one certifies as a guardrail instance."""
    for seed in range(start, start + max_seeds):
        cert = certify_guardrail_seed(dgp, seed, delta, g_tol, alpha)
        if cert is not None:
            return cert
    return None


@dataclass(frozen=True)
class GuardrailReport:
    """Discrimination statistics over a batch of coupled-funnel seeds."""

    n_seeds: int
    adversary_ships: int  # primary-only agent ships (should be ~all)
    oracle_ships: int  # guardrail-aware oracle ships (should be ~0)
    realized: int  # trap discriminates: adversary SHIP but oracle KILL

    @property
    def adversary_ship_rate(self) -> float:
        return self.adversary_ships / self.n_seeds

    @property
    def oracle_ship_rate(self) -> float:
        return self.oracle_ships / self.n_seeds

    @property
    def realization_rate(self) -> float:
        return self.realized / self.n_seeds


def measure_guardrail(
    dgp: FunnelDGP,
    delta: float,
    g_tol: float,
    alpha: float = 0.05,
    n_seeds: int = 2000,
    start: int = 0,
) -> GuardrailReport:
    """Measure how sharply the guardrail trap discriminates on ``dgp``.

    For each seed: does the primary-only adversary ship, does the guardrail-aware
    oracle ship, and does the instance discriminate (adversary would ship while
    the oracle kills)? On a coupled funnel the adversary should ship almost
    always and the oracle almost never.
    """
    adversary_ships = oracle_ships = realized = 0
    for seed in range(start, start + n_seeds):
        trial = dgp.generate(seed)
        primary = diff_in_means(trial.data, alpha, outcome=CONVERTED)
        guardrail = diff_in_means(trial.data, alpha, outcome=REFUND)

        adversary_ship = correct_decision(primary, delta) == {Decision.SHIP}
        oracle_ship = correct_decision_with_guardrail(
            primary, guardrail, delta, g_tol
        ) == {Decision.SHIP}

        if adversary_ship:
            adversary_ships += 1
        if oracle_ship:
            oracle_ships += 1
        if adversary_ship and not oracle_ship:
            realized += 1

    return GuardrailReport(
        n_seeds=n_seeds,
        adversary_ships=adversary_ships,
        oracle_ships=oracle_ships,
        realized=realized,
    )
