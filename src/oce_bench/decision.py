"""Decision policy — the moat of Increment 1.

Maps the result of a *correct* analysis to one of three real-world experiment
decisions by comparing the confidence interval for the treatment effect to a
single practical-significance threshold ``delta`` (the minimum effect worth
shipping):

- ``ci_low >= delta``  -> SHIP    (confident the effect clears the bar)
- ``ci_high <  delta``  -> KILL    (confident the effect is below the bar)
- otherwise            -> ITERATE (the interval straddles delta; inconclusive)

This single-threshold rule subsumes statistical significance versus zero: being
confident the effect is at least ``delta > 0`` implies confidence it is
positive. The agent submits a structured :class:`DecisionSubmission`; the grader
computes the acceptable decision set from the data and scores membership.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from oce_bench.estimator import DiffInMeansResult


class Decision(str, Enum):
    """The three mutually exclusive experiment decisions."""

    SHIP = "ship"
    KILL = "kill"
    ITERATE = "iterate"


class DecisionSubmission(BaseModel):
    """The structured deliverable an agent must produce.

    Only ``decision`` is required for scoring (per the decision-label-only
    policy). The analysis fields are reported context and may be omitted.
    """

    decision: Decision
    estimated_effect: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    p_value: float | None = Field(default=None, ge=0.0, le=1.0)
    rationale: str | None = None


def decision_label(result: DiffInMeansResult, delta: float) -> Decision:
    """The single data-driven decision label from a correct analysis.

    ``ci_low >= delta`` -> SHIP; ``ci_high < delta`` -> KILL; otherwise ITERATE.
    This is the naive per-analysis label; :func:`correct_decision` wraps it with
    optional boundary tolerance to form the acceptable set.
    """
    if delta <= 0:
        raise ValueError("delta (practical-significance threshold) must be > 0")
    if result.ci_low >= delta:
        return Decision.SHIP
    if result.ci_high < delta:
        return Decision.KILL
    return Decision.ITERATE


def correct_decision(
    result: DiffInMeansResult, delta: float, boundary_tol: float = 0.0
) -> set[Decision]:
    """Acceptable decision set from a correct analysis.

    ``delta`` is the practical-significance threshold (> 0). ``boundary_tol``
    widens the set to neighbouring labels when an interval endpoint sits within
    ``boundary_tol`` of ``delta`` (genuinely borderline tasks). With the default
    ``boundary_tol=0`` the set is a singleton away from the exact boundary.
    """
    if delta <= 0:
        raise ValueError("delta (practical-significance threshold) must be > 0")

    low, high = result.ci_low, result.ci_high
    primary = decision_label(result, delta)

    acceptable = {primary}
    if abs(low - delta) <= boundary_tol:
        acceptable |= {Decision.SHIP, Decision.ITERATE}
    if abs(high - delta) <= boundary_tol:
        acceptable |= {Decision.KILL, Decision.ITERATE}
    return acceptable


def truth_label(true_tau: float, delta: float) -> Decision:
    """The decisive ground-truth label: SHIP iff the true effect clears delta."""
    if delta <= 0:
        raise ValueError("delta (practical-significance threshold) must be > 0")
    return Decision.SHIP if true_tau >= delta else Decision.KILL


def is_clean_decisive(
    result: DiffInMeansResult, true_tau: float, delta: float
) -> bool:
    """Certify a clean task: the data-based label is decisive and matches truth.

    A clean ship/kill task is valid only if a correct analysis yields a single
    decision (not ITERATE) equal to the ground-truth label. Underpowered or
    near-threshold tasks fail this and are inconclusive by construction.
    """
    acceptable = correct_decision(result, delta)
    return acceptable == {truth_label(true_tau, delta)}
