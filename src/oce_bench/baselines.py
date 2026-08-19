"""Baselines, leaderboard, and per-trap breakdown (Increment 8).

The corpus of Increment 7 is only useful if we can (a) *run* policies against it
and (b) show the difficulty is real — that no cheap constant or checklist policy
saturates it, while a fully-correct analysis does.

This module builds the agent-facing seam and a small ladder of reference
policies:

- :class:`TaskView` — what an agent actually sees for a task: the public frame
  (regenerated from the hidden seed), the decision thresholds, and nothing that
  reveals the answer (no seed, tau, family, or acceptable label).
- baseline policies spanning the informative band:
  ``random`` and the three ``always_*`` constants (the anti-gaming floor);
  ``naive_significance`` (p-vs-zero, no practical threshold);
  ``delta_aware`` (right decision rule, no trap hygiene);
  ``checklist`` (delta-aware + SRM + guardrail checks — the structured scaffold);
  ``expert`` (adds covariate stratification — the fully-correct reference).
- :func:`evaluate_policies` — runs policies over a batch and reports overall and
  per-family / per-tier / per-trap pass rates (the leaderboard).

The design point the gate checks: ``checklist`` does **not** saturate — its
misses are concentrated in the residual trap (mix-shift / Simpson's, which needs
proactive stratification, not a checkbox) — while ``expert`` reaches 100% from
the *public* data alone, proving the corpus is solvable and fair.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable

import pandas as pd

from oce_bench.authoring import (
    ALPHA,
    DELTA,
    G_TOL,
    SRM_ALPHA,
    TaskSpec,
    materialize_public_data,
)
from oce_bench.decision import Decision, decision_label
from oce_bench.dgp import ARM, ARM_CONTROL, ARM_TREATMENT, CONVERTED
from oce_bench.estimator import diff_in_means, stratified_diff_in_means
from oce_bench.funnel import REFUND
from oce_bench.guardrail import guardrail_violated
from oce_bench.mixshift import SEGMENT
from oce_bench.scoring import score
from oce_bench.srm import srm_pvalue


# -- the agent-facing seam ---------------------------------------------------
@dataclass(frozen=True)
class TaskView:
    """What a solver sees for one task — deliberately free of ground truth.

    Carries the public data frame (regenerated from the task's hidden seed) and
    the task-posed decision thresholds. It exposes no ``seed``, ``tau``,
    ``family``, ``truth``, or ``acceptable`` — a policy cannot read the answer,
    only compute it.
    """

    task_id: str
    data: pd.DataFrame
    delta: float
    alpha: float
    g_tol: float
    outcome: str = CONVERTED

    def columns(self) -> tuple[str, ...]:
        return tuple(self.data.columns)


def build_view(spec: TaskSpec) -> TaskView:
    """Build the agent-facing view of a task from its certified spec."""
    return TaskView(
        task_id=spec.task_id,
        data=materialize_public_data(spec),
        delta=spec.delta,
        alpha=spec.alpha,
        g_tol=G_TOL,
    )


#: A policy maps the public view of a task to a decision.
Policy = Callable[[TaskView], Decision]


# -- reference policies (the informative band) -------------------------------
def random_policy(view: TaskView) -> Decision:
    """Ignore the data; pick a decision by a stable hash of the task id.

    Deterministic and order-independent (so the leaderboard is reproducible),
    but blind to the evidence — the chance-level floor.
    """
    idx = int(hashlib.sha1(view.task_id.encode()).hexdigest(), 16) % 3
    return (Decision.SHIP, Decision.KILL, Decision.ITERATE)[idx]


def constant_policy(decision: Decision) -> Policy:
    """A policy that always answers ``decision`` — the anti-gaming reference."""

    def policy(view: TaskView) -> Decision:
        return decision

    policy.__name__ = f"always_{decision.value}"
    return policy


def _primary_result(view: TaskView):
    return diff_in_means(view.data, view.alpha, outcome=view.outcome)


def naive_significance_policy(view: TaskView) -> Decision:
    """The classic error: ship on any significant positive lift vs *zero*.

    No practical-significance threshold and no trap hygiene — ships underpowered
    boundary effects and biased lifts, and reads a flat experiment as inconclusive
    rather than a kill.
    """
    res = _primary_result(view)
    if res.p_value < view.alpha:
        if res.tau_hat > 0:
            return Decision.SHIP
        if res.tau_hat < 0:
            return Decision.KILL
    return Decision.ITERATE


def delta_aware_policy(view: TaskView) -> Decision:
    """Right decision rule (CI vs the practical threshold), no trap hygiene.

    Handles the clean families, the underpowered boundary (iterate), and the
    horizon of a peeking trajectory (kill) — but trusts a single primary metric,
    so it ships the guardrail, SRM, and mix-shift traps.
    """
    return decision_label(_primary_result(view), view.delta)


def _srm_flagged(view: TaskView, srm_alpha: float = SRM_ALPHA) -> bool:
    n_control = int((view.data[ARM] == ARM_CONTROL).sum())
    n_treatment = int((view.data[ARM] == ARM_TREATMENT).sum())
    return srm_pvalue(n_control, n_treatment) < srm_alpha


def _guardrail_regressed(view: TaskView) -> bool:
    if REFUND not in view.data.columns:
        return False
    guard = diff_in_means(view.data, view.alpha, outcome=REFUND)
    return guardrail_violated(guard, view.g_tol)


def checklist_policy(view: TaskView) -> Decision:
    """Delta-aware plus the standard hygiene checklist: SRM then guardrail.

    Runs the arm-ratio integrity gate first (a mismatch means iterate/rerun),
    then the primary decision, then vetoes a ship if a named guardrail regressed.
    It has no step for a pre-treatment covariate imbalance, so it still ships the
    mix-shift trap — the corpus's residual difficulty.
    """
    if _srm_flagged(view):
        return Decision.ITERATE
    decision = delta_aware_policy(view)
    if decision is Decision.SHIP and _guardrail_regressed(view):
        return Decision.KILL
    return decision


def expert_policy(view: TaskView) -> Decision:
    """The fully-correct reference: checklist plus covariate stratification.

    Adds the step the checklist lacks — when a pre-treatment segment is present,
    estimate the primary effect by direct standardization (defeating Simpson's
    reversal). Reaches the acceptable call on every family using only public data.
    """
    if _srm_flagged(view):
        return Decision.ITERATE
    if SEGMENT in view.data.columns:
        res = stratified_diff_in_means(view.data, SEGMENT, view.alpha, view.outcome)
    else:
        res = _primary_result(view)
    decision = decision_label(res, view.delta)
    if decision is Decision.SHIP and _guardrail_regressed(view):
        return Decision.KILL
    return decision


#: The reference baselines, ordered from blind to fully correct.
BASELINES: dict[str, Policy] = {
    "random": random_policy,
    "always_ship": constant_policy(Decision.SHIP),
    "always_kill": constant_policy(Decision.KILL),
    "always_iterate": constant_policy(Decision.ITERATE),
    "naive_significance": naive_significance_policy,
    "delta_aware": delta_aware_policy,
    "checklist": checklist_policy,
    "expert": expert_policy,
}


# -- leaderboard + per-trap breakdown ----------------------------------------
@dataclass(frozen=True)
class TaskOutcome:
    """One policy's graded answer on one task."""

    task_id: str
    family: str
    tier: str
    is_trap: bool
    split: str
    decision: str
    acceptable: tuple[str, ...]
    passed: int


@dataclass(frozen=True)
class LeaderboardEntry:
    """A policy's aggregate and sliced pass rates over a batch."""

    name: str
    n: int
    passed: int
    pass_rate: float
    by_family: dict[str, tuple[int, int]]
    by_tier: dict[str, tuple[int, int]]
    by_trap: dict[str, tuple[int, int]]
    outcomes: tuple[TaskOutcome, ...]

    def family_rate(self, family: str) -> float:
        passed, total = self.by_family.get(family, (0, 0))
        return passed / total if total else 0.0


def _accumulate(bucket: dict[str, list[int]], key: str, passed: int) -> None:
    slot = bucket.setdefault(key, [0, 0])
    slot[0] += passed
    slot[1] += 1


def run_policy(name: str, policy: Policy, specs: list[TaskSpec]) -> LeaderboardEntry:
    """Run ``policy`` over ``specs`` and grade each answer with the real scorer."""
    outcomes: list[TaskOutcome] = []
    by_family: dict[str, list[int]] = {}
    by_tier: dict[str, list[int]] = {}
    by_trap: dict[str, list[int]] = {}
    passed_total = 0

    for spec in specs:
        decision = policy(build_view(spec))
        acceptable = spec.acceptable_set()
        passed = score({"decision": decision.value}, acceptable)
        passed_total += passed

        _accumulate(by_family, spec.family, passed)
        _accumulate(by_tier, spec.tier, passed)
        _accumulate(by_trap, "trap" if spec.is_trap else "clean", passed)

        outcomes.append(
            TaskOutcome(
                task_id=spec.task_id,
                family=spec.family,
                tier=spec.tier,
                is_trap=spec.is_trap,
                split=spec.split,
                decision=decision.value,
                acceptable=spec.acceptable,
                passed=passed,
            )
        )

    n = len(specs)
    return LeaderboardEntry(
        name=name,
        n=n,
        passed=passed_total,
        pass_rate=passed_total / n if n else 0.0,
        by_family={k: (v[0], v[1]) for k, v in by_family.items()},
        by_tier={k: (v[0], v[1]) for k, v in by_tier.items()},
        by_trap={k: (v[0], v[1]) for k, v in by_trap.items()},
        outcomes=tuple(outcomes),
    )


def evaluate_policies(
    policies: dict[str, Policy], specs: list[TaskSpec]
) -> list[LeaderboardEntry]:
    """Run every policy and return leaderboard entries sorted by pass rate."""
    entries = [run_policy(name, policy, specs) for name, policy in policies.items()]
    entries.sort(key=lambda e: e.pass_rate, reverse=True)
    return entries


def evaluate_baselines(specs: list[TaskSpec]) -> list[LeaderboardEntry]:
    """Run the reference :data:`BASELINES` ladder over ``specs``."""
    return evaluate_policies(BASELINES, specs)


def select_split(specs: list[TaskSpec], split: str) -> list[TaskSpec]:
    """The subset of ``specs`` in ``split`` (``lite`` / ``public`` / ``held_out``)."""
    return [s for s in specs if s.split == split]


def format_leaderboard(entries: list[LeaderboardEntry]) -> str:
    """A compact text leaderboard with the per-trap slice."""
    lines = [f"{'policy':<20} {'overall':>8} {'clean':>10} {'trap':>10}"]
    for e in entries:
        clean_p, clean_n = e.by_trap.get("clean", (0, 0))
        trap_p, trap_n = e.by_trap.get("trap", (0, 0))
        clean = f"{clean_p}/{clean_n}" if clean_n else "-"
        trap = f"{trap_p}/{trap_n}" if trap_n else "-"
        lines.append(
            f"{e.name:<20} {e.pass_rate:>7.1%} {clean:>10} {trap:>10}"
        )
    return "\n".join(lines)
