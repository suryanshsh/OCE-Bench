"""The ``Trap`` protocol — a common shape for every trap (Increment 6).

Each trap corrupts a generator so that a *lazy* analysis reaches the wrong
decision while a *correct* analysis does not. Peeking (Increment 4) and the
guardrail (Increment 5) predate this protocol; the SRM, underpowering, and
mix-shift traps implement it directly, and the shared certification/measurement
machinery below works for any conforming trap.

A trap only has to say, for a seed, what the two agents decide and whether the
seed is a genuine instance of the trap (:meth:`Trap.evaluate_seed`). The generic
:func:`certify_trap` then gates it on the *shared scorer* (oracle -> 1, adversary
-> 0), and :func:`measure_trap` tallies how systematically the trap discriminates
across seeds. Ground truth is read inside the trap from its generator; this is
authoring/verification code, never exposed to an agent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from oce_bench.decision import Decision
from oce_bench.scoring import score


@dataclass(frozen=True)
class TrapEvaluation:
    """One seed's outcome under a trap: what each agent decides, and validity."""

    acceptable: frozenset[Decision]  # the grader's set (from the correct oracle)
    oracle_decision: Decision  # the correct, trap-aware decision
    adversary_decision: Decision  # the lazy decision that falls for the trap
    is_trap_instance: bool  # a genuine instance of this trap (truth-checked)
    detail: dict = field(default_factory=dict)  # trap-specific diagnostics


@dataclass(frozen=True)
class TrapCertification:
    """A certified trap instance: oracle passes (1), adversary fails (0)."""

    trap: str
    seed: int
    acceptable: frozenset[Decision]
    oracle_decision: Decision
    adversary_decision: Decision
    detail: dict = field(default_factory=dict)


@runtime_checkable
class Trap(Protocol):
    """A corruption plus its two agents. Implement ``name`` and ``evaluate_seed``."""

    name: str

    def evaluate_seed(self, seed: int) -> TrapEvaluation: ...


def certify_trap(trap: Trap, seed: int) -> TrapCertification | None:
    """Certify one seed for ``trap``, or return ``None``.

    An instance certifies only if it is a genuine trap instance, the oracle
    decision is acceptable, the adversary decision is not, and this holds on the
    shared 0/1 scorer (oracle -> 1, adversary -> 0) — not merely on the policy.
    """
    ev = trap.evaluate_seed(seed)
    if not ev.is_trap_instance:
        return None
    if ev.oracle_decision not in ev.acceptable:
        return None
    if ev.adversary_decision in ev.acceptable:
        return None
    acceptable = set(ev.acceptable)
    if score({"decision": ev.oracle_decision.value}, acceptable) != 1:
        return None
    if score({"decision": ev.adversary_decision.value}, acceptable) != 0:
        return None
    return TrapCertification(
        trap=trap.name,
        seed=seed,
        acceptable=ev.acceptable,
        oracle_decision=ev.oracle_decision,
        adversary_decision=ev.adversary_decision,
        detail=ev.detail,
    )


def find_trap_seed(
    trap: Trap, max_seeds: int = 5000, start: int = 0
) -> TrapCertification | None:
    """Rejection-sample seeds until one certifies for ``trap``."""
    for seed in range(start, start + max_seeds):
        cert = certify_trap(trap, seed)
        if cert is not None:
            return cert
    return None


@dataclass(frozen=True)
class TrapReport:
    """Discrimination statistics for a trap over a batch of seeds."""

    trap: str
    n_seeds: int
    adversary_wrong: int  # adversary decision not in the acceptable set
    oracle_correct: int  # oracle decision in the acceptable set
    realized: int  # genuine instance where oracle is right and adversary wrong

    @property
    def adversary_wrong_rate(self) -> float:
        return self.adversary_wrong / self.n_seeds

    @property
    def oracle_correct_rate(self) -> float:
        return self.oracle_correct / self.n_seeds

    @property
    def realization_rate(self) -> float:
        return self.realized / self.n_seeds


def measure_trap(trap: Trap, n_seeds: int = 2000, start: int = 0) -> TrapReport:
    """Tally how sharply ``trap`` discriminates the two agents across seeds."""
    adversary_wrong = oracle_correct = realized = 0
    for seed in range(start, start + n_seeds):
        ev = trap.evaluate_seed(seed)
        aw = ev.adversary_decision not in ev.acceptable
        oc = ev.oracle_decision in ev.acceptable
        if aw:
            adversary_wrong += 1
        if oc:
            oracle_correct += 1
        if aw and oc and ev.is_trap_instance:
            realized += 1
    return TrapReport(
        trap=trap.name,
        n_seeds=n_seeds,
        adversary_wrong=adversary_wrong,
        oracle_correct=oracle_correct,
        realized=realized,
    )
