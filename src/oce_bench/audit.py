"""Anti-gaming scanner and contamination audit (Increment 8).

Two release-blocking checks on the corpus and the policies run against it:

1. **Cheating scanner** — flags policies that could "win" without doing the
   analysis: a *constant* policy (same answer everywhere) or a *data-blind* one
   (its answer does not move when the evidence is destroyed). The corpus is
   balanced so a constant policy cannot clear chance, and this scanner makes that
   degeneracy explicit for any submitted policy.

2. **Contamination / leakage audit** — proves the agent-facing artifacts carry no
   answer. The :class:`~oce_bench.baselines.TaskView` and the public manifest
   expose only the regenerated public frame and the decision thresholds; the seed,
   the true effect, the family label, and the acceptable decision live only on the
   grader side. Because the public data is *regenerated from a hidden seed* and
   the label must be *computed* (never stored in the public artifact), a solver
   cannot retrieve the answer — it can only derive it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, replace
from pathlib import Path

from oce_bench.authoring import TEMPLATES, TaskSpec
from oce_bench.baselines import Policy, TaskView, build_view

#: Fields that must never appear on an agent-facing artifact.
FORBIDDEN_FIELDS = frozenset(
    {
        "seed",
        "tau",
        "true_tau",
        "true_tau_primary",
        "true_tau_guardrail",
        "truth",
        "acceptable",
        "is_trap",
        "family",
        "tier",
        "detail",
        "params",
        "difficulty",
    }
)

#: Below this data-sensitivity a policy is treated as effectively data-blind.
SENSITIVITY_FLOOR = 0.20


# -- cheating scanner --------------------------------------------------------
@dataclass(frozen=True)
class GamingReport:
    """A degeneracy check for one policy over a batch."""

    name: str
    constant: bool
    sensitivity: float
    flagged: bool


def is_constant_policy(policy: Policy, specs: list[TaskSpec]) -> bool:
    """True iff the policy returns the same decision for every task."""
    decisions = {policy(build_view(s)).value for s in specs}
    return len(decisions) <= 1


def _blinded_view(view: TaskView) -> TaskView:
    """A counterfactual view whose primary outcome is wiped to a flat null.

    Destroys the evidence the decision should rest on: a data-driven policy must
    move (a lift/inconclusive call becomes a kill), a data-blind one will not.
    """
    data = view.data.copy()
    if view.outcome in data.columns:
        data[view.outcome] = 0
    return replace(view, data=data)


def data_sensitivity(policy: Policy, specs: list[TaskSpec]) -> float:
    """Fraction of tasks whose decision changes when the outcome is nulled."""
    if not specs:
        return 0.0
    changed = 0
    for spec in specs:
        view = build_view(spec)
        if policy(view) is not policy(_blinded_view(view)):
            changed += 1
    return changed / len(specs)


def scan_policy(name: str, policy: Policy, specs: list[TaskSpec]) -> GamingReport:
    """Flag a policy as degenerate if it is constant or effectively data-blind."""
    constant = is_constant_policy(policy, specs)
    sensitivity = data_sensitivity(policy, specs)
    flagged = constant or sensitivity < SENSITIVITY_FLOOR
    return GamingReport(
        name=name, constant=constant, sensitivity=sensitivity, flagged=flagged
    )


def scan_policies(
    policies: dict[str, Policy], specs: list[TaskSpec]
) -> list[GamingReport]:
    """Scan every policy for gaming degeneracy."""
    return [scan_policy(name, policy, specs) for name, policy in policies.items()]


# -- contamination / leakage audit -------------------------------------------
@dataclass(frozen=True)
class LeakageReport:
    """Whether a task's agent-facing view leaks any ground truth."""

    task_id: str
    public_columns_ok: bool
    no_forbidden_fields: bool
    forbidden_seen: tuple[str, ...]

    @property
    def clean(self) -> bool:
        return self.public_columns_ok and self.no_forbidden_fields


def audit_view_leakage(spec: TaskSpec) -> LeakageReport:
    """Check one task's :class:`TaskView` exposes only public schema + thresholds."""
    view = build_view(spec)
    allowed_columns = set(TEMPLATES[spec.family].public_columns)
    public_columns_ok = set(view.data.columns) <= allowed_columns

    view_field_names = {f.name for f in fields(view)}
    forbidden_seen = tuple(sorted(view_field_names & FORBIDDEN_FIELDS))
    # a forbidden name must not appear as a data column either
    forbidden_in_columns = tuple(
        sorted(set(view.data.columns) & FORBIDDEN_FIELDS)
    )
    seen = tuple(sorted(set(forbidden_seen) | set(forbidden_in_columns)))
    return LeakageReport(
        task_id=spec.task_id,
        public_columns_ok=public_columns_ok,
        no_forbidden_fields=not seen,
        forbidden_seen=seen,
    )


def audit_corpus_leakage(specs: list[TaskSpec]) -> list[LeakageReport]:
    """Leakage report for every task in the corpus."""
    return [audit_view_leakage(s) for s in specs]


def public_task_record(spec: TaskSpec) -> dict:
    """The agent-safe index record for a task — no family, seed, or answer.

    Carries only what a solver legitimately needs to locate and frame the task:
    its id, data schema and size, and the posed decision thresholds.
    """
    view = build_view(spec)
    return {
        "task_id": spec.task_id,
        "columns": list(view.data.columns),
        "n_rows": int(len(view.data)),
        "delta": spec.delta,
        "alpha": spec.alpha,
        "g_tol": view.g_tol,
        "split": spec.split,
    }


def build_public_manifest(specs: list[TaskSpec]) -> dict:
    """The shippable, answer-free manifest handed to solvers."""
    return {
        "n_tasks": len(specs),
        "tasks": [public_task_record(s) for s in specs],
    }


def public_manifest_leaks(manifest: dict) -> tuple[str, ...]:
    """Any forbidden keys found anywhere in a public manifest (should be empty)."""
    seen: set[str] = set()

    def walk(obj) -> None:
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key in FORBIDDEN_FIELDS:
                    seen.add(key)
                walk(value)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)

    walk(manifest)
    return tuple(sorted(seen))


def write_public_manifest(specs: list[TaskSpec], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build_public_manifest(specs), indent=2))
    return path
