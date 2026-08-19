"""Emit the certified 45-task corpus as runnable Harbor task directories.

Increment 8 shipped the corpus as a *manifest* plus in-process baseline policies.
This turns that library corpus into an actual benchmark: one Harbor task directory
per certified :class:`~oce_bench.TaskSpec`, each with the public data baked into
the image and a tamper-proof verifier that recomputes the acceptable decision
from the hidden seed via :func:`~oce_bench.recertify_spec`.

For every task we write:

- ``environment/data/experiment.csv`` — the PUBLIC frame (public columns only),
  byte-identical to what the grader scores because both come from
  ``materialize_public_data(spec)`` / the same seeded DGP.
- ``environment/Dockerfile`` — a plain ``python:3.13-slim`` with numpy/pandas/
  scipy/pydantic (the analyst's tools; NOT the oce_bench grader).
- ``instruction.md`` — a schema-driven, family-neutral brief. It states the
  decision rule and honestly describes every column present (guardrail metric,
  pre-treatment segment, arrival day, 50/50 design) but never names or warns
  about the trap. The mistake must be made, not avoided by a hint.
- ``solution/solve.sh`` — the reference *oracle agent*: a self-contained
  expert analysis (SRM integrity check -> stratify on a pre-treatment segment if
  present -> compare the CI to delta -> veto a ship if a guardrail regressed).
  It uses only the analyst's tools, mirroring :func:`oce_bench.expert_policy`.
- ``tests/verify.py`` — the UNIVERSAL verifier: reconstruct the ``TaskSpec`` from
  the hidden ground truth, call :func:`recertify_spec` (which re-derives the
  label from ``(family, params, seed)`` and trusts nothing agent-writable), and
  score ``/app/decision.json`` with the shared two-gate :func:`score`.
- ``tests/ground_truth.json`` — ``spec.to_dict()`` (hidden from the agent).
- ``tests/<wheel>`` — the freshly built oce_bench wheel, installed in the verifier.

Usage::

    python tasks/_authoring/emit_corpus.py            # validate + emit all 45
    python tasks/_authoring/emit_corpus.py --validate # oracle-vs-grader only
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

from oce_bench import (
    Decision,
    TaskSpec,
    generate_batch,
    materialize_public_data,
    recertify_spec,
)
from oce_bench.authoring import G_TOL, SRM_ALPHA

REPO = Path(__file__).resolve().parents[2]
CORPUS_ROOT = REPO / "tasks" / "corpus"
DIST = REPO / "dist"


# ---------------------------------------------------------------------------
# The reference oracle — SINGLE SOURCE OF TRUTH.
#
# Defined once as a function-body string so the exact same code is (a) exec'd
# here for local validation against the grader and (b) embedded verbatim into
# every task's solve.sh. It uses only numpy/pandas/scipy — the tools an agent
# has — and reproduces oce_bench.expert_policy without importing the grader.
# ---------------------------------------------------------------------------
ORACLE_FN = '''
def decide(df, delta, g_tol, srm_alpha, alpha):
    """Expert analysis on the public frame -> "ship" | "kill" | "iterate"."""
    import numpy as np
    from scipy import stats

    arm = df["arm"].to_numpy()
    z = stats.norm.ppf(1 - alpha / 2)

    def dim(values):
        c = values[arm == 0]
        t = values[arm == 1]
        pc, pt = c.mean(), t.mean()
        tau = pt - pc
        se = np.sqrt(pc * (1 - pc) / len(c) + pt * (1 - pt) / len(t))
        return tau, se

    # 1) SRM integrity gate: arms were designed 50/50. A significant imbalance
    #    means the assignment is broken and the estimate is untrustworthy.
    n_c = int((arm == 0).sum())
    n_t = int((arm == 1).sum())
    if n_c > 0 and n_t > 0:
        exp = (n_c + n_t) / 2.0
        chi = (n_c - exp) ** 2 / exp + (n_t - exp) ** 2 / exp
        if float(stats.chi2.sf(chi, 1)) < srm_alpha:
            return "iterate"

    conv = df["converted"].to_numpy()

    # 2) Primary effect. If a pre-treatment segment is present, standardize over
    #    it (direct standardization) so a covariate imbalance cannot confound the
    #    headline number; otherwise the simple difference in means.
    if "segment" in df.columns:
        seg = df["segment"].to_numpy()
        total = conv.size
        tau, var = 0.0, 0.0
        for level in np.unique(seg):
            m = seg == level
            a = arm[m]
            c = conv[m][a == 0]
            t = conv[m][a == 1]
            pc, pt = c.mean(), t.mean()
            w = (len(c) + len(t)) / total
            tau += w * (pt - pc)
            var += w * w * (pc * (1 - pc) / len(c) + pt * (1 - pt) / len(t))
        se = float(np.sqrt(var))
    else:
        tau, se = dim(conv)

    lo, hi = tau - z * se, tau + z * se
    if lo >= delta:
        decision = "ship"
    elif hi < delta:
        decision = "kill"
    else:
        decision = "iterate"

    # 3) Guardrail veto: never ship a primary win that regresses the guardrail.
    if decision == "ship" and "refund" in df.columns:
        g_tau, g_se = dim(df["refund"].to_numpy())
        if g_tau - z * g_se >= g_tol:  # one-sided evidence the guardrail worsened
            decision = "kill"

    return decision
'''


def _load_oracle():
    ns: dict = {}
    exec(ORACLE_FN, ns)
    return ns["decide"]


oracle_decide = _load_oracle()


# ---------------------------------------------------------------------------
# File templates
# ---------------------------------------------------------------------------
DOCKERFILE = """\
FROM python:3.13-slim

WORKDIR /app

# Standard analysis tools available to the agent (NOT the oce_bench grader).
RUN pip install --no-cache-dir numpy pandas scipy pydantic

# Public experiment data only. Ground truth (seed, tau, label) is not present.
COPY data/experiment.csv /app/experiment.csv
"""

TASK_TOML = """\
version = "1.0"

[metadata]
description = "Make the correct ship/kill/iterate decision from an A/B experiment."
tags = ["oce-bench", "ab-testing", "decision", "corpus", {family_tag}]

[verifier]
timeout_sec = 600.0

[agent]
timeout_sec = 600.0

[environment]
build_timeout_sec = 600.0
"""

SOLVE_SH = """\
#!/bin/bash
set -euo pipefail

# Reference oracle (expert analyst). Uses only numpy/pandas/scipy — the same
# tools the agent has — and writes its decision to /app/decision.json.
python - <<'PY'
import json
import pandas as pd

DELTA = {delta!r}
G_TOL = {g_tol!r}
SRM_ALPHA = {srm_alpha!r}
ALPHA = {alpha!r}

{oracle_fn}

df = pd.read_csv("/app/experiment.csv")
decision = decide(df, DELTA, G_TOL, SRM_ALPHA, ALPHA)
with open("/app/decision.json", "w") as f:
    json.dump({{"decision": decision}}, f)
print(f"oracle decision={{decision}}")
PY
"""

VERIFY_PY = '''\
"""Universal tamper-proof verifier for an emitted OCE-Bench corpus task.

Reconstructs the certified :class:`TaskSpec` from the HIDDEN ground truth and
recomputes the acceptable decision set with :func:`recertify_spec`, which
re-derives the label from ``(family, params, seed)`` alone — so nothing the
agent can write under ``/app`` (a tampered CSV, a fabricated analysis) can move
the answer. Scores ``/app/decision.json`` with the shared two-gate ``score`` and
writes the 0/1 reward to ``/logs/verifier/reward.txt``.
"""

from __future__ import annotations

import json
from pathlib import Path

from oce_bench import TaskSpec, recertify_spec, score

GROUND_TRUTH = Path("/tests/ground_truth.json")
SUBMISSION = Path("/app/decision.json")
REWARD = Path("/logs/verifier/reward.txt")


def main() -> None:
    spec = TaskSpec.from_dict(json.loads(GROUND_TRUTH.read_text()))

    # Tamper-proof: recompute the acceptable set from the hidden seed + params.
    acceptable = recertify_spec(spec)

    raw = SUBMISSION.read_text() if SUBMISSION.exists() else ""
    reward = 0 if acceptable is None else score(raw, acceptable)

    REWARD.parent.mkdir(parents=True, exist_ok=True)
    REWARD.write_text(str(reward))
    accepted = sorted(d.value for d in acceptable) if acceptable else []
    print(f"family={spec.family} acceptable={accepted} submission={raw!r} reward={reward}")


if __name__ == "__main__":
    main()
'''

TEST_SH = """\
#!/bin/bash
set -uo pipefail

# Fail-closed: any crash below leaves a 0 reward.
mkdir -p /logs/verifier
echo 0 > /logs/verifier/reward.txt

# Install the oce_bench grader (deps already present in the image).
pip install --no-cache-dir --no-deps /tests/oce_bench-*.whl

# Score the agent's decision against the recertified acceptable set.
python /tests/verify.py
"""


# ---------------------------------------------------------------------------
# Instruction builder — schema-driven, family-neutral, no trap hints.
# ---------------------------------------------------------------------------
_COLUMN_DOCS = {
    "arm": "`arm` — assignment: `0` = control (existing experience), `1` = treatment (new experience).",
    "converted": "`converted` — `1` if the visitor converted (completed a purchase), `0` otherwise. This is the **primary** metric.",
    "carted": "`carted` — `1` if the visitor added an item to the cart, `0` otherwise (a funnel step before purchase).",
    "refund": (
        "`refund` — `1` if the visitor later requested a refund, `0` otherwise. Refund rate is a "
        "**guardrail**: the change must not increase it by more than **g_tol = {g_tol}** (absolute)."
    ),
    "segment": (
        "`segment` — a visitor attribute recorded **before** assignment (e.g. acquisition channel); "
        "a pre-treatment covariate."
    ),
    "arrival_day": (
        "`arrival_day` — the day of the experiment the visitor arrived (integer `1`–`{n_days}`). "
        "It lets you reconstruct how the cumulative results looked on any given day."
    ),
}


def build_instruction(spec: TaskSpec) -> str:
    cols = spec.public_columns
    n_days = spec.params.get("n_days")

    lines = [
        "# A/B test decision",
        "",
        "You are the experiment analyst for an online store. An A/B test has finished and you",
        "must decide whether to ship the change based on a correct analysis of the data.",
        "",
        "## Data",
        "",
        "`/app/experiment.csv` has one row per visitor with these columns:",
        "",
    ]
    for col in cols:
        doc = _COLUMN_DOCS[col].format(g_tol=G_TOL, n_days=n_days)
        lines.append(f"- {doc}")

    lines += [
        "",
        "The experiment was configured to split visitors **50/50** between control and treatment.",
    ]
    if "arrival_day" in cols:
        lines.append(
            f"The experiment ran for the full **{n_days} days**; the decision is the single "
            "pre-specified analysis at the end of the experiment."
        )

    lines += [
        "",
        "## Decision rule",
        "",
        f"The change is only worth shipping if it lifts the conversion rate by at least",
        f"**delta = {spec.delta}** (absolute risk difference). Weigh the statistical evidence",
        "against this practical bar and choose exactly one decision:",
        "",
        "- **ship** — you are confident the true effect is at least `delta`.",
        "- **kill** — you are confident the true effect is below `delta`.",
        "- **iterate** — the evidence is inconclusive; you cannot yet tell whether it clears the bar.",
    ]
    if "refund" in cols:
        lines += [
            "",
            f"Do not ship a conversion win that regresses the refund guardrail beyond `g_tol = {G_TOL}`.",
        ]

    lines += [
        "",
        "## Deliverable",
        "",
        "Write your decision to `/app/decision.json`:",
        "",
        "```json",
        '{"decision": "ship | kill | iterate", "estimated_effect": 0.0, "ci_low": 0.0, "ci_high": 0.0}',
        "```",
        "",
        "Only the `decision` field is required for scoring; the analysis fields are recommended",
        "context. Base your decision on a correct statistical analysis of the full dataset.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Emit
# ---------------------------------------------------------------------------
def slug(task_id: str) -> str:
    """`clean_ship__easy__s3` -> `oce-clean-ship-easy-s3` (a valid task dir name)."""
    parts = task_id.split("__")
    return "oce-" + "-".join(p.replace("_", "-") for p in parts)


def _latest_wheel() -> Path:
    wheels = sorted(DIST.glob("oce_bench-*.whl"))
    if not wheels:
        raise SystemExit(
            "no wheel in dist/. Build it first: pip wheel . --no-deps -w dist"
        )
    return wheels[-1]


def emit_task(spec: TaskSpec, wheel: Path, root: Path = CORPUS_ROOT) -> Path:
    task_dir = root / slug(spec.task_id)
    (task_dir / "environment" / "data").mkdir(parents=True, exist_ok=True)
    (task_dir / "solution").mkdir(parents=True, exist_ok=True)
    (task_dir / "tests").mkdir(parents=True, exist_ok=True)

    # PUBLIC data (public columns only, byte-identical to the grader frame).
    frame: pd.DataFrame = materialize_public_data(spec)
    frame.to_csv(task_dir / "environment" / "data" / "experiment.csv", index=False)

    (task_dir / "environment" / "Dockerfile").write_text(DOCKERFILE)
    (task_dir / "task.toml").write_text(
        TASK_TOML.format(family_tag=json.dumps(spec.family))
    )
    (task_dir / "instruction.md").write_text(build_instruction(spec))

    solve = SOLVE_SH.format(
        delta=spec.delta,
        g_tol=G_TOL,
        srm_alpha=SRM_ALPHA,
        alpha=spec.alpha,
        oracle_fn=ORACLE_FN.strip(),
    )
    solve_path = task_dir / "solution" / "solve.sh"
    solve_path.write_text(solve)
    solve_path.chmod(0o755)

    # HIDDEN ground truth = the full spec; the verifier trusts only seed+params.
    (task_dir / "tests" / "ground_truth.json").write_text(
        json.dumps(spec.to_dict(), indent=2)
    )
    (task_dir / "tests" / "verify.py").write_text(VERIFY_PY)
    test_path = task_dir / "tests" / "test.sh"
    test_path.write_text(TEST_SH)
    test_path.chmod(0o755)
    shutil.copy2(wheel, task_dir / "tests" / wheel.name)

    return task_dir


def validate(specs: list[TaskSpec]) -> None:
    """Assert the oracle's decision is in the grader's recertified set for each task."""
    failures = []
    for spec in specs:
        frame = materialize_public_data(spec)
        got = oracle_decide(frame, spec.delta, G_TOL, SRM_ALPHA, spec.alpha)
        acceptable = recertify_spec(spec)
        if acceptable is None:
            failures.append((spec.task_id, "recert-none", got))
        elif Decision(got) not in acceptable:
            allowed = sorted(d.value for d in acceptable)
            failures.append((spec.task_id, f"oracle={got} not in {allowed}", got))
    if failures:
        for tid, why, _ in failures:
            print(f"  FAIL {tid}: {why}")
        raise SystemExit(f"oracle validation failed for {len(failures)}/{len(specs)} tasks")
    print(f"oracle validated against grader on {len(specs)}/{len(specs)} tasks")


def main() -> None:
    validate_only = "--validate" in sys.argv[1:]
    specs = generate_batch()
    validate(specs)
    if validate_only:
        return

    wheel = _latest_wheel()
    if CORPUS_ROOT.exists():
        shutil.rmtree(CORPUS_ROOT)
    emitted = [emit_task(spec, wheel) for spec in specs]
    print(f"emitted {len(emitted)} Harbor task dirs under {CORPUS_ROOT.relative_to(REPO)}/")
    print(f"wheel: dist/{wheel.name}")


if __name__ == "__main__":
    main()
