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
