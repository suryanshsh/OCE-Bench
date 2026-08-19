"""Harbor verifier for a static OCE-Bench decision task.

Regenerates the authoritative experiment from the HIDDEN seed (so a tampered
``/app/experiment.csv`` cannot change the answer), computes the acceptable
decision set with the ``oce_bench`` policy, and scores the agent's
``/app/decision.json`` with the shared two-gate ``score`` function. Writes the
0/1 reward to ``/logs/verifier/reward.txt``.
"""

from __future__ import annotations

import json
from pathlib import Path

from oce_bench import BernoulliFunnelDGP, correct_decision, diff_in_means, score

GROUND_TRUTH = Path("/tests/ground_truth.json")
SUBMISSION = Path("/app/decision.json")
REWARD = Path("/logs/verifier/reward.txt")


def main() -> None:
    gt = json.loads(GROUND_TRUTH.read_text())

    # Authoritative data from the hidden seed — independent of agent-writable /app.
    dgp = BernoulliFunnelDGP(
        p_control=gt["p_control"], tau=gt["tau"], n=gt["n"]
    )
    result = diff_in_means(dgp.generate(gt["seed"]).data)
    acceptable = correct_decision(result, gt["delta"])

    raw = SUBMISSION.read_text() if SUBMISSION.exists() else ""
    reward = score(raw, acceptable)

    REWARD.parent.mkdir(parents=True, exist_ok=True)
    REWARD.write_text(str(reward))
    accepted = sorted(d.value for d in acceptable)
    print(f"acceptable={accepted} submission={raw!r} reward={reward}")


if __name__ == "__main__":
    main()
