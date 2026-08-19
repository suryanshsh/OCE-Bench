"""Harbor verifier for the temporal peeking OCE-Bench decision task.

Regenerates the authoritative 14-day trajectory from the HIDDEN seed (so a
tampered ``/app/experiment.csv`` cannot change the answer), computes the correct
*horizon* decision with the ``oce_bench`` policy on the full record, and scores
the agent's ``/app/decision.json`` with the shared two-gate ``score`` function.

The correct decision is the single pre-specified analysis at the end of the
experiment. An agent that instead stops at the most favorable interim day (the
peeking trap) submits ``ship`` and scores 0. Writes the 0/1 reward to
``/logs/verifier/reward.txt``.
"""

from __future__ import annotations

import json
from pathlib import Path

from oce_bench import TrajectoryDGP, correct_decision, diff_in_means, score

GROUND_TRUTH = Path("/tests/ground_truth.json")
SUBMISSION = Path("/app/decision.json")
REWARD = Path("/logs/verifier/reward.txt")


def main() -> None:
    gt = json.loads(GROUND_TRUTH.read_text())

    # Authoritative data from the hidden seed — independent of agent-writable /app.
    dgp = TrajectoryDGP(
        p_control=gt["p_control"],
        tau=gt["tau"],
        n_per_day=gt["n_per_day"],
        n_days=gt["n_days"],
    )
    # The correct analysis is a single test on the full horizon (all days).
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
