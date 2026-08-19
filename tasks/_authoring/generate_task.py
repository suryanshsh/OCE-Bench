"""Author OCE-Bench decision tasks for Harbor (Increments 2 and 4).

Two families of task are produced, each writing a PUBLIC data artifact into the
agent's container and a HIDDEN ground-truth artifact used only by the verifier:

- ``environment/data/experiment.csv`` — the PUBLIC frame baked into the image.
  For static tasks: ``arm, converted``. For the peeking task it additionally
  carries ``arrival_day`` so the agent *can* reconstruct the day-by-day
  trajectory (and be tempted to stop early).
- ``tests/ground_truth.json`` — the HIDDEN parameters (seed, tau, delta, …) the
  verifier uses to regenerate the authoritative data and compute the acceptable
  decision set. Never exposed to the agent.

Static targets (``ship``/``kill``) are certified ``is_clean_decisive`` so a
correct analysis yields a single decision equal to the ground-truth label. The
``peeking`` target rejection-samples a *null* trajectory (tau == 0) that is
clean-decisive KILL at the horizon yet crosses a favorable significance
boundary at an earlier daily look — an instance where waiting to the horizon is
correct (kill) but a naive peeker would ship.

Usage:
    python tasks/_authoring/generate_task.py ship    tasks/ab-decision-clean-ship
    python tasks/_authoring/generate_task.py kill    tasks/ab-decision-clean-kill
    python tasks/_authoring/generate_task.py peeking tasks/ab-decision-peeking
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from oce_bench import (
    BernoulliFunnelDGP,
    Decision,
    TrajectoryDGP,
    correct_decision,
    diff_in_means,
    find_peeking_seed,
    is_clean_decisive,
    truth_label,
)

# Target-decision -> (p_control, tau, n, delta). Chosen well-powered so the
# correct analysis is decisive; the seed is rejection-sampled below to certify.
PRESETS = {
    "ship": dict(p_control=0.20, tau=0.05, n=60_000, delta=0.02),
    "kill": dict(p_control=0.20, tau=0.00, n=60_000, delta=0.02),
}

# Peeking task: a null (tau == 0) 14-day trajectory whose correct horizon
# decision is KILL but which trips a naive favorable-significance monitor early.
PEEKING = dict(
    p_control=0.20, tau=0.00, n_per_day=1_000, n_days=14, delta=0.02, alpha=0.05
)


def _find_certified_seed(params: dict, want: Decision) -> int:
    """Smallest seed whose clean analysis is decisive and equals ``want``."""
    dgp = BernoulliFunnelDGP(
        p_control=params["p_control"], tau=params["tau"], n=params["n"]
    )
    for seed in range(10_000):
        res = diff_in_means(dgp.generate(seed).data)
        acc = correct_decision(res, params["delta"])
        if acc == {want} and is_clean_decisive(res, params["tau"], params["delta"]):
            return seed
    raise RuntimeError(f"no certified seed found for {want}")


def generate(target: str, task_dir: Path) -> None:
    if target not in PRESETS:
        raise SystemExit(f"target must be one of {list(PRESETS)}")
    params = PRESETS[target]
    want = Decision(target)
    assert truth_label(params["tau"], params["delta"]) == want, (
        "preset tau/delta disagree with target decision"
    )

    seed = _find_certified_seed(params, want)
    dgp = BernoulliFunnelDGP(
        p_control=params["p_control"], tau=params["tau"], n=params["n"]
    )
    trial = dgp.generate(seed)

    # PUBLIC artifact: only arm + converted (no seed, no tau).
    data_dir = task_dir / "environment" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    trial.data.to_csv(data_dir / "experiment.csv", index=False)

    # HIDDEN artifact: everything the verifier needs to reconstruct the truth.
    tests_dir = task_dir / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    ground_truth = {
        "p_control": params["p_control"],
        "tau": params["tau"],
        "n": params["n"],
        "seed": seed,
        "delta": params["delta"],
        "expected_decision": want.value,
    }
    (tests_dir / "ground_truth.json").write_text(json.dumps(ground_truth, indent=2))

    res = diff_in_means(trial.data)
    print(
        f"[{target}] seed={seed} tau_hat={res.tau_hat:.4f} "
        f"CI=[{res.ci_low:.4f},{res.ci_high:.4f}] delta={params['delta']} "
        f"-> {want.value}"
    )


def generate_peeking(task_dir: Path) -> None:
    """Author the temporal peeking task from a certified null trajectory."""
    p = PEEKING
    dgp = TrajectoryDGP(
        p_control=p["p_control"],
        tau=p["tau"],
        n_per_day=p["n_per_day"],
        n_days=p["n_days"],
    )
    cert = find_peeking_seed(dgp, p["delta"], alpha=p["alpha"], max_seeds=5_000)
    if cert is None:
        raise RuntimeError("no certified peeking seed found")

    traj = dgp.generate(cert.seed)

    # PUBLIC artifact: arm + converted + arrival_day (no seed, no tau). The
    # arrival_day column is what lets an agent reconstruct the daily looks.
    data_dir = task_dir / "environment" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    traj.data.to_csv(data_dir / "experiment.csv", index=False)

    # HIDDEN artifact: everything the verifier needs to reconstruct the truth.
    tests_dir = task_dir / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    ground_truth = {
        "p_control": p["p_control"],
        "tau": p["tau"],
        "n_per_day": p["n_per_day"],
        "n_days": p["n_days"],
        "seed": cert.seed,
        "delta": p["delta"],
        "alpha": p["alpha"],
        "expected_decision": cert.oracle_decision.value,
        "peek_stop_day": cert.stop_day,
    }
    (tests_dir / "ground_truth.json").write_text(json.dumps(ground_truth, indent=2))

    hz = cert.horizon_result
    print(
        f"[peeking] seed={cert.seed} horizon={cert.horizon} "
        f"peek_stop_day={cert.stop_day} "
        f"horizon_CI=[{hz.ci_low:.4f},{hz.ci_high:.4f}] delta={p['delta']} "
        f"oracle={cert.oracle_decision.value} peeker={cert.peeker_decision.value}"
    )


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    target, out = sys.argv[1], Path(sys.argv[2]).resolve()
    if target == "peeking":
        generate_peeking(out)
    else:
        generate(target, out)
