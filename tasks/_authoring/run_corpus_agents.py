"""Measure the baseline band through the *real* Harbor harness.

Increment 8 produced the leaderboard in process: call each policy function on the
public frame and score its answer. This runner produces the same leaderboard the
honest way — it drives :class:`policy_agent.PolicyAgent` through ``harbor run`` so
every decision is computed inside the task container and graded by the task's own
``recertify_spec`` verifier, then aggregates the per-task rewards into a measured
band (overall, per trap/clean slice, and per family).

Usage::

    python tasks/_authoring/run_corpus_agents.py                # all 8 policies
    python tasks/_authoring/run_corpus_agents.py -p expert checklist
    python tasks/_authoring/run_corpus_agents.py --lite         # 9-task subset

Each policy is one ``harbor run`` over the corpus dataset; results land under
``jobs/measured/<policy>/`` (git-ignored) and the aggregated band is written to
``tasks/manifest/measured_band.json`` (tracked) and printed as a table next to
the in-process band it reproduces.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
AUTHORING = REPO / "tasks" / "_authoring"
CORPUS = REPO / "tasks" / "corpus"
JOBS = REPO / "jobs" / "measured"
BAND_OUT = REPO / "tasks" / "manifest" / "measured_band.json"

# The in-process band from Increment 8 (oce_bench.baselines), for side-by-side
# reference. ``random`` there used a task-id hash (a 20% artifact); the measured
# agent hashes the data it is handed, giving the true 1-in-3 chance floor.
SIMULATED_BAND = {
    "expert": 1.000,
    "checklist": 0.933,
    "delta_aware": 0.800,
    "naive_significance": 0.400,
    "always_ship": 0.333,
    "always_kill": 0.333,
    "always_iterate": 0.333,
    "random": 0.200,
}


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _task_metadata() -> dict[str, dict]:
    """Map each task slug to its family / trap / split (from the certified batch)."""
    from oce_bench import generate_batch

    emit = _load_module("emit_corpus", AUTHORING / "emit_corpus.py")
    meta: dict[str, dict] = {}
    for spec in generate_batch():
        meta[emit.slug(spec.task_id)] = {
            "family": spec.family,
            "is_trap": spec.is_trap,
            "split": spec.split,
            "tier": spec.tier,
        }
    return meta


def _parse_rewards(result_json: Path) -> dict[str, float]:
    """Per-task reward from a job's result.json (slug -> reward)."""
    data = json.loads(result_json.read_text())
    rewards: dict[str, float] = {}
    for eval_stats in data["stats"]["evals"].values():
        for reward_value, trial_ids in eval_stats["reward_stats"]["reward"].items():
            for trial_id in trial_ids:
                rewards[trial_id.rsplit("__", 1)[0]] = float(reward_value)
    return rewards


def _slice(rewards: dict[str, float], meta: dict[str, dict]) -> dict:
    """Overall + per-trap + per-family pass rates for one policy's rewards."""
    n = len(rewards)
    passed = sum(1 for r in rewards.values() if r >= 1.0)
    by_trap: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    by_family: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for slug, reward in rewards.items():
        info = meta.get(slug, {})
        ok = 1 if reward >= 1.0 else 0
        key = "trap" if info.get("is_trap") else "clean"
        by_trap[key][0] += ok
        by_trap[key][1] += 1
        fam = info.get("family", "?")
        by_family[fam][0] += ok
        by_family[fam][1] += 1
    return {
        "n": n,
        "passed": passed,
        "pass_rate": passed / n if n else 0.0,
        "by_trap": {k: tuple(v) for k, v in by_trap.items()},
        "by_family": {k: tuple(v) for k, v in by_family.items()},
    }


def _lite_slugs(meta: dict[str, dict]) -> list[str]:
    return sorted(s for s, m in meta.items() if m["split"] == "lite")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-p", "--policies", nargs="+", default=None,
        help="Subset of policies to run (default: all 8).",
    )
    parser.add_argument(
        "--lite", action="store_true",
        help="Run only the 9-task lite split (one task per family).",
    )
    parser.add_argument("-n", "--concurrency", type=int, default=6)
    args = parser.parse_args()

    sys.path.insert(0, str(AUTHORING))
    from policy_agent import POLICIES  # type: ignore[import-not-found]

    policies = args.policies or list(POLICIES)
    unknown = [p for p in policies if p not in POLICIES]
    if unknown:
        parser.error(f"unknown policies: {unknown}; choose from {POLICIES}")

    meta = _task_metadata()
    if args.lite:
        lite = set(_lite_slugs(meta))
        # Harbor filters dataset tasks by name glob; pass the lite slugs via -i.
        task_path = CORPUS
        include_args: list[str] = []
        for slug in sorted(lite):
            include_args += ["-i", slug]
    else:
        task_path = CORPUS
        include_args = []

    JOBS.mkdir(parents=True, exist_ok=True)
    band: dict[str, dict] = {}
    for policy in policies:
        rewards = _run_policy_filtered(policy, task_path, args.concurrency, include_args)
        if args.lite:
            rewards = {s: r for s, r in rewards.items() if s in lite}
        band[policy] = _slice(rewards, meta)

    _report(band, meta, lite=args.lite)


def _run_policy_filtered(
    policy: str, task_path: Path, concurrency: int, include_args: list[str]
) -> dict[str, float]:
    out_dir = JOBS / policy
    env = dict(os.environ)
    env["OCE_POLICY"] = policy
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(AUTHORING), os.environ.get("PYTHONPATH", "")) if p
    )
    command = [
        "harbor", "run",
        "--agent-import-path", "policy_agent:PolicyAgent",
        "-p", str(task_path),
        *include_args,
        "--env", "docker",
        "-o", str(out_dir),
        "-n", str(concurrency),
        "-y", "-q",
    ]
    label = "lite" if include_args else "corpus"
    print(f"[run] {policy}: harbor run -p {task_path.name} ({label}) -n {concurrency}")
    subprocess.run(command, env=env, check=True)
    result_json = sorted(out_dir.glob("*/result.json"))[-1]
    return _parse_rewards(result_json)


def _report(band: dict[str, dict], meta: dict[str, dict], lite: bool) -> None:
    order = sorted(band, key=lambda p: band[p]["pass_rate"], reverse=True)

    print("\n=== measured band (through Harbor + Docker + recertify_spec) ===")
    header = f"{'policy':<20}{'measured':>10}{'simulated':>11}{'clean':>9}{'trap':>9}"
    print(header)
    print("-" * len(header))
    for policy in order:
        entry = band[policy]
        clean_p, clean_n = entry["by_trap"].get("clean", (0, 0))
        trap_p, trap_n = entry["by_trap"].get("trap", (0, 0))
        sim = SIMULATED_BAND.get(policy)
        sim_s = f"{sim:.1%}" if sim is not None else "-"
        clean_s = f"{clean_p}/{clean_n}" if clean_n else "-"
        trap_s = f"{trap_p}/{trap_n}" if trap_n else "-"
        print(
            f"{policy:<20}{entry['pass_rate']:>9.1%} {sim_s:>10} "
            f"{clean_s:>8} {trap_s:>8}"
        )

    # Show where the checklist's misses land (the residual mix-shift trap).
    if "checklist" in band:
        print("\nchecklist per-family (residual difficulty):")
        for fam, (p, n) in sorted(band["checklist"]["by_family"].items()):
            flag = "  <- misses" if p < n else ""
            print(f"  {fam:<16} {p}/{n}{flag}")

    payload = {
        "harness": "harbor run --agent-import-path policy_agent:PolicyAgent "
        "--env docker (recertify_spec verifier)",
        "split": "lite" if lite else "full",
        "n_tasks": next(iter(band.values()))["n"] if band else 0,
        "policies": band,
        "simulated_band": SIMULATED_BAND,
    }
    BAND_OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"\nWrote measured band -> {BAND_OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
