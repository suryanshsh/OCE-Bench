"""Generate the certified OCE-Bench task corpus and write the manifest.

Increment 7. Rejection-samples a balanced batch of certified decision tasks
across all scenario families and difficulty tiers, assigns lite/public/held-out
splits, and writes a reproducible JSON manifest. The manifest is the corpus
definition: each entry is a ``(family, tier, seed)`` whose acceptable decision
was computed and certified by the grader's own oracle, plus the hidden params a
verifier needs to regenerate and re-score it.

Usage:
    python tasks/_authoring/generate_batch.py [output.json]
"""

from __future__ import annotations

import sys
from pathlib import Path

from oce_bench.authoring import (
    best_constant_policy_rate,
    decision_distribution,
    generate_batch,
    write_manifest,
)

DEFAULT_OUT = Path("tasks/manifest/oce_bench_tasks.json")


def main(out: Path) -> None:
    specs = generate_batch()
    path = write_manifest(specs, out)

    dist = decision_distribution(specs)
    decision, rate = best_constant_policy_rate(specs)
    print(f"wrote {len(specs)} certified tasks -> {path}")
    print(f"decision distribution: {dist}")
    print(f"best constant policy: always-{decision} wins {rate:.1%}")
    splits: dict[str, int] = {}
    for spec in specs:
        splits[spec.split] = splits.get(spec.split, 0) + 1
    print(f"splits: {splits}")


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_OUT
    main(out)
