"""Run the reference baselines and the release audits over the corpus.

Increment 8. Regenerates the certified corpus, runs the baseline ladder to
produce the leaderboard and the per-trap breakdown, scans every baseline for
gaming degeneracy, audits the corpus for ground-truth leakage, and writes the
agent-safe public manifest.

Usage:
    python tasks/_authoring/run_baselines.py
"""

from __future__ import annotations

from pathlib import Path

from oce_bench import (
    BASELINES,
    audit_corpus_leakage,
    build_public_manifest,
    evaluate_baselines,
    format_leaderboard,
    generate_batch,
    public_manifest_leaks,
    scan_policies,
    write_public_manifest,
)
from oce_bench.authoring import FAMILIES

PUBLIC_MANIFEST = Path("tasks/manifest/oce_bench_public.json")


def main() -> None:
    specs = generate_batch()
    entries = evaluate_baselines(specs)

    print("== leaderboard ==")
    print(format_leaderboard(entries))

    print("\n== per-family pass rate ==")
    header = "policy".ljust(20) + "".join(f[:8].rjust(9) for f in FAMILIES)
    print(header)
    for entry in entries:
        row = entry.name.ljust(20)
        for family in FAMILIES:
            passed, total = entry.by_family.get(family, (0, 0))
            row += f"{passed}/{total}".rjust(9)
        print(row)

    print("\n== gaming scan (flagged = constant or data-blind) ==")
    for report in scan_policies(BASELINES, specs):
        mark = "FLAGGED" if report.flagged else "ok"
        print(
            f"{report.name:<20} constant={str(report.constant):<5} "
            f"sensitivity={report.sensitivity:.2f}  {mark}"
        )

    print("\n== contamination / leakage audit ==")
    reports = audit_corpus_leakage(specs)
    leaks = [r for r in reports if not r.clean]
    print(f"tasks audited: {len(reports)}; leaky: {len(leaks)}")

    manifest = build_public_manifest(specs)
    forbidden = public_manifest_leaks(manifest)
    path = write_public_manifest(specs, PUBLIC_MANIFEST)
    print(f"public manifest -> {path} (forbidden keys: {forbidden or 'none'})")


if __name__ == "__main__":
    main()
