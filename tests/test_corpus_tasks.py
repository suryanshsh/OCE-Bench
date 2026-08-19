"""Wiring guard for the emitted 45-task Harbor corpus (no Docker required).

For every ``tasks/corpus/oce-*`` directory this checks the full grader path the
container verifier will run:

- the directory validates as a Harbor task;
- the hidden ``ground_truth.json`` round-trips to a :class:`TaskSpec` and
  ``recertify_spec`` re-derives an acceptable set from ``(family, params, seed)``
  alone (the tamper-proof hook), matching the stored label;
- the public ``experiment.csv`` is byte-consistent with
  ``materialize_public_data(spec)`` and exposes only the family's public columns
  (no seed/tau/segment-latent leak);
- the reference oracle (imported from the emitter, single source of truth) earns
  reward 1 and a wrong decision earns 0 under the shared scorer;
- the hidden ground truth is not reachable from the agent's ``environment/``.

Together with ``emit_corpus.py --validate`` (oracle vs grader in-memory), this
proves the emitted artifacts are runnable and honestly graded.
"""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
from harbor.models.task.task import Task

from oce_bench import Decision, TaskSpec, materialize_public_data, recertify_spec, score
from oce_bench.authoring import G_TOL, SRM_ALPHA, TEMPLATES

REPO = Path(__file__).resolve().parents[1]
CORPUS_DIR = REPO / "tasks" / "corpus"
TASK_DIRS = sorted(p for p in CORPUS_DIR.glob("oce-*") if p.is_dir())


def _load_oracle():
    """Import ``oracle_decide`` from the emitter script (the single source)."""
    path = REPO / "tasks" / "_authoring" / "emit_corpus.py"
    spec = importlib.util.spec_from_file_location("emit_corpus", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.oracle_decide


oracle_decide = _load_oracle()


def _spec_of(task_dir: Path) -> TaskSpec:
    gt = json.loads((task_dir / "tests" / "ground_truth.json").read_text())
    return TaskSpec.from_dict(gt)


pytestmark = pytest.mark.skipif(not TASK_DIRS, reason="corpus not emitted")


def test_corpus_is_complete():
    # 45 tasks: 9 families x tiers per DEFAULT_PLAN.
    assert len(TASK_DIRS) == 45


@pytest.mark.parametrize("task_dir", TASK_DIRS, ids=lambda p: p.name)
def test_corpus_task_is_valid_and_graded(task_dir: Path):
    assert Task.is_valid_dir(task_dir), f"{task_dir} is not a valid Harbor task"

    spec = _spec_of(task_dir)

    # Tamper-proof recomputation from (family, params, seed).
    acceptable = recertify_spec(spec)
    assert acceptable is not None, f"{spec.task_id} no longer certifies"
    assert acceptable == spec.acceptable_set()

    # The reference oracle lands in the acceptable set (reward 1); wrong -> 0.
    frame = pd.read_csv(task_dir / "environment" / "data" / "experiment.csv")
    decision = oracle_decide(frame, spec.delta, G_TOL, SRM_ALPHA, spec.alpha)
    assert score({"decision": decision}, acceptable) == 1

    wrong = next(d for d in Decision if d not in acceptable)
    assert score({"decision": wrong.value}, acceptable) == 0
    assert score("", acceptable) == 0  # missing deliverable fails the pre-gate


@pytest.mark.parametrize("task_dir", TASK_DIRS, ids=lambda p: p.name)
def test_corpus_public_data_is_consistent_and_leak_free(task_dir: Path):
    spec = _spec_of(task_dir)

    on_disk = pd.read_csv(task_dir / "environment" / "data" / "experiment.csv")
    regenerated = materialize_public_data(spec)

    # Byte-for-byte the same frame the grader scores (same DGP, same seed).
    pd.testing.assert_frame_equal(on_disk, regenerated, check_dtype=False)

    # Only the family's public columns are present.
    allowed = set(TEMPLATES[spec.family].public_columns)
    assert set(on_disk.columns) <= allowed

    # The hidden ground truth is not reachable from the agent's environment.
    env = task_dir / "environment"
    assert not (env / "ground_truth.json").exists()
    assert not any(p.name == "ground_truth.json" for p in env.rglob("*"))
