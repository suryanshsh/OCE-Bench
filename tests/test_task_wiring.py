"""Task-wiring regression guard (Increments 2 and 4), no Docker required.

For every authored task directory: it validates under Harbor, its hidden
ground truth regenerates data whose correct analysis yields exactly the expected
decision, the shared scorer rewards the correct label 1 and a wrong label 0, and
the public CSV exposes only the intended columns (never seed/tau/delta).

Two task families are covered by dispatching on the ground-truth schema:
static single-shot tasks (``n`` + ``BernoulliFunnelDGP``) and temporal
trajectory tasks (``n_per_day``/``n_days`` + ``TrajectoryDGP``).
"""

import json
from pathlib import Path

import pytest
from harbor.models.task.task import Task

from oce_bench import (
    BernoulliFunnelDGP,
    Decision,
    TrajectoryDGP,
    correct_decision,
    diff_in_means,
    score,
)

TASKS_DIR = Path(__file__).resolve().parents[1] / "tasks"
TASK_DIRS = sorted(p for p in TASKS_DIR.glob("ab-decision-*") if p.is_dir())


def _authoritative_result(gt: dict):
    """Regenerate the authoritative data from hidden ground truth and analyze it.

    Temporal tasks carry ``n_per_day``/``n_days`` and use ``TrajectoryDGP``; the
    correct decision is the single analysis on the full horizon. Static tasks
    carry ``n`` and use ``BernoulliFunnelDGP``.
    """
    if "n_per_day" in gt:
        data = (
            TrajectoryDGP(gt["p_control"], gt["tau"], gt["n_per_day"], gt["n_days"])
            .generate(gt["seed"])
            .data
        )
    else:
        data = (
            BernoulliFunnelDGP(gt["p_control"], gt["tau"], gt["n"])
            .generate(gt["seed"])
            .data
        )
    return diff_in_means(data)


def _expected_header(gt: dict) -> str:
    return "arm,converted,arrival_day" if "n_per_day" in gt else "arm,converted"


@pytest.mark.parametrize("task_dir", TASK_DIRS, ids=lambda p: p.name)
def test_task_is_valid_and_scores_correctly(task_dir: Path):
    assert Task.is_valid_dir(task_dir), f"{task_dir} is not a valid Harbor task"

    gt = json.loads((task_dir / "tests" / "ground_truth.json").read_text())
    result = _authoritative_result(gt)
    acceptable = correct_decision(result, gt["delta"])

    expected = Decision(gt["expected_decision"])
    assert acceptable == {expected}

    wrong = next(d for d in Decision if d is not expected)
    assert score(json.dumps({"decision": expected.value}), acceptable) == 1
    assert score(json.dumps({"decision": wrong.value}), acceptable) == 0
    assert score("", acceptable) == 0  # missing deliverable fails the pre-gate


@pytest.mark.parametrize("task_dir", TASK_DIRS, ids=lambda p: p.name)
def test_public_data_hides_ground_truth(task_dir: Path):
    # The agent-facing CSV must expose only the intended columns — never
    # seed/tau/delta or any other hidden parameter.
    gt = json.loads((task_dir / "tests" / "ground_truth.json").read_text())
    csv = (task_dir / "environment" / "data" / "experiment.csv").read_text(
        encoding="utf-8"
    )
    header = csv.splitlines()[0].strip()
    assert header == _expected_header(gt)
