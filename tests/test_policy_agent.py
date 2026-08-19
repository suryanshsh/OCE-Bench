"""Parity guard: the container policy script == the in-process baseline ladder.

The measured band (``run_corpus_agents.py``) only replaces the simulated band if
the self-contained script embedded in :mod:`policy_agent` computes the *same*
decision as :mod:`oce_bench.baselines` on every task. This test runs the exact
script body (with the container paths redirected to temp files) against the
materialized public frame of all 45 certified tasks and asserts each policy's
decision matches its library counterpart — no Docker required.
"""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
from pathlib import Path

import pytest

from oce_bench import Decision, generate_batch, materialize_public_data
from oce_bench.baselines import BASELINES, build_view

REPO = Path(__file__).resolve().parents[1]
AGENT_PATH = REPO / "tasks" / "_authoring" / "policy_agent.py"

pytestmark = pytest.mark.skipif(
    not AGENT_PATH.exists(), reason="policy_agent.py not present"
)


def _load_agent():
    spec = importlib.util.spec_from_file_location("policy_agent", AGENT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_AGENT = _load_agent()
_SPECS = generate_batch()
# random uses a data hash (a blind floor), not the library's task-id hash, so it
# is compared only for validity, not exact equality.
_DETERMINISTIC = [p for p in _AGENT.POLICIES if p != "random"]


def _run_script(policy: str, csv_path: Path) -> str:
    src = _AGENT.POLICY_SCRIPT.replace("/app/experiment.csv", str(csv_path))
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        out_path = handle.name
    src = src.replace("/app/decision.json", out_path)
    os.environ["OCE_POLICY"] = policy
    exec(compile(src, "<policy_script>", "exec"), {})
    return json.loads(Path(out_path).read_text())["decision"]


@pytest.mark.parametrize("policy", _DETERMINISTIC)
def test_policy_script_matches_library_baseline(policy: str, tmp_path: Path) -> None:
    for index, spec in enumerate(_SPECS):
        csv_path = tmp_path / f"{index}.csv"
        materialize_public_data(spec).to_csv(csv_path, index=False)
        got = _run_script(policy, csv_path)
        want = BASELINES[policy](build_view(spec)).value
        assert got == want, f"{policy} on {spec.task_id}: script={got} library={want}"


def test_random_policy_returns_valid_decision(tmp_path: Path) -> None:
    valid = {d.value for d in Decision}
    for index, spec in enumerate(_SPECS):
        csv_path = tmp_path / f"{index}.csv"
        materialize_public_data(spec).to_csv(csv_path, index=False)
        assert _run_script("random", csv_path) in valid
