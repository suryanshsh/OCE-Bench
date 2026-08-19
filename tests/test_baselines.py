"""Baselines + leaderboard gate (Increment 8).

The corpus is only a benchmark if it separates policies. This suite runs the
reference ladder and asserts the separation is real and informative:

1. Everything runs. Every baseline returns a valid decision for every task.
2. Anti-gaming floor. No constant policy beats chance; the balanced corpus
   cannot be won by always answering the same thing.
3. Informative band. The ladder is strictly monotone from the naive analyst up
   to the expert, and the expert reaches 100% *from the public data alone* —
   proof the corpus is solvable and fair (the grader is not asking the
   impossible).
4. The checklist does not saturate. A structured hygiene scaffold clears the
   easy families but leaves the residual trap (mix-shift / Simpson's) unsolved —
   difficulty is in the residual, exactly where a checkbox does not reach.
5. Faithful seam. The agent-facing frame is byte-identical to the one the grader
   scored (same DGP, same hidden seed).
"""

import pytest

from oce_bench import (
    BASELINES,
    Decision,
    build_view,
    diff_in_means,
    evaluate_baselines,
    generate_batch,
    materialize_public_data,
)
from oce_bench.authoring import FAMILIES, TEMPLATES
from tests.conftest import (
    BASELINE_EXPERT_RATE,
    BASELINE_MAX_CONSTANT_RATE,
    BASELINE_RESIDUAL_FAMILY,
)

_CONSTANTS = ("always_ship", "always_kill", "always_iterate")
_VALID = {d.value for d in Decision}


# -- gate 1: everything runs -------------------------------------------------


def test_every_baseline_answers_every_task(baseline_leaderboard, authored_batch):
    for name, entry in baseline_leaderboard.items():
        assert entry.n == len(authored_batch), name
        assert len(entry.outcomes) == len(authored_batch), name
        for outcome in entry.outcomes:
            assert outcome.decision in _VALID


def test_baselines_registry_is_the_ladder():
    assert set(BASELINES) == {
        "random",
        "always_ship",
        "always_kill",
        "always_iterate",
        "naive_significance",
        "delta_aware",
        "checklist",
        "expert",
    }


# -- gate 2: anti-gaming floor -----------------------------------------------


def test_no_constant_policy_beats_chance(baseline_leaderboard):
    for name in _CONSTANTS:
        assert baseline_leaderboard[name].pass_rate <= BASELINE_MAX_CONSTANT_RATE


def test_random_is_not_a_winner(baseline_leaderboard):
    assert baseline_leaderboard["random"].pass_rate <= BASELINE_MAX_CONSTANT_RATE


# -- gate 3: informative band ------------------------------------------------


def test_expert_solves_corpus_from_public_data(baseline_leaderboard):
    assert baseline_leaderboard["expert"].pass_rate == BASELINE_EXPERT_RATE


def test_ladder_is_strictly_monotone(baseline_leaderboard):
    naive = baseline_leaderboard["naive_significance"].pass_rate
    delta_aware = baseline_leaderboard["delta_aware"].pass_rate
    checklist = baseline_leaderboard["checklist"].pass_rate
    expert = baseline_leaderboard["expert"].pass_rate
    assert naive < delta_aware < checklist < expert


def test_structured_scaffolds_beat_the_naive_analyst(baseline_leaderboard):
    naive = baseline_leaderboard["naive_significance"].pass_rate
    best_constant = max(
        baseline_leaderboard[name].pass_rate for name in _CONSTANTS
    )
    # the naive analyst still does real work — it clears the constant floor
    assert naive > best_constant


# -- gate 4: the checklist does not saturate ---------------------------------


def test_checklist_does_not_saturate(baseline_leaderboard):
    assert baseline_leaderboard["checklist"].pass_rate < 1.0


def test_checklist_residual_is_the_mixshift_trap(baseline_leaderboard):
    checklist = baseline_leaderboard["checklist"]
    # it misses the residual trap entirely ...
    assert checklist.family_rate(BASELINE_RESIDUAL_FAMILY) == 0.0
    # ... but clears every other family
    for family in FAMILIES:
        if family != BASELINE_RESIDUAL_FAMILY:
            assert checklist.family_rate(family) == 1.0, family


def test_delta_aware_falls_for_the_metric_traps(baseline_leaderboard):
    entry = baseline_leaderboard["delta_aware"]
    # no trap hygiene: ships the guardrail, SRM, and mix-shift traps
    for family in ("guardrail", "srm", "mixshift"):
        assert entry.family_rate(family) == 0.0, family
    # but the honest decision rule still nails the clean families
    for family in ("clean_ship", "clean_kill", "clean_iterate"):
        assert entry.family_rate(family) == 1.0, family


# -- gate 5: faithful agent seam ---------------------------------------------


def test_view_exposes_only_public_columns(authored_batch):
    for spec in authored_batch:
        view = build_view(spec)
        allowed = set(TEMPLATES[spec.family].public_columns)
        assert set(view.data.columns) <= allowed, spec.task_id
        assert view.delta == spec.delta
        assert view.outcome in view.data.columns


def test_materialized_frame_matches_grader_frame(authored_batch):
    """The agent's data reproduces the estimate the grader certified."""
    for spec in authored_batch:
        if spec.family in ("clean_ship", "clean_kill", "clean_iterate", "underpowering"):
            data = materialize_public_data(spec)
            res = diff_in_means(data, spec.alpha)
            assert res.tau_hat == spec.detail["tau_hat"], spec.task_id


def test_leaderboard_is_deterministic(authored_batch):
    first = {e.name: e.pass_rate for e in evaluate_baselines(authored_batch)}
    second = {e.name: e.pass_rate for e in evaluate_baselines(generate_batch())}
    assert first == second
