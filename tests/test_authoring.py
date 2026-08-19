"""Task authoring engine gate (Increment 7).

This is the acceptance suite for the corpus itself. Where Increments 1-6
certified the individual *mechanisms* (clean effects, the peeking / guardrail /
SRM / underpowering / mix-shift traps), this gate certifies the *batch* those
mechanisms are compiled into:

1. Generation. The default plan yields a balanced batch inside the advertised
   30-50 range, with unique ids, and generation is deterministic.
2. Tamper-proof re-certification. Every task's acceptable decision is re-derived
   from only its stored ``(family, params, seed)`` by the same oracle used at
   authoring time — nothing trusts the label written in the manifest.
3. Balance. No constant policy wins the corpus; all three decisions appear.
4. Difficulty calibration. Difficulty is a deterministic, monotone-per-family
   property of the tier parameters, and every tier actually certifies.
5. Splits. ``lite`` / ``public`` / ``held_out`` partition the batch, ``lite``
   covers every family, and the eval split is a sensible minority.
6. Manifest round-trip. The on-disk manifest reloads to an identical corpus.
"""

import json
from collections import Counter

import pytest

from oce_bench import (
    DEFAULT_PLAN,
    FAMILIES,
    TIERS,
    Decision,
    ScenarioTemplate,
    TaskSpec,
    best_constant_policy_rate,
    build_manifest,
    decision_distribution,
    generate_batch,
    load_manifest,
    recertify_spec,
    write_manifest,
)
from oce_bench.authoring import TEMPLATES, TIER_PARAMS, DELTA, _design_margin
from tests.conftest import (
    AUTHORING_MAX_CONSTANT_WIN,
    AUTHORING_MAX_TASKS,
    AUTHORING_MIN_TASKS,
    AUTHORING_N_TASKS,
)

# -- gate 1: generation ------------------------------------------------------


def test_batch_size_in_advertised_range(authored_batch):
    assert AUTHORING_MIN_TASKS <= len(authored_batch) <= AUTHORING_MAX_TASKS
    assert len(authored_batch) == AUTHORING_N_TASKS


def test_batch_matches_plan_counts(authored_batch):
    got = Counter((s.family, s.tier) for s in authored_batch)
    for family, tiers in DEFAULT_PLAN.items():
        for tier, count in tiers.items():
            assert got[(family, tier)] == count


def test_task_ids_unique(authored_batch):
    ids = [s.task_id for s in authored_batch]
    assert len(set(ids)) == len(ids)


def test_generation_is_deterministic(authored_batch):
    again = generate_batch()
    assert [s.task_id for s in again] == [s.task_id for s in authored_batch]
    assert [s.acceptable for s in again] == [s.acceptable for s in authored_batch]
    assert [s.seed for s in again] == [s.seed for s in authored_batch]
    assert [s.split for s in again] == [s.split for s in authored_batch]


def test_specs_are_taskspecs_with_singleton_labels(authored_batch):
    for s in authored_batch:
        assert isinstance(s, TaskSpec)
        assert s.acceptable  # non-empty acceptable set
        assert set(s.acceptable) <= {d.value for d in Decision}
        assert s.truth in {d.value for d in Decision}


# -- gate 2: tamper-proof re-certification -----------------------------------


def test_every_task_recertifies_from_stored_params(authored_batch):
    """The verifier path: re-derive each label from only (family, params, seed)."""
    for s in authored_batch:
        acceptable = recertify_spec(s)
        assert acceptable is not None, f"{s.task_id} no longer certifies"
        assert acceptable == s.acceptable_set(), s.task_id


def test_trap_flags_match_family(authored_batch):
    for s in authored_batch:
        assert s.is_trap == TEMPLATES[s.family].is_trap
        assert tuple(s.public_columns) == TEMPLATES[s.family].public_columns


def test_truth_is_consistent_with_acceptable(authored_batch):
    """Decisive clean tasks answer their own truth; iterate/trap tasks need not.

    The ``truth`` field is the underlying state of the world; ``acceptable`` is
    the honest call given the data. For a *decisive* clean task these coincide.
    For ``clean_iterate`` the effect sits on the practical boundary, so the true
    state is a marginal ship/kill while the honest data-limited call is
    ``iterate``. For a trap the safe call deliberately differs from the state the
    naive analyst would (mis)read off the surface.
    """
    decisive_clean = {"clean_ship", "clean_kill", "guardrail_safe"}
    for s in authored_batch:
        if s.family in decisive_clean:
            assert s.acceptable == (s.truth,), s.task_id
        elif s.family == "clean_iterate":
            assert s.acceptable == (Decision.ITERATE.value,), s.task_id
        assert s.truth in {d.value for d in Decision}


# -- gate 3: balance (no constant policy wins) -------------------------------


def test_no_constant_policy_wins(authored_batch):
    decision, rate = best_constant_policy_rate(authored_batch)
    assert rate <= AUTHORING_MAX_CONSTANT_WIN, (decision, rate)


def test_all_three_decisions_present(authored_batch):
    dist = decision_distribution(authored_batch)
    assert all(dist[d.value] > 0 for d in Decision)
    # the default plan is deliberately balanced 15/15/15
    assert dist == {"ship": 15, "kill": 15, "iterate": 15}


# -- gate 4: difficulty calibration ------------------------------------------


@pytest.mark.parametrize("family", FAMILIES)
def test_design_margin_is_monotone_per_family(family):
    """Difficulty (statistical head-room) strictly decreases easy > medium > hard."""
    margins = [
        _design_margin(family, TIER_PARAMS[family][tier], DELTA) for tier in TIERS
    ]
    assert margins[0] > margins[1] > margins[2], dict(zip(TIERS, margins))


@pytest.mark.parametrize("family", FAMILIES)
def test_every_tier_certifies_at_least_one_seed(family):
    template = ScenarioTemplate(family)
    for tier in TIERS:
        found = next(
            (spec for spec in (template.certify(tier, seed) for seed in range(200))
             if spec is not None),
            None,
        )
        assert found is not None, f"{family}/{tier} certified no seed in 200"


def test_stored_difficulty_matches_design_margin(authored_batch):
    for s in authored_batch:
        expected = _design_margin(s.family, s.params, s.delta)
        assert s.difficulty == pytest.approx(expected)


# -- gate 5: splits ----------------------------------------------------------


def test_splits_partition_the_batch(authored_batch):
    by_split = Counter(s.split for s in authored_batch)
    assert set(by_split) == {"lite", "public", "held_out"}
    assert sum(by_split.values()) == len(authored_batch)


def test_lite_covers_every_family_once(authored_batch):
    lite = [s for s in authored_batch if s.split == "lite"]
    assert {s.family for s in lite} == set(FAMILIES)
    assert len(lite) == len(FAMILIES)


def test_held_out_is_a_minority(authored_batch):
    by_split = Counter(s.split for s in authored_batch)
    assert 0 < by_split["held_out"] < by_split["public"]


def test_splits_are_deterministic(authored_batch):
    again = {s.task_id: s.split for s in generate_batch()}
    for s in authored_batch:
        assert again[s.task_id] == s.split


# -- gate 6: manifest round-trip ---------------------------------------------


def test_manifest_reloads_to_identical_corpus(authored_batch):
    manifest = build_manifest(authored_batch)
    assert manifest["n_tasks"] == len(authored_batch)
    assert manifest["decision_distribution"] == decision_distribution(authored_batch)

    reloaded = [TaskSpec.from_dict(t) for t in manifest["tasks"]]
    assert [s.task_id for s in reloaded] == [s.task_id for s in authored_batch]
    for a, b in zip(reloaded, authored_batch):
        assert a.acceptable == b.acceptable
        assert a.seed == b.seed
        assert a.split == b.split
        assert a.params == b.params


def test_manifest_file_round_trip(tmp_path, authored_batch):
    path = write_manifest(authored_batch, tmp_path / "corpus.json")
    data = json.loads(path.read_text())
    assert data["n_tasks"] == len(authored_batch)

    reloaded = load_manifest(path)
    assert [s.task_id for s in reloaded] == [s.task_id for s in authored_batch]
    # reloaded specs still re-certify (labels were never trusted from disk)
    for s in reloaded:
        assert recertify_spec(s) == s.acceptable_set()
