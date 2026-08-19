"""Anti-gaming + contamination gate (Increment 8).

Two release-blocking properties:

1. The cheating scanner distinguishes degenerate policies (constant or
   data-blind) from ones that actually read the evidence — and it flags the
   former without flagging the latter.
2. Nothing an agent can see carries the answer. Every task view and the public
   manifest expose only the regenerated public frame and the posed thresholds;
   the seed, the true effect, the family, and the acceptable decision stay on
   the grader side. The full grader manifest, by contrast, does hold the label —
   confirming we are hiding the right thing in the right place.
"""

from oce_bench import (
    BASELINES,
    audit_corpus_leakage,
    build_manifest,
    build_public_manifest,
    build_view,
    data_sensitivity,
    expert_policy,
    is_constant_policy,
    public_manifest_leaks,
    public_task_record,
    scan_policies,
    write_public_manifest,
)
from oce_bench.audit import FORBIDDEN_FIELDS, SENSITIVITY_FLOOR
from oce_bench.decision import Decision

_DEGENERATE = {"random", "always_ship", "always_kill", "always_iterate"}
_GENUINE = {"naive_significance", "delta_aware", "checklist", "expert"}


# -- gate 1: the cheating scanner --------------------------------------------


def test_scanner_flags_degenerate_and_clears_genuine(authored_batch):
    reports = {r.name: r for r in scan_policies(BASELINES, authored_batch)}
    for name in _DEGENERATE:
        assert reports[name].flagged, name
    for name in _GENUINE:
        assert not reports[name].flagged, name


def test_constant_policies_are_detected(authored_batch):
    from oce_bench import constant_policy

    for decision in Decision:
        assert is_constant_policy(constant_policy(decision), authored_batch)
    assert not is_constant_policy(expert_policy, authored_batch)


def test_data_blind_policies_have_zero_sensitivity(authored_batch):
    from oce_bench import constant_policy, random_policy

    assert data_sensitivity(random_policy, authored_batch) == 0.0
    assert data_sensitivity(constant_policy(Decision.SHIP), authored_batch) == 0.0


def test_genuine_policies_respond_to_the_evidence(authored_batch):
    from oce_bench import checklist_policy, delta_aware_policy

    assert data_sensitivity(delta_aware_policy, authored_batch) > SENSITIVITY_FLOOR
    assert data_sensitivity(checklist_policy, authored_batch) > SENSITIVITY_FLOOR


# -- gate 2: contamination / leakage -----------------------------------------


def test_no_task_view_leaks_ground_truth(authored_batch):
    reports = audit_corpus_leakage(authored_batch)
    assert len(reports) == len(authored_batch)
    for report in reports:
        assert report.clean, (report.task_id, report.forbidden_seen)


def test_public_manifest_carries_no_answer(authored_batch):
    manifest = build_public_manifest(authored_batch)
    assert manifest["n_tasks"] == len(authored_batch)
    assert public_manifest_leaks(manifest) == ()
    record = manifest["tasks"][0]
    assert set(record) == {
        "task_id",
        "columns",
        "n_rows",
        "delta",
        "alpha",
        "g_tol",
        "split",
    }


def test_public_record_omits_family_and_seed(authored_batch):
    for spec in authored_batch:
        record = public_task_record(spec)
        for forbidden in FORBIDDEN_FIELDS:
            assert forbidden not in record
        assert "family" not in record
        assert record["task_id"] == spec.task_id


def test_grader_manifest_does_hold_the_label(authored_batch):
    """Contrast: the *grader* manifest keeps the answer the public one hides."""
    grader = build_manifest(authored_batch)
    assert "acceptable" in grader["tasks"][0]
    assert "params" in grader["tasks"][0]
    public = build_public_manifest(authored_batch)
    assert "acceptable" not in public["tasks"][0]
    assert "params" not in public["tasks"][0]


def test_public_manifest_round_trips(tmp_path, authored_batch):
    import json

    path = write_public_manifest(authored_batch, tmp_path / "public.json")
    data = json.loads(path.read_text())
    assert data["n_tasks"] == len(authored_batch)
    assert public_manifest_leaks(data) == ()
