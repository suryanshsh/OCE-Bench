"""OCE-Bench core: statistical core (Inc 0), decision policy (Inc 1), the
temporal trajectory + generator/server seam (Inc 3), the peeking trap (Inc 4),
the funnel + guardrail trap (Inc 5), the trap framework with the SRM,
underpowering, and mix-shift traps (Inc 6), the task authoring engine
(Inc 7), and the baselines / leaderboard / anti-gaming layer (Inc 8).

Public surface:
- :class:`BernoulliFunnelDGP` — known-effect synthetic A/B data generator.
- :class:`TrajectoryDGP` — temporal generator: arrivals over days.
- :class:`FunnelDGP` — multi-stage funnel with a correlated guardrail metric.
- :class:`MetricsServer` — agent-facing metrics/clock seam that hides ground truth.
- :func:`diff_in_means` / :func:`stratified_diff_in_means` — the grader's estimators.
- :class:`Decision` / :class:`DecisionSubmission` — the structured deliverable.
- :func:`correct_decision` / :func:`correct_decision_with_guardrail` — decision policy.
- :class:`Trap` / :func:`certify_trap` — the common trap protocol and certifier.
- :class:`SRMTrap` / :class:`UnderpoweringTrap` / :class:`MixShiftTrap` — the traps.
- :class:`TaskSpec` / :func:`generate_batch` — the authoring engine and corpus.
- :class:`TaskView` / :data:`BASELINES` / :func:`evaluate_baselines` — the agent
  seam, the reference policy ladder, and the leaderboard.
- :func:`scan_policy` / :func:`audit_corpus_leakage` — anti-gaming + contamination.
- :func:`score` — two-gate 0/1 verifier.
"""

from oce_bench.dgp import BernoulliFunnelDGP, Trial
from oce_bench.decision import (
    Decision,
    DecisionSubmission,
    correct_decision,
    decision_label,
    is_clean_decisive,
    truth_label,
)
from oce_bench.estimator import (
    DiffInMeansResult,
    diff_in_means,
    stratified_diff_in_means,
)
from oce_bench.scoring import (
    decision_matches,
    parse_submission,
    passes_pregate,
    score,
)
from oce_bench.trajectory import ARRIVAL_DAY, Trajectory, TrajectoryDGP
from oce_bench.server import MetricsServer, QueryLogEntry
from oce_bench.sequential import (
    Look,
    first_favorable_significant,
    running_looks,
)
from oce_bench.certification import (
    PeekingCertification,
    RealizationReport,
    certify_peeking_seed,
    find_peeking_seed,
    measure_realization,
)
from oce_bench.funnel import (
    CARTED,
    REFUND,
    FunnelDGP,
    FunnelParams,
    FunnelTrial,
    base_funnel,
    couple_guardrail,
)
from oce_bench.guardrail import (
    GuardrailCertification,
    GuardrailReport,
    certify_guardrail_seed,
    correct_decision_with_guardrail,
    find_guardrail_seed,
    guardrail_violated,
    measure_guardrail,
)
from oce_bench.traps import (
    Trap,
    TrapCertification,
    TrapEvaluation,
    TrapReport,
    certify_trap,
    find_trap_seed,
    measure_trap,
)
from oce_bench.srm import (
    SRMDGP,
    SRMTrap,
    SRMTrial,
    correct_decision_with_srm,
    srm_pvalue,
)
from oce_bench.underpowering import (
    UnderpoweringTrap,
    correct_policy_ship_rate,
    significance_vs_zero_decision,
)
from oce_bench.mixshift import (
    MixShiftDGP,
    MixShiftTrap,
    MixShiftTrial,
    correct_decision_stratified,
    mixshift_pvalue,
)
from oce_bench.authoring import (
    DEFAULT_PLAN,
    FAMILIES,
    TIERS,
    ScenarioTemplate,
    TaskSpec,
    acceptable_for_spec,
    assign_splits,
    best_constant_policy_rate,
    build_manifest,
    decision_distribution,
    generate_batch,
    load_manifest,
    materialize_public_data,
    recertify_spec,
    write_manifest,
)
from oce_bench.baselines import (
    BASELINES,
    LeaderboardEntry,
    Policy,
    TaskOutcome,
    TaskView,
    build_view,
    checklist_policy,
    constant_policy,
    delta_aware_policy,
    evaluate_baselines,
    evaluate_policies,
    expert_policy,
    format_leaderboard,
    naive_significance_policy,
    random_policy,
    run_policy,
    select_split,
)
from oce_bench.audit import (
    FORBIDDEN_FIELDS,
    GamingReport,
    LeakageReport,
    audit_corpus_leakage,
    audit_view_leakage,
    build_public_manifest,
    data_sensitivity,
    is_constant_policy,
    public_manifest_leaks,
    public_task_record,
    scan_policies,
    scan_policy,
    write_public_manifest,
)

__all__ = [
    "BernoulliFunnelDGP",
    "Trial",
    "DiffInMeansResult",
    "diff_in_means",
    "Decision",
    "DecisionSubmission",
    "correct_decision",
    "decision_label",
    "truth_label",
    "is_clean_decisive",
    "stratified_diff_in_means",
    "score",
    "parse_submission",
    "passes_pregate",
    "decision_matches",
    "TrajectoryDGP",
    "Trajectory",
    "ARRIVAL_DAY",
    "MetricsServer",
    "QueryLogEntry",
    "Look",
    "running_looks",
    "first_favorable_significant",
    "PeekingCertification",
    "RealizationReport",
    "certify_peeking_seed",
    "find_peeking_seed",
    "measure_realization",
    "CARTED",
    "REFUND",
    "FunnelDGP",
    "FunnelParams",
    "FunnelTrial",
    "base_funnel",
    "couple_guardrail",
    "GuardrailCertification",
    "GuardrailReport",
    "certify_guardrail_seed",
    "correct_decision_with_guardrail",
    "find_guardrail_seed",
    "guardrail_violated",
    "measure_guardrail",
    "Trap",
    "TrapEvaluation",
    "TrapCertification",
    "TrapReport",
    "certify_trap",
    "find_trap_seed",
    "measure_trap",
    "SRMDGP",
    "SRMTrial",
    "SRMTrap",
    "srm_pvalue",
    "correct_decision_with_srm",
    "UnderpoweringTrap",
    "significance_vs_zero_decision",
    "correct_policy_ship_rate",
    "MixShiftDGP",
    "MixShiftTrial",
    "MixShiftTrap",
    "mixshift_pvalue",
    "correct_decision_stratified",
    "TaskSpec",
    "ScenarioTemplate",
    "FAMILIES",
    "TIERS",
    "DEFAULT_PLAN",
    "generate_batch",
    "assign_splits",
    "decision_distribution",
    "best_constant_policy_rate",
    "recertify_spec",
    "acceptable_for_spec",
    "materialize_public_data",
    "build_manifest",
    "write_manifest",
    "load_manifest",
    "TaskView",
    "build_view",
    "Policy",
    "BASELINES",
    "random_policy",
    "constant_policy",
    "naive_significance_policy",
    "delta_aware_policy",
    "checklist_policy",
    "expert_policy",
    "run_policy",
    "evaluate_policies",
    "evaluate_baselines",
    "select_split",
    "format_leaderboard",
    "LeaderboardEntry",
    "TaskOutcome",
    "scan_policy",
    "scan_policies",
    "is_constant_policy",
    "data_sensitivity",
    "GamingReport",
    "audit_view_leakage",
    "audit_corpus_leakage",
    "LeakageReport",
    "public_task_record",
    "build_public_manifest",
    "public_manifest_leaks",
    "write_public_manifest",
    "FORBIDDEN_FIELDS",
]
