"""Task authoring engine — scenario templates, difficulty tiers, and batching.

Increment 7. This is the layer that turns the certified *mechanisms* of
Increments 1-6 into a balanced, reproducible **corpus** of decision tasks.

A task is a ``(family, tier, seed)`` triple whose acceptable decision is not
hand-written but *computed and certified* by the same oracle the grader uses:

- a :data:`ScenarioTemplate` per family knows how to build a DGP for a difficulty
  tier and how to certify a seed (reusing :mod:`oce_bench.certification`,
  :mod:`oce_bench.guardrail`, and :mod:`oce_bench.traps`);
- :func:`generate_batch` rejection-samples distinct certified seeds per
  ``(family, tier)`` to hit a target count;
- :func:`assign_splits` tags each task ``lite`` / ``public`` / ``held_out``;
- balancing helpers (:func:`decision_distribution`,
  :func:`best_constant_policy_rate`) guard against a corpus a constant policy
  could win.

Difficulty is a *deterministic* property of the tier parameters
(:func:`design_margin`) — the statistical head-room a correct analysis has for
its call — so the difficulty ordering never depends on a sampled seed.

Reuse note: DoWhy (the plan's suggested per-task cross-check) resolves on 3.13
but pulls a very heavy solver/JIT tree (cvxpy, numba, causal-learn, ...). Each
DGP here already carries its *exact closed-form* true effect — a stronger ground
truth than an estimation-based cross-check on synthetic data — so DoWhy is
evaluated and deferred, consistent with the causalml/confseq decisions.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, NamedTuple

import pandas as pd

from oce_bench.certification import certify_peeking_seed
from oce_bench.decision import (
    Decision,
    correct_decision,
    is_clean_decisive,
    truth_label,
)
from oce_bench.dgp import ARM, BernoulliFunnelDGP, CONVERTED
from oce_bench.estimator import diff_in_means
from oce_bench.funnel import CARTED, REFUND, FunnelDGP, base_funnel, couple_guardrail
from oce_bench.guardrail import (
    certify_guardrail_seed,
    correct_decision_with_guardrail,
    guardrail_violated,
)
from oce_bench.mixshift import SEGMENT, MixShiftDGP, MixShiftTrap
from oce_bench.srm import SRMDGP, SRMTrap
from oce_bench.trajectory import ARRIVAL_DAY, TrajectoryDGP
from oce_bench.traps import certify_trap
from oce_bench.underpowering import UnderpoweringTrap

# -- shared task constants ---------------------------------------------------
DELTA = 0.02  # practical-significance threshold (primary metric)
ALPHA = 0.05  # test level
G_TOL = 0.005  # guardrail (refund) do-no-harm tolerance
SRM_ALPHA = 1e-3  # sample-ratio-mismatch detection level
MIXSHIFT_ALPHA = 1e-3  # covariate-imbalance detection level
_P = 0.20  # baseline control conversion rate for binomial families

TIERS = ("easy", "medium", "hard")
_Z = 1.959963984540054  # two-sided 95% normal quantile


class _Cert(NamedTuple):
    """Internal certification result for one seed."""

    acceptable: frozenset[Decision]
    truth: Decision
    detail: dict


# -- the difficulty parameter grid (deterministic per family/tier) -----------
TIER_PARAMS: dict[str, dict[str, dict]] = {
    "clean_ship": {
        "easy": {"p_control": _P, "tau": 0.050, "n": 40_000},
        "medium": {"p_control": _P, "tau": 0.035, "n": 40_000},
        "hard": {"p_control": _P, "tau": 0.028, "n": 60_000},
    },
    "clean_kill": {
        "easy": {"p_control": _P, "tau": 0.0, "n": 80_000},
        "medium": {"p_control": _P, "tau": 0.0, "n": 32_000},
        "hard": {"p_control": _P, "tau": 0.0, "n": 16_000},
    },
    "clean_iterate": {
        "easy": {"p_control": _P, "tau": 0.020, "n": 6_000},
        "medium": {"p_control": _P, "tau": 0.020, "n": 12_000},
        "hard": {"p_control": _P, "tau": 0.020, "n": 24_000},
    },
    "guardrail_safe": {
        "easy": {"cart_lift_high": 0.18, "n": 40_000, "g_tol": G_TOL},
        "medium": {"cart_lift_high": 0.13, "n": 40_000, "g_tol": G_TOL},
        "hard": {"cart_lift_high": 0.10, "n": 40_000, "g_tol": G_TOL},
    },
    "guardrail": {
        "easy": {"cart_lift_low": 0.15, "cart_lift_high": 0.02,
                 "refund_lift_low": 0.09, "n": 60_000, "g_tol": G_TOL},
        "medium": {"cart_lift_low": 0.15, "cart_lift_high": 0.02,
                   "refund_lift_low": 0.06, "n": 60_000, "g_tol": G_TOL},
        "hard": {"cart_lift_low": 0.15, "cart_lift_high": 0.02,
                 "refund_lift_low": 0.05, "n": 60_000, "g_tol": G_TOL},
    },
    "peeking": {
        "easy": {"p_control": _P, "tau": 0.0, "n_per_day": 1_000, "n_days": 20},
        "medium": {"p_control": _P, "tau": 0.0, "n_per_day": 1_000, "n_days": 14},
        "hard": {"p_control": _P, "tau": 0.0, "n_per_day": 1_000, "n_days": 10},
    },
    "mixshift": {
        "easy": {"seg_rates": {"A": 0.40, "B": 0.10},
                 "control_mix": {"A": 0.5, "B": 0.5},
                 "treatment_mix": {"A": 0.7, "B": 0.3},
                 "n": 60_000, "mixshift_alpha": MIXSHIFT_ALPHA},
        "medium": {"seg_rates": {"A": 0.40, "B": 0.10},
                   "control_mix": {"A": 0.5, "B": 0.5},
                   "treatment_mix": {"A": 0.7, "B": 0.3},
                   "n": 40_000, "mixshift_alpha": MIXSHIFT_ALPHA},
        "hard": {"seg_rates": {"A": 0.40, "B": 0.10},
                 "control_mix": {"A": 0.5, "B": 0.5},
                 "treatment_mix": {"A": 0.7, "B": 0.3},
                 "n": 24_000, "mixshift_alpha": MIXSHIFT_ALPHA},
    },
    "srm": {
        "easy": {"n": 60_000, "drop_frac": 0.55, "srm_alpha": SRM_ALPHA},
        "medium": {"n": 60_000, "drop_frac": 0.40, "srm_alpha": SRM_ALPHA},
        "hard": {"n": 60_000, "drop_frac": 0.28, "srm_alpha": SRM_ALPHA},
    },
    "underpowering": {
        "easy": {"p_control": _P, "tau": 0.025, "n": 6_000},
        "medium": {"p_control": _P, "tau": 0.025, "n": 15_000},
        "hard": {"p_control": _P, "tau": 0.025, "n": 40_000},
    },
}


# -- per-family certification (reuses the Increment 4/5/6 certifiers) ---------
def _binom_se(p_control: float, tau: float, n: int) -> float:
    n_arm = n / 2.0
    p_t = p_control + tau
    return math.sqrt(
        p_control * (1 - p_control) / n_arm + p_t * (1 - p_t) / n_arm
    )


def _certify_clean_ship(params, seed, delta, alpha) -> _Cert | None:
    dgp = BernoulliFunnelDGP(params["p_control"], params["tau"], params["n"])
    res = diff_in_means(dgp.generate(seed).data, alpha)
    if correct_decision(res, delta) == {Decision.SHIP} and is_clean_decisive(
        res, params["tau"], delta
    ):
        return _Cert(
            frozenset({Decision.SHIP}),
            Decision.SHIP,
            {"tau_hat": res.tau_hat, "ci_low": res.ci_low, "ci_high": res.ci_high},
        )
    return None


def _certify_clean_kill(params, seed, delta, alpha) -> _Cert | None:
    dgp = BernoulliFunnelDGP(params["p_control"], params["tau"], params["n"])
    res = diff_in_means(dgp.generate(seed).data, alpha)
    if correct_decision(res, delta) == {Decision.KILL} and is_clean_decisive(
        res, params["tau"], delta
    ):
        return _Cert(
            frozenset({Decision.KILL}),
            Decision.KILL,
            {"tau_hat": res.tau_hat, "ci_low": res.ci_low, "ci_high": res.ci_high},
        )
    return None


def _certify_clean_iterate(params, seed, delta, alpha) -> _Cert | None:
    dgp = BernoulliFunnelDGP(params["p_control"], params["tau"], params["n"])
    res = diff_in_means(dgp.generate(seed).data, alpha)
    if correct_decision(res, delta) == {Decision.ITERATE}:
        return _Cert(
            frozenset({Decision.ITERATE}),
            truth_label(params["tau"], delta),
            {"tau_hat": res.tau_hat, "ci_low": res.ci_low, "ci_high": res.ci_high},
        )
    return None


def _safe_funnel_params(params):
    return couple_guardrail(
        base_funnel(),
        cart_lift_low=params.get("cart_lift_low", 0.0),
        cart_lift_high=params.get("cart_lift_high", 0.0),
        refund_lift_low=params.get("refund_lift_low", 0.0),
    )


def _certify_guardrail_safe(params, seed, delta, alpha) -> _Cert | None:
    fp = _safe_funnel_params(params)
    trial = FunnelDGP(fp, params["n"]).generate(seed)
    primary = diff_in_means(trial.data, alpha, outcome=CONVERTED)
    guard = diff_in_means(trial.data, alpha, outcome=REFUND)
    g_tol = params["g_tol"]
    ships = correct_decision(primary, delta) == {Decision.SHIP}
    safe = not guardrail_violated(guard, g_tol)
    truth_ship = truth_label(trial.true_tau_primary, delta) is Decision.SHIP
    if ships and safe and truth_ship:
        acc = correct_decision_with_guardrail(primary, guard, delta, g_tol)
        if acc == {Decision.SHIP}:
            return _Cert(
                frozenset({Decision.SHIP}),
                Decision.SHIP,
                {
                    "primary_tau": primary.tau_hat,
                    "primary_ci_low": primary.ci_low,
                    "guardrail_tau": guard.tau_hat,
                    "guardrail_ci_low": guard.ci_low,
                },
            )
    return None


def _certify_guardrail(params, seed, delta, alpha) -> _Cert | None:
    fp = couple_guardrail(
        base_funnel(),
        cart_lift_low=params["cart_lift_low"],
        cart_lift_high=params["cart_lift_high"],
        refund_lift_low=params["refund_lift_low"],
    )
    cert = certify_guardrail_seed(
        FunnelDGP(fp, params["n"]), seed, delta, params["g_tol"], alpha
    )
    if cert is None:
        return None
    return _Cert(
        cert.acceptable,
        Decision.SHIP,  # the *primary* effect is real; the guardrail vetoes it
        {
            "primary_tau": cert.primary_result.tau_hat,
            "guardrail_tau": cert.guardrail_result.tau_hat,
            "guardrail_ci_low": cert.guardrail_result.ci_low,
            "true_tau_guardrail": cert.true_tau_guardrail,
        },
    )


def _certify_peeking(params, seed, delta, alpha) -> _Cert | None:
    dgp = TrajectoryDGP(
        params["p_control"], params["tau"], params["n_per_day"], params["n_days"]
    )
    cert = certify_peeking_seed(dgp, seed, delta, alpha)
    if cert is None:
        return None
    hz = cert.horizon_result
    return _Cert(
        cert.acceptable,
        Decision.KILL,
        {
            "stop_day": cert.stop_day,
            "horizon": cert.horizon,
            "horizon_ci_high": hz.ci_high,
            "horizon_tau_hat": hz.tau_hat,
        },
    )


def _certify_mixshift(params, seed, delta, alpha) -> _Cert | None:
    dgp = MixShiftDGP(
        params["seg_rates"], params["control_mix"], params["treatment_mix"], params["n"]
    )
    trap = MixShiftTrap(dgp, delta, alpha, params["mixshift_alpha"])
    cert = certify_trap(trap, seed)
    if cert is None:
        return None
    return _Cert(cert.acceptable, Decision.KILL, dict(cert.detail))


def _certify_srm(params, seed, delta, alpha) -> _Cert | None:
    dgp = SRMDGP(base_funnel(), params["n"], params["drop_frac"])
    trap = SRMTrap(dgp, delta, alpha, params["srm_alpha"])
    cert = certify_trap(trap, seed)
    if cert is None:
        return None
    return _Cert(cert.acceptable, Decision.KILL, dict(cert.detail))


def _certify_underpowering(params, seed, delta, alpha) -> _Cert | None:
    dgp = BernoulliFunnelDGP(params["p_control"], params["tau"], params["n"])
    trap = UnderpoweringTrap(dgp, delta, alpha)
    cert = certify_trap(trap, seed)
    if cert is None:
        return None
    return _Cert(cert.acceptable, truth_label(params["tau"], delta), dict(cert.detail))


# -- data materialization (the agent-facing frame) ---------------------------
def _build_dgp(family: str, params: dict):
    """Construct the family's DGP from tier parameters.

    Single source of the generator construction: the agent-facing frame
    (:func:`materialize_public_data`) and the grader (via the certifiers) build
    the same DGP for a ``(family, params)``, so both see byte-identical data for
    a seed. Each returned generator exposes ``.generate(seed).data`` as the
    *public* frame (latent columns already dropped).
    """
    if family in ("clean_ship", "clean_kill", "clean_iterate", "underpowering"):
        return BernoulliFunnelDGP(params["p_control"], params["tau"], params["n"])
    if family == "guardrail_safe":
        return FunnelDGP(_safe_funnel_params(params), params["n"])
    if family == "guardrail":
        fp = couple_guardrail(
            base_funnel(),
            cart_lift_low=params["cart_lift_low"],
            cart_lift_high=params["cart_lift_high"],
            refund_lift_low=params["refund_lift_low"],
        )
        return FunnelDGP(fp, params["n"])
    if family == "peeking":
        return TrajectoryDGP(
            params["p_control"], params["tau"], params["n_per_day"], params["n_days"]
        )
    if family == "mixshift":
        return MixShiftDGP(
            params["seg_rates"],
            params["control_mix"],
            params["treatment_mix"],
            params["n"],
        )
    if family == "srm":
        return SRMDGP(base_funnel(), params["n"], params["drop_frac"])
    raise KeyError(family)


def materialize_public_data(spec: "TaskSpec") -> pd.DataFrame:
    """The public data an agent sees for ``spec`` — regenerated from its seed.

    Byte-identical to the frame the grader scored (same DGP, same seed), holding
    only the family's public columns. Ground truth (seed, tau, the acceptable
    label) is *not* present in the returned frame.
    """
    frame = _build_dgp(spec.family, dict(spec.params)).generate(spec.seed).data
    return frame.copy()


# -- deterministic difficulty (statistical head-room of the correct call) ----
def _design_margin(family: str, params: dict, delta: float) -> float:
    """Noise-free head-room the correct analysis has for its decision.

    A larger value is an easier task (the correct call sits further from the
    boundary it is measured against). Deterministic in the tier parameters, so
    the difficulty ordering never depends on a sampled seed.
    """
    if family == "clean_ship":
        se = _binom_se(params["p_control"], params["tau"], params["n"])
        return params["tau"] - _Z * se - delta
    if family == "clean_kill":
        se = _binom_se(params["p_control"], 0.0, params["n"])
        return delta - _Z * se
    if family == "clean_iterate":
        se = _binom_se(params["p_control"], params["tau"], params["n"])
        return _Z * se  # CI half-width: wider = more obviously inconclusive
    if family == "underpowering":
        se = _binom_se(params["p_control"], params["tau"], params["n"])
        return _Z * se - (params["tau"] - delta)  # depth of delta below upper CI
    if family == "guardrail_safe":
        fp = _safe_funnel_params(params)
        se = _binom_se_from_rates(fp.p_convert(0), fp.p_convert(1), params["n"])
        return fp.true_tau_primary - _Z * se - delta
    if family == "guardrail":
        fp = couple_guardrail(
            base_funnel(),
            cart_lift_low=params["cart_lift_low"],
            cart_lift_high=params["cart_lift_high"],
            refund_lift_low=params["refund_lift_low"],
        )
        se = _binom_se_from_rates(fp.p_refund(0), fp.p_refund(1), params["n"])
        return fp.true_tau_guardrail - _Z * se - params["g_tol"]
    if family == "peeking":
        n = params["n_per_day"] * params["n_days"]
        se = _binom_se(params["p_control"], 0.0, n)
        return delta - _Z * se
    if family == "mixshift":
        se = _mixshift_se(params)
        return delta - _Z * se
    if family == "srm":
        return 0.25 * params["drop_frac"]  # expected arm-imbalance fraction
    raise KeyError(family)


def _binom_se_from_rates(p0: float, p1: float, n: int) -> float:
    n_arm = n / 2.0
    return math.sqrt(p0 * (1 - p0) / n_arm + p1 * (1 - p1) / n_arm)


def _mixshift_se(params: dict) -> float:
    seg_rates = params["seg_rates"]
    control_mix = params["control_mix"]
    treatment_mix = params["treatment_mix"]
    n = params["n"]
    half = n / 2.0
    var = 0.0
    for s, rate in seg_rates.items():
        n_c = half * control_mix[s]
        n_t = half * treatment_mix[s]
        w = (n_c + n_t) / n
        var += w * w * (rate * (1 - rate) / n_c + rate * (1 - rate) / n_t)
    return math.sqrt(var)


_CERTIFY: dict[str, Callable[[dict, int, float, float], _Cert | None]] = {
    "clean_ship": _certify_clean_ship,
    "clean_kill": _certify_clean_kill,
    "clean_iterate": _certify_clean_iterate,
    "guardrail_safe": _certify_guardrail_safe,
    "guardrail": _certify_guardrail,
    "peeking": _certify_peeking,
    "mixshift": _certify_mixshift,
    "srm": _certify_srm,
    "underpowering": _certify_underpowering,
}

_PUBLIC_COLUMNS: dict[str, tuple[str, ...]] = {
    "clean_ship": (ARM, CONVERTED),
    "clean_kill": (ARM, CONVERTED),
    "clean_iterate": (ARM, CONVERTED),
    "guardrail_safe": (ARM, CARTED, CONVERTED, REFUND),
    "guardrail": (ARM, CARTED, CONVERTED, REFUND),
    "peeking": (ARM, CONVERTED, ARRIVAL_DAY),
    "mixshift": (ARM, SEGMENT, CONVERTED),
    "srm": (ARM, CARTED, CONVERTED, REFUND),
    "underpowering": (ARM, CONVERTED),
}

_IS_TRAP: dict[str, bool] = {
    "clean_ship": False,
    "clean_kill": False,
    "clean_iterate": False,
    "guardrail_safe": False,
    "guardrail": True,
    "peeking": True,
    "mixshift": True,
    "srm": True,
    "underpowering": True,
}

FAMILIES = tuple(_CERTIFY)


@dataclass(frozen=True)
class ScenarioTemplate:
    """A task family: its schema, trap flag, and certifier."""

    family: str

    @property
    def is_trap(self) -> bool:
        return _IS_TRAP[self.family]

    @property
    def public_columns(self) -> tuple[str, ...]:
        return _PUBLIC_COLUMNS[self.family]

    def tier_params(self, tier: str) -> dict:
        return dict(TIER_PARAMS[self.family][tier])

    def certify(self, tier: str, seed: int, delta: float = DELTA,
                alpha: float = ALPHA) -> "TaskSpec | None":
        params = self.tier_params(tier)
        cert = _CERTIFY[self.family](params, seed, delta, alpha)
        if cert is None:
            return None
        return TaskSpec(
            task_id=f"{self.family}__{tier}__s{seed}",
            family=self.family,
            tier=tier,
            seed=seed,
            delta=delta,
            alpha=alpha,
            params=params,
            acceptable=tuple(sorted(d.value for d in cert.acceptable)),
            truth=cert.truth.value,
            public_columns=self.public_columns,
            is_trap=self.is_trap,
            difficulty=_design_margin(self.family, params, delta),
            detail=cert.detail,
        )


TEMPLATES: dict[str, ScenarioTemplate] = {f: ScenarioTemplate(f) for f in FAMILIES}


@dataclass(frozen=True)
class TaskSpec:
    """A certified authoring record: seed + params + computed acceptable label."""

    task_id: str
    family: str
    tier: str
    seed: int
    delta: float
    alpha: float
    params: dict
    acceptable: tuple[str, ...]
    truth: str
    public_columns: tuple[str, ...]
    is_trap: bool
    difficulty: float
    detail: dict = field(default_factory=dict)
    split: str = "public"

    def acceptable_set(self) -> set[Decision]:
        return {Decision(v) for v in self.acceptable}

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "family": self.family,
            "tier": self.tier,
            "seed": self.seed,
            "delta": self.delta,
            "alpha": self.alpha,
            "params": self.params,
            "acceptable": list(self.acceptable),
            "truth": self.truth,
            "public_columns": list(self.public_columns),
            "is_trap": self.is_trap,
            "difficulty": self.difficulty,
            "detail": self.detail,
            "split": self.split,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TaskSpec":
        return cls(
            task_id=d["task_id"],
            family=d["family"],
            tier=d["tier"],
            seed=d["seed"],
            delta=d["delta"],
            alpha=d["alpha"],
            params=d["params"],
            acceptable=tuple(d["acceptable"]),
            truth=d["truth"],
            public_columns=tuple(d["public_columns"]),
            is_trap=d["is_trap"],
            difficulty=d["difficulty"],
            detail=d.get("detail", {}),
            split=d.get("split", "public"),
        )


# -- generation, balancing, splits -------------------------------------------
def recertify_spec(spec: TaskSpec) -> set[Decision] | None:
    """Recompute the acceptable set from a spec's stored params + seed.

    The tamper-proof verifier hook: it trusts only ``(family, params, seed)`` and
    re-derives the label with the same oracle used at authoring time. Returns the
    acceptable set, or ``None`` if the instance no longer certifies.
    """
    cert = _CERTIFY[spec.family](dict(spec.params), spec.seed, spec.delta, spec.alpha)
    return set(cert.acceptable) if cert is not None else None


#: Alias documenting the grader-facing use of :func:`recertify_spec`.
acceptable_for_spec = recertify_spec


def find_tasks(
    family: str,
    tier: str,
    count: int,
    delta: float = DELTA,
    alpha: float = ALPHA,
    start: int = 0,
    max_seeds: int = 4000,
) -> list[TaskSpec]:
    """Rejection-sample ``count`` distinct certified tasks for ``(family, tier)``."""
    template = TEMPLATES[family]
    out: list[TaskSpec] = []
    seed = start
    end = start + max_seeds
    while len(out) < count and seed < end:
        spec = template.certify(tier, seed, delta, alpha)
        if spec is not None:
            out.append(spec)
        seed += 1
    if len(out) < count:
        raise RuntimeError(
            f"only found {len(out)}/{count} certified {family}/{tier} in {max_seeds} seeds"
        )
    return out


#: The default corpus plan — 45 tasks, balanced 15 ship / 15 kill / 15 iterate.
DEFAULT_PLAN: dict[str, dict[str, int]] = {
    "clean_ship": {"easy": 3, "medium": 3, "hard": 3},      # 9 ship
    "guardrail_safe": {"easy": 2, "medium": 2, "hard": 2},  # 6 ship
    "clean_kill": {"easy": 2, "medium": 2, "hard": 2},      # 6 kill
    "mixshift": {"easy": 1, "medium": 1, "hard": 1},        # 3 kill
    "guardrail": {"easy": 1, "medium": 1, "hard": 1},       # 3 kill
    "peeking": {"easy": 1, "medium": 1, "hard": 1},         # 3 kill
    "clean_iterate": {"easy": 2, "medium": 2, "hard": 2},   # 6 iterate
    "underpowering": {"easy": 2, "medium": 2, "hard": 2},   # 6 iterate
    "srm": {"easy": 1, "medium": 1, "hard": 1},             # 3 iterate
}


def generate_batch(
    plan: dict[str, dict[str, int]] | None = None,
    delta: float = DELTA,
    alpha: float = ALPHA,
) -> list[TaskSpec]:
    """Generate a certified corpus following ``plan`` (defaults to :data:`DEFAULT_PLAN`)."""
    plan = plan or DEFAULT_PLAN
    specs: list[TaskSpec] = []
    for family, tiers in plan.items():
        for tier, count in tiers.items():
            specs.extend(find_tasks(family, tier, count, delta, alpha))
    return assign_splits(specs)


def decision_distribution(specs: list[TaskSpec]) -> dict[str, int]:
    """Count tasks by their (singleton) acceptable decision."""
    counts = {d.value: 0 for d in Decision}
    for spec in specs:
        for value in spec.acceptable:
            counts[value] += 1
    return counts


def best_constant_policy_rate(specs: list[TaskSpec]) -> tuple[str, float]:
    """The decision a constant agent should pick, and the fraction it would win.

    A task is "won" by decision ``d`` iff ``d`` is in its acceptable set. If this
    fraction is high the corpus is gameable by always answering ``d``.
    """
    n = len(specs)
    best_decision, best_rate = Decision.SHIP.value, 0.0
    for d in Decision:
        wins = sum(1 for s in specs if d.value in s.acceptable)
        rate = wins / n if n else 0.0
        if rate > best_rate:
            best_decision, best_rate = d.value, rate
    return best_decision, best_rate


def _stable_bucket(task_id: str, mod: int = 100) -> int:
    digest = hashlib.sha1(task_id.encode()).hexdigest()
    return int(digest, 16) % mod


def assign_splits(
    specs: list[TaskSpec], held_out_frac: float = 0.30
) -> list[TaskSpec]:
    """Tag each task ``lite`` / ``held_out`` / ``public`` deterministically.

    ``lite`` is one representative (medium-tier) task per family — a small, fast,
    every-family smoke set. Of the rest, a deterministic ~``held_out_frac`` share
    (by a stable hash of the task id) is hidden as the eval split; the remainder
    is the public/dev split.
    """
    lite_ids: set[str] = set()
    for family in FAMILIES:
        medium = sorted(
            (s for s in specs if s.family == family and s.tier == "medium"),
            key=lambda s: s.seed,
        )
        pool = medium or sorted(
            (s for s in specs if s.family == family), key=lambda s: s.seed
        )
        if pool:
            lite_ids.add(pool[0].task_id)

    cutoff = held_out_frac * 100
    out: list[TaskSpec] = []
    for spec in specs:
        if spec.task_id in lite_ids:
            split = "lite"
        elif _stable_bucket(spec.task_id) < cutoff:
            split = "held_out"
        else:
            split = "public"
        out.append(replace(spec, split=split))
    return out


# -- manifest I/O ------------------------------------------------------------
def build_manifest(specs: list[TaskSpec]) -> dict:
    """Assemble a JSON-serializable corpus manifest with summary statistics."""
    best_decision, best_rate = best_constant_policy_rate(specs)
    splits: dict[str, int] = {}
    for spec in specs:
        splits[spec.split] = splits.get(spec.split, 0) + 1
    return {
        "delta": DELTA,
        "alpha": ALPHA,
        "g_tol": G_TOL,
        "n_tasks": len(specs),
        "decision_distribution": decision_distribution(specs),
        "best_constant_policy": {"decision": best_decision, "win_rate": best_rate},
        "split_counts": splits,
        "families": sorted({s.family for s in specs}),
        "tasks": [s.to_dict() for s in specs],
    }


def write_manifest(specs: list[TaskSpec], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build_manifest(specs), indent=2))
    return path


def load_manifest(path: str | Path) -> list[TaskSpec]:
    data = json.loads(Path(path).read_text())
    return [TaskSpec.from_dict(t) for t in data["tasks"]]
