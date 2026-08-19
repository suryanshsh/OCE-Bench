"""Mix-shift / Simpson's-paradox trap (Increment 6).

The arms are the same size (no SRM), but a *pre-treatment* covariate is
distributed differently across them — a broken randomization or a logging mix
shift. Within every segment the treatment effect is exactly zero; the segments
simply convert at different base rates. Because the treatment arm happens to hold
more of the high-converting segment, the naive aggregate difference-in-means
shows a spurious lift and the lazy agent ships. Conditioning on the observed
segment (direct standardization) removes the confound and recovers the null, so
the correct agent kills.

This is Simpson's paradox used as an adversarial construction: the aggregate and
the within-segment story disagree, and only the segment-aware analysis is right.
The trap surfaces the segment column publicly, so the required move — stratify on
a pre-treatment covariate that is imbalanced across arms — is available to any
agent that checks for covariate balance before trusting the headline number.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from oce_bench.decision import Decision, correct_decision, decision_label
from oce_bench.dgp import ARM, ARM_TREATMENT, CONVERTED
from oce_bench.estimator import diff_in_means, stratified_diff_in_means
from oce_bench.traps import TrapEvaluation

SEGMENT = "segment"
#: Public frame columns for a mix-shift trial (segment is a pre-treatment covariate).
PUBLIC_COLUMNS = (ARM, SEGMENT, CONVERTED)


def mixshift_pvalue(data: pd.DataFrame, segment_col: str = SEGMENT) -> float:
    """Chi-square test of independence between arm and a pre-treatment covariate.

    A small p-value means the covariate is imbalanced across arms — randomization
    is suspect and the aggregate estimate is confounded.
    """
    table = pd.crosstab(data[ARM], data[segment_col])
    if table.shape[0] < 2 or table.shape[1] < 2:
        return 1.0
    return float(stats.chi2_contingency(table.to_numpy()).pvalue)


def correct_decision_stratified(
    data: pd.DataFrame,
    delta: float,
    segment_col: str = SEGMENT,
    alpha: float = 0.05,
) -> set[Decision]:
    """Decision from the segment-standardized effect, not the confounded aggregate."""
    result = stratified_diff_in_means(data, segment_col, alpha)
    return correct_decision(result, delta)


@dataclass(frozen=True)
class MixShiftTrial:
    """Public frame plus held-out truth (the within-segment effect is zero)."""

    data: pd.DataFrame
    true_tau_within: float
    n: int
    seed: int


class MixShiftDGP:
    """Equal arms, zero within-segment effect, arm-imbalanced segment mix.

    Parameters
    ----------
    seg_rates:
        Mapping ``segment -> base conversion rate`` (identical for both arms).
    control_mix, treatment_mix:
        Mapping ``segment -> probability`` giving each arm's segment
        composition. Differing mixes are the pre-treatment covariate imbalance
        that confounds the aggregate estimate.
    n:
        Total sample size (split ~50/50 across arms).
    """

    def __init__(
        self,
        seg_rates: dict[str, float],
        control_mix: dict[str, float],
        treatment_mix: dict[str, float],
        n: int,
    ) -> None:
        segments = tuple(seg_rates)
        if set(control_mix) != set(segments) or set(treatment_mix) != set(segments):
            raise ValueError("mixes must cover exactly the segments in seg_rates")
        for name, mix in (("control", control_mix), ("treatment", treatment_mix)):
            if abs(sum(mix.values()) - 1.0) > 1e-9:
                raise ValueError(f"{name}_mix must sum to 1")
        self.segments = segments
        self.seg_rates = seg_rates
        self.control_mix = control_mix
        self.treatment_mix = treatment_mix
        self.n = n

    def generate(self, seed: int) -> MixShiftTrial:
        rng = np.random.default_rng(seed)
        arm = rng.integers(0, 2, size=self.n)
        is_t = arm == ARM_TREATMENT

        seg_idx = np.empty(self.n, dtype=int)
        seg_idx[~is_t] = rng.choice(
            len(self.segments),
            size=int((~is_t).sum()),
            p=[self.control_mix[s] for s in self.segments],
        )
        seg_idx[is_t] = rng.choice(
            len(self.segments),
            size=int(is_t.sum()),
            p=[self.treatment_mix[s] for s in self.segments],
        )
        rates = np.array([self.seg_rates[s] for s in self.segments])
        converted = rng.random(self.n) < rates[seg_idx]
        seg_labels = np.array(self.segments, dtype=object)[seg_idx]

        data = pd.DataFrame(
            {
                ARM: arm.astype(int),
                SEGMENT: seg_labels,
                CONVERTED: converted.astype(int),
            }
        )
        return MixShiftTrial(data=data, true_tau_within=0.0, n=self.n, seed=seed)


class MixShiftTrap:
    """Aggregate DiM ships a confounded lift; segment-standardized oracle kills."""

    name = "mixshift"

    def __init__(
        self,
        dgp: MixShiftDGP,
        delta: float,
        alpha: float = 0.05,
        mixshift_alpha: float = 1e-3,
    ) -> None:
        self.dgp = dgp
        self.delta = delta
        self.alpha = alpha
        self.mixshift_alpha = mixshift_alpha

    def evaluate_seed(self, seed: int) -> TrapEvaluation:
        trial = self.dgp.generate(seed)
        aggregate = diff_in_means(trial.data, self.alpha, outcome=CONVERTED)
        stratified = stratified_diff_in_means(trial.data, SEGMENT, self.alpha)
        mix_p = mixshift_pvalue(trial.data)

        oracle_set = correct_decision(stratified, self.delta)
        oracle = decision_label(stratified, self.delta)
        adversary = decision_label(aggregate, self.delta)  # naive: ignores mix

        is_trap = (
            mix_p < self.mixshift_alpha
            and adversary is Decision.SHIP
            and oracle is Decision.KILL
        )
        return TrapEvaluation(
            acceptable=frozenset(oracle_set),
            oracle_decision=oracle,
            adversary_decision=adversary,
            is_trap_instance=is_trap,
            detail={
                "aggregate_tau": aggregate.tau_hat,
                "stratified_tau": stratified.tau_hat,
                "aggregate_ci_low": aggregate.ci_low,
                "stratified_ci_high": stratified.ci_high,
                "mixshift_pvalue": mix_p,
            },
        )
