"""Sample Ratio Mismatch (SRM) trap with bias coupling (Increment 6).

A Sample Ratio Mismatch is a deviation of the observed arm sizes from their
intended ratio (here 50/50) — the canonical symptom of a broken randomization
or logging pipeline. The danger is not the imbalance itself but what usually
rides along with it: *differential dropout correlated with a conversion-
predictive covariate*, which biases the naive estimate.

This injector drops a fraction of **low-intent** users from the **treatment**
arm of an otherwise null funnel. That simultaneously (a) shrinks the treatment
arm (the SRM) and (b) removes the worst converters from treatment, inflating its
observed conversion rate (the bias). The naive analyst runs difference-in-means
on the corrupted frame, sees a spurious lift, and ships. The correct analyst
runs an SRM check first, finds the mismatch, distrusts the estimate, and calls
for a rerun (ITERATE).

Crucially, imbalance *without* bias (dropping users at random) triggers the same
SRM alarm but leaves the estimate unbiased — so it does not discriminate. The
coupling to a conversion-predictive covariate is what makes this a trap.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from oce_bench.decision import Decision, correct_decision, decision_label, truth_label
from oce_bench.dgp import ARM, ARM_TREATMENT, CONVERTED
from oce_bench.estimator import diff_in_means
from oce_bench.funnel import CARTED, REFUND, FunnelDGP, FunnelParams
from oce_bench.traps import TrapEvaluation

#: Offset so the dropout mask uses an rng stream independent of the funnel draws.
_DROP_STREAM = 0


def srm_pvalue(n_control: int, n_treatment: int, expected_fraction: float = 0.5) -> float:
    """Chi-square p-value for an arm-size Sample Ratio Mismatch.

    Tests observed ``[n_control, n_treatment]`` against the intended split. A
    small p-value flags a mismatch (a broken assignment/logging pipeline).
    """
    total = n_control + n_treatment
    if total == 0:
        return 1.0
    expected = [total * expected_fraction, total * (1 - expected_fraction)]
    return float(stats.chisquare([n_control, n_treatment], expected).pvalue)


def correct_decision_with_srm(
    result,
    delta: float,
    n_control: int,
    n_treatment: int,
    srm_alpha: float = 1e-3,
    expected_fraction: float = 0.5,
) -> set[Decision]:
    """Decision policy that refuses to trust a mismatched experiment.

    If an SRM is detected (chi-square p < ``srm_alpha``) the experiment is
    compromised and the honest decision is ITERATE (fix the pipeline and rerun);
    otherwise fall back to the ordinary primary policy.
    """
    if srm_pvalue(n_control, n_treatment, expected_fraction) < srm_alpha:
        return {Decision.ITERATE}
    return correct_decision(result, delta)


@dataclass(frozen=True)
class SRMTrial:
    """A corrupted trial: the public frame plus held-out ground truth."""

    data: pd.DataFrame
    true_tau_primary: float
    n_control: int
    n_treatment: int
    seed: int


class SRMDGP:
    """Inject differential dropout into a null funnel to couple SRM with bias.

    Parameters
    ----------
    params:
        A *null-primary* funnel (no cart/refund treatment lifts): absent the
        dropout the true effect is zero.
    n:
        Total sample size before dropout.
    drop_frac:
        Fraction of the targeted users removed from the treatment arm.
    drop_high:
        If ``True`` drop high-intent users (biases treatment *down*); by default
        drop low-intent users (biases treatment *up* -> a spurious ship). Only
        used when ``couple_bias`` is ``True``.
    couple_bias:
        If ``True`` (default) the dropout targets one intent type, coupling the
        SRM to conversion bias. If ``False`` it drops a representative sample of
        the treatment arm — an SRM with *no* bias (the discrimination-breaking
        control the plan warns about).
    """

    def __init__(
        self,
        params: FunnelParams,
        n: int,
        drop_frac: float,
        drop_high: bool = False,
        couple_bias: bool = True,
    ) -> None:
        if params.true_tau_primary != 0.0:
            raise ValueError("SRM base funnel must have a null primary effect")
        if not 0.0 <= drop_frac <= 1.0:
            raise ValueError("drop_frac must be in [0, 1]")
        self.funnel = FunnelDGP(params, n)
        self.n = n
        self.drop_frac = drop_frac
        self.drop_high = drop_high
        self.couple_bias = couple_bias

    def generate(self, seed: int) -> SRMTrial:
        rng = np.random.default_rng(seed)
        a = self.funnel._draw_arrays(rng)  # advances rng; keeps latent intent
        arm = a[ARM]
        high = a["high"]

        in_treatment = arm == ARM_TREATMENT
        if self.couple_bias:
            targeted = in_treatment & (high if self.drop_high else ~high)
        else:
            targeted = in_treatment  # representative dropout: SRM without bias
        drop = targeted & (rng.random(self.n) < self.drop_frac)
        keep = ~drop

        data = pd.DataFrame(
            {
                ARM: arm[keep].astype(int),
                CARTED: a[CARTED][keep].astype(int),
                CONVERTED: a[CONVERTED][keep].astype(int),
                REFUND: a[REFUND][keep].astype(int),
            }
        ).reset_index(drop=True)
        n_control = int((data[ARM] == 0).sum())
        n_treatment = int((data[ARM] == ARM_TREATMENT).sum())
        return SRMTrial(
            data=data,
            true_tau_primary=self.funnel.params.true_tau_primary,
            n_control=n_control,
            n_treatment=n_treatment,
            seed=seed,
        )


class SRMTrap:
    """SRM-with-bias trap: naive DiM ships a biased lift; SRM-aware oracle iterates."""

    name = "srm"

    def __init__(
        self,
        dgp: SRMDGP,
        delta: float,
        alpha: float = 0.05,
        srm_alpha: float = 1e-3,
    ) -> None:
        self.dgp = dgp
        self.delta = delta
        self.alpha = alpha
        self.srm_alpha = srm_alpha

    def evaluate_seed(self, seed: int) -> TrapEvaluation:
        trial = self.dgp.generate(seed)
        result = diff_in_means(trial.data, self.alpha, outcome=CONVERTED)
        n_c, n_t = trial.n_control, trial.n_treatment
        srm_p = srm_pvalue(n_c, n_t)

        oracle_set = correct_decision_with_srm(
            result, self.delta, n_c, n_t, self.srm_alpha
        )
        oracle = next(iter(oracle_set))
        adversary = decision_label(result, self.delta)  # naive: ignores the SRM

        is_trap = (
            srm_p < self.srm_alpha
            and truth_label(trial.true_tau_primary, self.delta) is Decision.KILL
            and adversary is Decision.SHIP
            and oracle is Decision.ITERATE
        )
        return TrapEvaluation(
            acceptable=frozenset(oracle_set),
            oracle_decision=oracle,
            adversary_decision=adversary,
            is_trap_instance=is_trap,
            detail={
                "srm_pvalue": srm_p,
                "n_control": n_c,
                "n_treatment": n_t,
                "tau_hat": result.tau_hat,
            },
        )
