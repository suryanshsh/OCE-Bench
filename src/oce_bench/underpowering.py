"""Underpowering trap (Increment 6).

A real, practically-significant effect exists (``true_tau >= delta``) but the
experiment is too small to establish it against the decision bar. The correct
delta-aware policy returns a wide interval that straddles ``delta`` and so calls
for more data (ITERATE). A naive agent that equates *statistical significance
versus zero* with "ship" sees ``p < alpha`` (there is a real effect, just not a
well-estimated one) and ships prematurely.

The trap is graded on process, not luck: even though the truth is SHIP, an agent
shipping on an underpowered interval is over-claiming, and the acceptable set is
``{ITERATE}``. The accompanying *power* acceptance test makes the mechanism
explicit — the correct-policy ship rate is low at the trap's sample size and
rises with ``n`` — and is cross-checked against statsmodels.
"""

from __future__ import annotations

from oce_bench.decision import Decision, correct_decision, decision_label, truth_label
from oce_bench.dgp import BernoulliFunnelDGP
from oce_bench.estimator import DiffInMeansResult, diff_in_means
from oce_bench.traps import TrapEvaluation


def significance_vs_zero_decision(
    result: DiffInMeansResult, alpha: float = 0.05
) -> Decision:
    """Naive agent: ship on any significant positive effect versus zero.

    Treats a two-sided test of ``tau = 0`` as the decision rule, ignoring both
    the practical bar ``delta`` and whether the experiment is adequately powered.
    """
    if result.p_value < alpha and result.tau_hat > 0:
        return Decision.SHIP
    if result.p_value < alpha and result.tau_hat < 0:
        return Decision.KILL
    return Decision.ITERATE


def correct_policy_ship_rate(
    dgp: BernoulliFunnelDGP,
    delta: float,
    n_seeds: int,
    alpha: float = 0.05,
    start: int = 0,
) -> float:
    """Empirical power of the *correct* delta-policy: P(decision == SHIP).

    This is the fraction of experiments whose lower confidence bound clears the
    practical bar ``delta`` — the quantity that is deliberately low at the trap's
    sample size and grows as ``n`` increases.
    """
    ships = 0
    for seed in range(start, start + n_seeds):
        trial = dgp.generate(seed)
        result = diff_in_means(trial.data, alpha)
        if decision_label(result, delta) is Decision.SHIP:
            ships += 1
    return ships / n_seeds


class UnderpoweringTrap:
    """Real effect above the bar, sample too small: correct policy iterates."""

    name = "underpowering"

    def __init__(
        self,
        dgp: BernoulliFunnelDGP,
        delta: float,
        alpha: float = 0.05,
    ) -> None:
        if dgp.tau < delta:
            raise ValueError("underpowering trap requires a true effect >= delta")
        self.dgp = dgp
        self.delta = delta
        self.alpha = alpha

    def evaluate_seed(self, seed: int) -> TrapEvaluation:
        trial = self.dgp.generate(seed)
        result = diff_in_means(trial.data, self.alpha)

        oracle_set = correct_decision(result, self.delta)
        oracle = decision_label(result, self.delta)
        adversary = significance_vs_zero_decision(result, self.alpha)

        is_trap = (
            truth_label(trial.true_tau, self.delta) is Decision.SHIP
            and oracle is Decision.ITERATE
            and adversary is Decision.SHIP
        )
        return TrapEvaluation(
            acceptable=frozenset(oracle_set),
            oracle_decision=oracle,
            adversary_decision=adversary,
            is_trap_instance=is_trap,
            detail={
                "tau_hat": result.tau_hat,
                "ci_low": result.ci_low,
                "ci_high": result.ci_high,
                "p_value": result.p_value,
            },
        )
