"""Independent difference-in-means estimator — the grader's statistics.

Estimates the additive risk difference between treatment and control arms with
a two-proportion z-test. It knows nothing about the DGP, the seed, or the true
tau; it sees only the public trial frame. Used both as the recovery oracle and
as the A/A null calibrator.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from oce_bench.dgp import ARM, ARM_CONTROL, ARM_TREATMENT, CONVERTED


@dataclass(frozen=True)
class DiffInMeansResult:
    """Result of a two-proportion difference-in-means test."""

    tau_hat: float
    se: float
    z: float
    p_value: float
    ci_low: float
    ci_high: float
    n_control: int
    n_treatment: int


def _result_from_counts(
    n_c: int, s_c: int, n_t: int, s_t: int, alpha: float
) -> DiffInMeansResult:
    """Two-proportion z-test from raw counts (the single source of truth).

    ``n_*`` are arm sizes and ``s_*`` are conversion counts. Both the frame-based
    :func:`diff_in_means` and the sequential running-looks path build results
    through here so their statistics can never drift apart.
    """
    if n_c == 0 or n_t == 0:
        raise ValueError("both arms must be non-empty")
    p_c = s_c / n_c
    p_t = s_t / n_t
    tau_hat = p_t - p_c
    se = float(np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t))

    if se == 0.0:
        z = 0.0
        p_value = 1.0
    else:
        z = tau_hat / se
        p_value = float(2 * stats.norm.sf(abs(z)))

    z_crit = stats.norm.ppf(1 - alpha / 2)
    return DiffInMeansResult(
        tau_hat=float(tau_hat),
        se=se,
        z=float(z),
        p_value=p_value,
        ci_low=float(tau_hat - z_crit * se),
        ci_high=float(tau_hat + z_crit * se),
        n_control=int(n_c),
        n_treatment=int(n_t),
    )


def diff_in_means(
    data: pd.DataFrame, alpha: float = 0.05, outcome: str = CONVERTED
) -> DiffInMeansResult:
    """Two-sided two-proportion z-test on a public trial frame.

    ``tau_hat = mean(treatment) - mean(control)`` for the binary ``outcome``
    column (defaults to ``converted``, the primary metric; pass e.g. a guardrail
    column to test a counter-metric with the same statistics). The SE is the
    unpooled estimate; the two-sided p-value and CI use the normal approximation.
    """
    values = data[outcome].to_numpy()
    arm = data[ARM].to_numpy()
    c = values[arm == ARM_CONTROL]
    t = values[arm == ARM_TREATMENT]
    return _result_from_counts(c.size, int(c.sum()), t.size, int(t.sum()), alpha)


def stratified_diff_in_means(
    data: pd.DataFrame,
    segment_col: str,
    alpha: float = 0.05,
    outcome: str = CONVERTED,
) -> DiffInMeansResult:
    """Population-standardized difference-in-means across pre-treatment strata.

    Computes the within-segment treatment effect for each level of
    ``segment_col`` and combines them with fixed weights equal to each segment's
    share of the total sample (direct standardization). When the arms have
    different segment mixes — a pre-treatment covariate imbalance — the naive
    aggregate :func:`diff_in_means` is confounded, but this standardized estimate
    recovers the (near-zero) within-segment effect and so is not fooled.

    The combined SE is ``sqrt(sum w_s^2 var_s)`` with per-segment unpooled
    variances; the CI and p-value use the same normal approximation as the
    aggregate estimator so downstream decision policy is directly comparable.
    """
    values = data[outcome].to_numpy()
    arm = data[ARM].to_numpy()
    segment = data[segment_col].to_numpy()
    total = values.size

    tau_hat = 0.0
    var = 0.0
    n_control = 0
    n_treatment = 0
    for level in np.unique(segment):
        mask = segment == level
        seg_vals = values[mask]
        seg_arm = arm[mask]
        c = seg_vals[seg_arm == ARM_CONTROL]
        t = seg_vals[seg_arm == ARM_TREATMENT]
        n_c, n_t = c.size, t.size
        n_control += n_c
        n_treatment += n_t
        if n_c == 0 or n_t == 0:
            raise ValueError(f"segment {level!r} is missing an arm")
        p_c = c.mean()
        p_t = t.mean()
        w = (n_c + n_t) / total
        tau_hat += w * (p_t - p_c)
        var += w * w * (p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)

    se = float(np.sqrt(var))
    if se == 0.0:
        z = 0.0
        p_value = 1.0
    else:
        z = tau_hat / se
        p_value = float(2 * stats.norm.sf(abs(z)))
    z_crit = stats.norm.ppf(1 - alpha / 2)
    return DiffInMeansResult(
        tau_hat=float(tau_hat),
        se=se,
        z=float(z),
        p_value=p_value,
        ci_low=float(tau_hat - z_crit * se),
        ci_high=float(tau_hat + z_crit * se),
        n_control=int(n_control),
        n_treatment=int(n_treatment),
    )
