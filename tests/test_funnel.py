"""Funnel recovery + A/A gate (Increment 5): the noise model stays honest.

The multi-stage funnel adds a correlated guardrail metric, so both acceptance
properties from Increment 0 must still hold — now for *each* metric:

1. **Recovery** — the difference-in-means estimator recovers the known primary
   and guardrail effects within sampling error, with calibrated CI coverage.
2. **A/A calibration** — under no treatment effect (the base funnel), the
   two-sided false-positive rate is ~alpha for the primary metric *and* for the
   guardrail metric.
"""

import numpy as np

from oce_bench import FunnelDGP, base_funnel, diff_in_means
from oce_bench.dgp import CONVERTED
from oce_bench.funnel import REFUND
from tests.conftest import ALPHA, guardrail_coupled_params

N_RECOVERY = 6_000  # sample size per trial for recovery
N_RECOVERY_SEEDS = 1_500
N_AA = 4_000  # sample size per trial for A/A
N_AA_SEEDS = 5_000


def test_recovers_primary_and_guardrail_effects():
    params = guardrail_coupled_params()
    dgp = FunnelDGP(params, n=N_RECOVERY)
    true_primary = params.true_tau_primary
    true_guard = params.true_tau_guardrail

    p_hat = np.empty(N_RECOVERY_SEEDS)
    g_hat = np.empty(N_RECOVERY_SEEDS)
    p_cov = g_cov = 0
    for s in range(N_RECOVERY_SEEDS):
        data = dgp.generate(s).data
        pr = diff_in_means(data, ALPHA, outcome=CONVERTED)
        gr = diff_in_means(data, ALPHA, outcome=REFUND)
        p_hat[s], g_hat[s] = pr.tau_hat, gr.tau_hat
        if pr.ci_low <= true_primary <= pr.ci_high:
            p_cov += 1
        if gr.ci_low <= true_guard <= gr.ci_high:
            g_cov += 1

    # Unbiased within ~3 SE of the mean of the sampling distribution.
    p_se = p_hat.std(ddof=1) / np.sqrt(N_RECOVERY_SEEDS)
    g_se = g_hat.std(ddof=1) / np.sqrt(N_RECOVERY_SEEDS)
    assert abs(p_hat.mean() - true_primary) < 3 * p_se
    assert abs(g_hat.mean() - true_guard) < 3 * g_se

    # Coverage ~ 1 - alpha within ~3 binomial SE for both metrics.
    cov_se = np.sqrt(ALPHA * (1 - ALPHA) / N_RECOVERY_SEEDS)
    assert abs(p_cov / N_RECOVERY_SEEDS - (1 - ALPHA)) < 3 * cov_se
    assert abs(g_cov / N_RECOVERY_SEEDS - (1 - ALPHA)) < 3 * cov_se


def test_aa_calibrates_for_both_metrics():
    # The base funnel carries no treatment effect: both metrics are null.
    dgp = FunnelDGP(base_funnel(), n=N_AA)
    p_rejects = g_rejects = 0
    for s in range(N_AA_SEEDS):
        data = dgp.generate(s).data
        if diff_in_means(data, ALPHA, outcome=CONVERTED).p_value < ALPHA:
            p_rejects += 1
        if diff_in_means(data, ALPHA, outcome=REFUND).p_value < ALPHA:
            g_rejects += 1

    se = np.sqrt(ALPHA * (1 - ALPHA) / N_AA_SEEDS)
    p_fpr = p_rejects / N_AA_SEEDS
    g_fpr = g_rejects / N_AA_SEEDS
    assert abs(p_fpr - ALPHA) < 3 * se, f"primary FPR={p_fpr:.4f}"
    assert abs(g_fpr - ALPHA) < 3 * se, f"guardrail FPR={g_fpr:.4f}"


def test_determinism_same_seed_identical_bytes():
    dgp = FunnelDGP(guardrail_coupled_params(), n=N_AA)
    assert dgp.generate(7).data.equals(dgp.generate(7).data)
