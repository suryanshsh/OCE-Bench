"""Recovery gate: the grader recovers the known tau within sampling error.

Two independent checks:
1. The mean of ``tau_hat`` over many seeds is within a few SE of ``true_tau``.
2. The 95% CI covers ``true_tau`` ~95% of the time (calibrated coverage).
"""

import numpy as np

from oce_bench import BernoulliFunnelDGP, diff_in_means
from tests.conftest import (
    ALPHA,
    N_PER_TRIAL,
    N_RECOVERY_SEEDS,
    P_CONTROL,
    TRUE_TAU,
)


def test_recovers_known_tau_and_calibrated_coverage():
    dgp = BernoulliFunnelDGP(p_control=P_CONTROL, tau=TRUE_TAU, n=N_PER_TRIAL)
    tau_hats = np.empty(N_RECOVERY_SEEDS)
    covered = 0
    for s in range(N_RECOVERY_SEEDS):
        res = diff_in_means(dgp.generate(s).data, alpha=ALPHA)
        tau_hats[s] = res.tau_hat
        if res.ci_low <= TRUE_TAU <= res.ci_high:
            covered += 1

    # Mean estimate within ~3 SE of the mean of the sampling distribution.
    mean_se = tau_hats.std(ddof=1) / np.sqrt(N_RECOVERY_SEEDS)
    assert abs(tau_hats.mean() - TRUE_TAU) < 3 * mean_se

    # Coverage ~ 1 - alpha within ~3 binomial SE.
    coverage = covered / N_RECOVERY_SEEDS
    cov_se = np.sqrt(ALPHA * (1 - ALPHA) / N_RECOVERY_SEEDS)
    assert abs(coverage - (1 - ALPHA)) < 3 * cov_se


def test_determinism_same_seed_identical_bytes():
    dgp = BernoulliFunnelDGP(p_control=P_CONTROL, tau=TRUE_TAU, n=N_PER_TRIAL)
    a = dgp.generate(123).data
    b = dgp.generate(123).data
    assert a.equals(b)
