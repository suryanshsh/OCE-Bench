"""A/A calibration gate — the honesty proof of the noise model.

Under tau = 0, the two-sided test should reject at rate ~= alpha. We run 10,000
seeds and require the realized false-positive rate within ~2 SE of alpha. If
this fails, the noise model is dishonest and nothing downstream is trustworthy.
"""

import numpy as np

from oce_bench import BernoulliFunnelDGP, diff_in_means
from tests.conftest import ALPHA, N_AA_SEEDS, N_PER_TRIAL, P_CONTROL


def test_aa_false_positive_rate_calibrates_at_alpha():
    dgp = BernoulliFunnelDGP(p_control=P_CONTROL, tau=0.0, n=N_PER_TRIAL)
    rejects = 0
    for s in range(N_AA_SEEDS):
        res = diff_in_means(dgp.generate(s).data, alpha=ALPHA)
        if res.p_value < ALPHA:
            rejects += 1

    fpr = rejects / N_AA_SEEDS
    se = np.sqrt(ALPHA * (1 - ALPHA) / N_AA_SEEDS)
    assert abs(fpr - ALPHA) < 2 * se, f"FPR={fpr:.4f} outside 2 SE of {ALPHA}"
