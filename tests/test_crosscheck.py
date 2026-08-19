"""Cross-check: our estimator agrees with an independent known-tau oracle.

The grader's statistics are reproduced independently by statsmodels (CI + test)
and validated against a closed-form binomial oracle, so the estimator is never
left unverified by its own DGP.
"""

import numpy as np
import pytest
from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    proportions_ztest,
)

from oce_bench import BernoulliFunnelDGP, diff_in_means
from oce_bench.dgp import ARM, ARM_CONTROL, ARM_TREATMENT, CONVERTED


def test_estimator_matches_statsmodels():
    # Independent reimplementation of the grader via statsmodels.
    dgp = BernoulliFunnelDGP(p_control=0.2, tau=0.04, n=40_000)
    df = dgp.generate(11).data
    res = diff_in_means(df)

    c = df.loc[df[ARM] == ARM_CONTROL, CONVERTED].to_numpy()
    t = df.loc[df[ARM] == ARM_TREATMENT, CONVERTED].to_numpy()
    count = np.array([t.sum(), c.sum()])
    nobs = np.array([t.size, c.size])

    # Unpooled Wald CI must match ours; p-values agree to 3 dp.
    lo, hi = confint_proportions_2indep(
        count[0], nobs[0], count[1], nobs[1], method="wald"
    )
    _, sm_p = proportions_ztest(count, nobs)
    assert res.ci_low == pytest.approx(lo, abs=1e-9)
    assert res.ci_high == pytest.approx(hi, abs=1e-9)
    assert res.p_value == pytest.approx(sm_p, abs=2e-3)


def test_closed_form_known_tau():
    # Closed-form oracle: large-n diff-in-means must land near the true tau.
    dgp = BernoulliFunnelDGP(p_control=0.2, tau=0.05, n=200_000)
    res = diff_in_means(dgp.generate(7).data)
    assert abs(res.tau_hat - 0.05) < 3 * res.se
    assert res.ci_low <= 0.05 <= res.ci_high
