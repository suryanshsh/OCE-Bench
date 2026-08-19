"""Bernoulli funnel DGP — a thin, interpretable known-effect generator.

Single binary outcome, no time, equal-probability random assignment. The
control conversion rate is ``p_control`` and the treatment rate is
``p_control + tau`` (an *additive* treatment effect on the probability scale).
The realized risk difference ``tau`` is the ground truth the grader must
recover; it is held on the generator, never on the public trial frame.

The implementation is deliberately minimal so the noise model is honest and
auditable: conversions are independent Bernoulli draws, assignment is a fair
coin, everything is seeded through a single ``numpy`` ``Generator``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

#: Public columns of a trial frame. Ground truth (seed, tau, p_control) is
#: deliberately excluded so the estimator cannot peek.
ARM = "arm"
CONVERTED = "converted"
ARM_CONTROL = 0
ARM_TREATMENT = 1


@dataclass(frozen=True)
class Trial:
    """A generated A/B trial: the public frame plus held-out ground truth."""

    data: pd.DataFrame
    true_tau: float
    p_control: float
    n: int
    seed: int


class BernoulliFunnelDGP:
    """Generate A/B trials with a known additive risk difference.

    Parameters
    ----------
    p_control:
        Control conversion probability in ``[0, 1]``.
    tau:
        Additive treatment effect; treatment rate is ``p_control + tau`` and
        must stay within ``[0, 1]``.
    n:
        Total sample size across both arms.
    """

    def __init__(self, p_control: float, tau: float, n: int) -> None:
        if not 0.0 <= p_control <= 1.0:
            raise ValueError("p_control must be in [0, 1]")
        p_treatment = p_control + tau
        if not 0.0 <= p_treatment <= 1.0:
            raise ValueError("p_control + tau must be in [0, 1]")
        if n < 2:
            raise ValueError("n must be >= 2")
        self.p_control = p_control
        self.tau = tau
        self.n = n
        self.p_treatment = p_treatment

    def generate(self, seed: int) -> Trial:
        """Generate one trial for ``seed``. Same seed -> identical bytes."""
        rng = np.random.default_rng(seed)
        arm = rng.integers(0, 2, size=self.n)
        p = np.where(arm == ARM_TREATMENT, self.p_treatment, self.p_control)
        converted = (rng.random(self.n) < p).astype(int)
        data = pd.DataFrame({ARM: arm.astype(int), CONVERTED: converted})
        return Trial(
            data=data,
            true_tau=self.tau,
            p_control=self.p_control,
            n=self.n,
            seed=seed,
        )
