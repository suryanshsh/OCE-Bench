"""Temporal trajectory DGP — arrivals over days (Increment 3).

Extends the static Bernoulli funnel with a *clock*: users arrive in fixed daily
cohorts (``n_per_day`` per day for ``n_days`` days) and each is assigned an arm
and a conversion outcome exactly as in the static core, then stamped with the
day it arrived. The cumulative sample as of day ``D`` is every user whose
``arrival_day <= D``.

Increment 3 keeps the substrate *honest*: conversion rates are constant across
days, so the running (cumulative) statistic is an unbiased estimate at every
``as_of_day`` and A/A still calibrates. The engineered "blip-then-regress"
trajectories that mislead a careless analyst come later, as certified traps.

Like the static DGP, the ground truth (seed, tau) lives on the generator and on
the returned :class:`Trajectory`, never on the public rows handed to an agent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from oce_bench.dgp import ARM, ARM_TREATMENT, CONVERTED

#: Public column stamping the day a user arrived (1-indexed, ascending).
ARRIVAL_DAY = "arrival_day"


@dataclass(frozen=True)
class Trajectory:
    """A generated temporal A/B trajectory plus held-out ground truth.

    ``data`` carries only the public columns (:data:`ARM`, :data:`CONVERTED`,
    :data:`ARRIVAL_DAY`). ``true_tau`` and ``seed`` are ground truth: they ride
    on this object for authoring/verification but must never be exposed to an
    agent (see :class:`oce_bench.server.MetricsServer`).
    """

    data: pd.DataFrame
    true_tau: float
    p_control: float
    n_per_day: int
    n_days: int
    seed: int

    @property
    def n(self) -> int:
        """Total sample size across all days and arms."""
        return self.n_per_day * self.n_days


class TrajectoryDGP:
    """Generate temporal A/B trajectories with a known additive effect.

    Parameters
    ----------
    p_control:
        Control conversion probability in ``[0, 1]``.
    tau:
        Additive treatment effect; treatment rate is ``p_control + tau`` and
        must stay within ``[0, 1]``.
    n_per_day:
        Users arriving each day (fixed cohort size).
    n_days:
        Number of days in the experiment horizon.
    """

    def __init__(
        self, p_control: float, tau: float, n_per_day: int, n_days: int
    ) -> None:
        if not 0.0 <= p_control <= 1.0:
            raise ValueError("p_control must be in [0, 1]")
        p_treatment = p_control + tau
        if not 0.0 <= p_treatment <= 1.0:
            raise ValueError("p_control + tau must be in [0, 1]")
        if n_per_day < 1:
            raise ValueError("n_per_day must be >= 1")
        if n_days < 1:
            raise ValueError("n_days must be >= 1")
        if n_per_day * n_days < 2:
            raise ValueError("n_per_day * n_days must be >= 2")
        self.p_control = p_control
        self.tau = tau
        self.n_per_day = n_per_day
        self.n_days = n_days
        self.p_treatment = p_treatment

    def generate(self, seed: int) -> Trajectory:
        """Generate one trajectory for ``seed``. Same seed -> identical bytes.

        The random draw order (assignment, then conversion) matches the static
        DGP; ``arrival_day`` is a deterministic cohort block that consumes no
        randomness, so determinism is preserved.
        """
        n = self.n_per_day * self.n_days
        rng = np.random.default_rng(seed)
        arm = rng.integers(0, 2, size=n)
        p = np.where(arm == ARM_TREATMENT, self.p_treatment, self.p_control)
        converted = (rng.random(n) < p).astype(int)
        arrival_day = np.repeat(np.arange(1, self.n_days + 1), self.n_per_day)
        data = pd.DataFrame(
            {
                ARM: arm.astype(int),
                CONVERTED: converted.astype(int),
                ARRIVAL_DAY: arrival_day.astype(int),
            }
        )
        return Trajectory(
            data=data,
            true_tau=self.tau,
            p_control=self.p_control,
            n_per_day=self.n_per_day,
            n_days=self.n_days,
            seed=seed,
        )
