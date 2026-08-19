"""Sequential monitoring primitives — the running trajectory of the statistic.

Increment 4 turns the temporal substrate into something that *tests* analysts:
looked at day by day, the cumulative difference-in-means wanders, and under a
true null it will occasionally cross the naive significance boundary and then
regress. This module provides the running looks plus two monitoring rules:

- :func:`first_favorable_significant` at the naive per-look level ``alpha`` — the
  **peeking** rule (optional stopping), which inflates the false-positive rate,
- and the same rule at a Bonferroni-corrected level ``alpha / n_looks`` — a
  rigorous (union-bound) **valid** monitor that does not.

The contrast between the two is exactly what certifies the peeking trap.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from oce_bench.dgp import ARM, ARM_CONTROL, CONVERTED
from oce_bench.estimator import DiffInMeansResult, _result_from_counts
from oce_bench.trajectory import ARRIVAL_DAY


@dataclass(frozen=True)
class Look:
    """A cumulative analysis at one look day."""

    day: int
    result: DiffInMeansResult


def running_looks(
    data: pd.DataFrame, days: Iterable[int] | None = None, alpha: float = 0.05
) -> list[Look]:
    """Cumulative difference-in-means at each look day (``arrival_day <= day``).

    Driven by numpy prefix sums so a full trajectory's looks cost one pass, not
    one estimator call per day. Days on which either arm is still empty are
    skipped. ``days`` defaults to every day from 1 to the last arrival day;
    ``alpha`` sets the confidence level of each look's interval.
    """
    day_arr = data[ARRIVAL_DAY].to_numpy()
    arm = data[ARM].to_numpy()
    conv = data[CONVERTED].to_numpy()
    order = np.argsort(day_arr, kind="stable")
    day_arr, arm, conv = day_arr[order], arm[order], conv[order]

    is_c = arm == ARM_CONTROL
    cum_n_c = np.cumsum(is_c)
    cum_s_c = np.cumsum(conv * is_c)
    cum_n_t = np.arange(1, day_arr.size + 1) - cum_n_c  # total - control
    cum_s_t = np.cumsum(conv) - cum_s_c

    if days is None:
        days = range(1, int(day_arr[-1]) + 1)
    looks: list[Look] = []
    for d in days:
        idx = int(np.searchsorted(day_arr, d, side="right"))
        if idx == 0:
            continue
        n_c, n_t = int(cum_n_c[idx - 1]), int(cum_n_t[idx - 1])
        if n_c == 0 or n_t == 0:
            continue
        looks.append(
            Look(
                int(d),
                _result_from_counts(
                    n_c, int(cum_s_c[idx - 1]), n_t, int(cum_s_t[idx - 1]), alpha
                ),
            )
        )
    return looks


def first_favorable_significant(
    looks: Iterable[Look], alpha: float
) -> Look | None:
    """First look that is significant *and* favourable to treatment.

    "Favourable" means ``tau_hat > 0``; "significant" means the two-sided
    ``p_value < alpha``. Returned in look order, so it is the day an analyst
    using this boundary would first stop. ``None`` if no look qualifies.

    Called with ``alpha`` this is the naive peeking rule; called with
    ``alpha / n_looks`` it is a Bonferroni-valid sequential monitor.
    """
    for look in looks:
        r = look.result
        if r.tau_hat > 0.0 and r.p_value < alpha:
            return look
    return None
