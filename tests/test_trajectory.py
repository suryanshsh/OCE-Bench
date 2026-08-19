"""Trajectory DGP gate: honest temporal substrate + determinism.

The temporal generator must (1) produce identical bytes for the same seed and
(2) stay honest — cumulative estimates recover the known tau at the horizon, so
A/A still calibrates day by day (the misleading trajectories arrive later as
certified traps, not here).
"""

import numpy as np

from oce_bench import ARRIVAL_DAY, TrajectoryDGP, diff_in_means
from oce_bench.dgp import ARM, CONVERTED

P_CONTROL = 0.20
TRUE_TAU = 0.03
N_PER_DAY = 200
N_DAYS = 14
N_TRAJ_SEEDS = 500


def _dgp() -> TrajectoryDGP:
    return TrajectoryDGP(
        p_control=P_CONTROL, tau=TRUE_TAU, n_per_day=N_PER_DAY, n_days=N_DAYS
    )


def test_determinism_same_seed_identical_bytes():
    dgp = _dgp()
    a = dgp.generate(123)
    b = dgp.generate(123)
    assert a.data.equals(b.data)
    assert a.data.to_csv(index=False) == b.data.to_csv(index=False)
    assert a.true_tau == b.true_tau
    # A different seed yields different bytes (the seed actually matters).
    assert dgp.generate(124).data.to_csv(index=False) != a.data.to_csv(index=False)


def test_cohort_structure():
    traj = _dgp().generate(0)
    data = traj.data
    assert list(data.columns) == [ARM, CONVERTED, ARRIVAL_DAY]
    assert traj.n == N_PER_DAY * N_DAYS == len(data)
    # Exactly n_per_day arrivals on each day, days 1..n_days ascending.
    counts = data[ARRIVAL_DAY].value_counts().sort_index()
    assert list(counts.index) == list(range(1, N_DAYS + 1))
    assert (counts == N_PER_DAY).all()
    assert data[ARRIVAL_DAY].is_monotonic_increasing


def test_cumulative_recovery_at_horizon():
    dgp = _dgp()
    tau_hats = np.empty(N_TRAJ_SEEDS)
    for s in range(N_TRAJ_SEEDS):
        # Full-horizon cumulative sample == the whole trajectory frame.
        tau_hats[s] = diff_in_means(dgp.generate(s).data).tau_hat
    mean_se = tau_hats.std(ddof=1) / np.sqrt(N_TRAJ_SEEDS)
    assert abs(tau_hats.mean() - TRUE_TAU) < 3 * mean_se
