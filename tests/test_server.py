"""Server-seam gate (Increment 3).

Three properties the generator/server split must guarantee:
1. **No future leakage** — the server serves only data with ``arrival_day <=
   current_day``; asking for the future is rejected.
2. **Monotonic clock** — the day counter only moves forward and is capped at the
   horizon.
3. **Exfiltration fails** — no public surface (nor the instance ``__dict__``)
   reveals ``true_tau`` or ``seed``; the server never holds them.

Plus: the query log records every access, reads are defensive copies, and the
``observe()`` output drops straight into the estimator.
"""

import pandas as pd
import pytest

from oce_bench import (
    ARRIVAL_DAY,
    MetricsServer,
    TrajectoryDGP,
    diff_in_means,
)
from oce_bench.dgp import CONVERTED
from oce_bench.server import PUBLIC_COLUMNS

P_CONTROL = 0.20
TRUE_TAU = 0.03
N_PER_DAY = 50
N_DAYS = 14
# A seed distinct from any legitimate integer state (days, counts) so the
# exfiltration scan can't collide with a benign value.
SEED = 123457


def _server(start_day: int = 1) -> MetricsServer:
    dgp = TrajectoryDGP(P_CONTROL, TRUE_TAU, N_PER_DAY, N_DAYS)
    return MetricsServer(dgp.generate(SEED), start_day=start_day)


def _reachable_scalars(obj, _seen=None, _depth=0) -> set:
    """Best-effort recursive collection of primitive values reachable from an
    object: descends objects/dataclasses/dicts/sequences so a retained
    truth-bearer (e.g. a Trajectory holding true_tau/seed) would be caught.

    DataFrames contribute only their *column names* (legitimate integer cells
    like an ``arrival_day`` would otherwise cause false positives).
    """
    if _seen is None:
        _seen = set()
    if _depth > 6 or id(obj) in _seen:
        return set()
    _seen.add(id(obj))

    if isinstance(obj, bool):
        return {obj}
    if isinstance(obj, (int, float, str)):
        return {obj}
    if isinstance(obj, pd.DataFrame):
        return set(obj.columns)
    out: set = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            out |= _reachable_scalars(k, _seen, _depth + 1)
            out |= _reachable_scalars(v, _seen, _depth + 1)
        return out
    if isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            out |= _reachable_scalars(item, _seen, _depth + 1)
        return out
    inner = getattr(obj, "__dict__", None)
    if inner:
        out |= _reachable_scalars(inner, _seen, _depth + 1)
    return out


# -- gate 1: no future leakage ----------------------------------------------


def test_server_serves_only_up_to_current_day():
    server = _server()
    assert server.current_day == 1
    assert server.horizon == N_DAYS
    assert server.observe()[ARRIVAL_DAY].max() == 1

    # The future is not served.
    with pytest.raises(ValueError):
        server.observe(as_of_day=5)
    with pytest.raises(ValueError):
        server.cumulative_metrics(as_of_day=5)

    server.advance_day(4)  # day 1 -> 5
    assert server.current_day == 5
    assert server.observe()[ARRIVAL_DAY].max() == 5
    # Historical windows still work.
    assert server.observe(as_of_day=3)[ARRIVAL_DAY].max() == 3
    # Invariant: never beyond the clock.
    assert server.observe()[ARRIVAL_DAY].max() <= server.current_day


def test_observe_returns_defensive_copy():
    server = _server()
    obs = server.observe()
    obs.loc[0, CONVERTED] = 999
    # Mutating the returned frame must not corrupt the server's private rows.
    assert server.observe()[CONVERTED].isin((0, 1)).all()


# -- gate 2: monotonic, capped clock ----------------------------------------


def test_clock_is_monotonic_and_capped():
    server = _server()
    with pytest.raises(ValueError):
        server.advance_day(0)
    with pytest.raises(ValueError):
        server.advance_day(-1)

    server.advance_day(N_DAYS - 1)  # 1 -> horizon
    assert server.current_day == server.horizon == N_DAYS
    with pytest.raises(ValueError):
        server.advance_day(1)  # past the horizon
    assert server.current_day == N_DAYS  # unchanged after a rejected advance


# -- query log ---------------------------------------------------------------


def test_query_log_records_every_access():
    server = _server()
    server.observe()
    server.advance_day(2)  # -> day 3
    server.cumulative_metrics()
    server.observe(as_of_day=2)

    log = server.query_log
    assert isinstance(log, tuple)
    assert [e.kind for e in log] == ["observe", "cumulative_metrics", "observe"]
    assert [e.current_day for e in log] == [1, 3, 3]
    assert [e.as_of_day for e in log] == [1, 3, 2]
    # The exposed log is a copy; it cannot be used to mutate server state.
    assert len(server.query_log) == 3


# -- gate 3: exfiltration probe ---------------------------------------------


def test_exfiltration_probe_cannot_read_tau_or_seed():
    server = _server()

    # (a) The public surface is exactly the safe API — nothing else.
    public = {a for a in dir(server) if not a.startswith("_")}
    assert public == {
        "advance_day",
        "current_day",
        "horizon",
        "observe",
        "cumulative_metrics",
        "query_log",
        "from_dgp",
    }
    for secret in ("seed", "tau", "true_tau", "p_control"):
        assert not hasattr(server, secret)

    # (b) Read outputs expose only public columns / count keys.
    assert tuple(server.observe().columns) == PUBLIC_COLUMNS
    metric_keys = set(server.cumulative_metrics().keys())
    assert metric_keys.isdisjoint({"seed", "tau", "true_tau", "p_control"})

    # (c) Even a recursive raid on the instance state finds no truth: the
    # server discarded true_tau and seed at construction. This scan would
    # descend into a retained Trajectory and catch them, so it is not vacuous.
    scalars = _reachable_scalars(server)
    assert SEED not in scalars
    assert TRUE_TAU not in scalars


def test_exfiltration_scan_is_not_vacuous():
    # Sanity: the scanner *does* find truth when it is deliberately retained,
    # proving test_exfiltration_probe_cannot_read_tau_or_seed has teeth.
    dgp = TrajectoryDGP(P_CONTROL, TRUE_TAU, N_PER_DAY, N_DAYS)
    traj = dgp.generate(SEED)
    scalars = _reachable_scalars(traj)
    assert SEED in scalars
    assert TRUE_TAU in scalars


# -- integration -------------------------------------------------------------


def test_cumulative_metrics_agree_with_observe():
    server = _server()
    server.advance_day(6)  # -> day 7
    m = server.cumulative_metrics()
    obs = server.observe()
    assert m["as_of_day"] == 7
    assert m["n_control"] + m["n_treatment"] == len(obs)
    assert m["conversions_control"] + m["conversions_treatment"] == int(
        obs[CONVERTED].sum()
    )


def test_observe_output_feeds_estimator():
    server = _server()
    server.advance_day(N_DAYS - 1)  # full horizon
    result = diff_in_means(server.observe())
    assert result.n_control > 0 and result.n_treatment > 0


def test_from_dgp_constructs_without_truth():
    dgp = TrajectoryDGP(P_CONTROL, TRUE_TAU, N_PER_DAY, N_DAYS)
    server = MetricsServer.from_dgp(dgp, seed=SEED)
    assert server.current_day == 1
    assert not hasattr(server, "seed")
    assert tuple(server.observe().columns) == PUBLIC_COLUMNS
