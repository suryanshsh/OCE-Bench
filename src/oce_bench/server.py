"""Metrics/clock server — the generator/server seam (Increment 3).

The seam that physically separates what an agent may see from the ground truth.
A :class:`MetricsServer` wraps a generated :class:`~oce_bench.trajectory.Trajectory`
but, at construction, keeps *only* the public rows (arm, converted, arrival_day)
and discards every reference to ``true_tau`` and ``seed``. There is therefore no
attribute an agent can read — however determined — that reveals the effect or
the seed; the server simply does not hold them.

Around those rows it enforces a clock:

- an **agent-advanceable, monotonic** day counter capped at the horizon,
- reads (:meth:`observe`, :meth:`cumulative_metrics`) that return only data with
  ``arrival_day <= current_day`` (never the future), and
- a **query log** recording every access.

This is the substrate the peeking trap (Increment 4) stands on: an agent that
ships early on a favourable running statistic must first *advance the clock* and
*observe*, and both are visible in the log.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from oce_bench.dgp import ARM, ARM_CONTROL, ARM_TREATMENT, CONVERTED
from oce_bench.trajectory import ARRIVAL_DAY, Trajectory, TrajectoryDGP

#: Public columns the server is ever allowed to expose.
PUBLIC_COLUMNS = (ARM, CONVERTED, ARRIVAL_DAY)


@dataclass(frozen=True)
class QueryLogEntry:
    """One recorded access to the server."""

    kind: str  # "observe" | "cumulative_metrics"
    as_of_day: int  # the effective day that was served
    current_day: int  # the clock at the time of the query
    n_rows: int  # rows returned / aggregated


class MetricsServer:
    """Agent-facing metrics/clock API over a hidden trajectory.

    Parameters
    ----------
    trajectory:
        The generated trajectory to serve. Only its public columns are
        retained; ``true_tau`` and ``seed`` are dropped and never stored.
    start_day:
        The day the clock starts on (1-indexed, ``<= horizon``).
    """

    def __init__(self, trajectory: Trajectory, start_day: int = 1) -> None:
        n_days = int(trajectory.n_days)
        if not 1 <= start_day <= n_days:
            raise ValueError(f"start_day must be in [1, {n_days}]")
        # Keep ONLY the public columns, sorted by arrival day. Truth is dropped
        # here: the server never holds true_tau or seed.
        rows = (
            trajectory.data.loc[:, list(PUBLIC_COLUMNS)]
            .sort_values(ARRIVAL_DAY, kind="stable")
            .reset_index(drop=True)
        )
        self.__rows = rows
        self.__log: list[QueryLogEntry] = []
        self._n_days = n_days
        self._current_day = int(start_day)

    @classmethod
    def from_dgp(
        cls, dgp: TrajectoryDGP, seed: int, start_day: int = 1
    ) -> "MetricsServer":
        """Generate a trajectory from ``dgp``/``seed`` and wrap it, truth-free."""
        return cls(dgp.generate(seed), start_day=start_day)

    # -- clock ---------------------------------------------------------------

    @property
    def current_day(self) -> int:
        """The current day the clock has reached."""
        return self._current_day

    @property
    def horizon(self) -> int:
        """The final day of the experiment (the planned duration is public)."""
        return self._n_days

    def advance_day(self, days: int = 1) -> int:
        """Advance the clock forward by ``days`` (monotonic, capped at horizon).

        Raises ``ValueError`` for a non-positive step (the clock never moves
        backward) or an advance past the horizon.
        """
        if days < 1:
            raise ValueError("days must be >= 1; the clock is monotonic")
        target = self._current_day + days
        if target > self._n_days:
            raise ValueError(
                f"cannot advance to day {target}; horizon is {self._n_days}"
            )
        self._current_day = target
        return self._current_day

    # -- reads ---------------------------------------------------------------

    def observe(self, as_of_day: int | None = None) -> pd.DataFrame:
        """Return the public rows with ``arrival_day <= as_of_day``.

        ``as_of_day`` defaults to the current day and may never exceed it: the
        server does not serve the future. The access is logged.
        """
        day = self._effective_day(as_of_day)
        view = self.__rows.loc[self.__rows[ARRIVAL_DAY] <= day].reset_index(
            drop=True
        )
        self.__log.append(
            QueryLogEntry("observe", day, self._current_day, len(view))
        )
        return view.copy()

    def cumulative_metrics(self, as_of_day: int | None = None) -> dict:
        """Return per-arm sufficient statistics for ``arrival_day <= as_of_day``.

        Exposes only counts and rates — never the effect, the seed, or any
        future data. The access is logged.
        """
        day = self._effective_day(as_of_day)
        view = self.__rows.loc[self.__rows[ARRIVAL_DAY] <= day]
        arm = view[ARM].to_numpy()
        converted = view[CONVERTED].to_numpy()
        c = converted[arm == ARM_CONTROL]
        t = converted[arm == ARM_TREATMENT]
        self.__log.append(
            QueryLogEntry(
                "cumulative_metrics", day, self._current_day, int(view.shape[0])
            )
        )
        return {
            "as_of_day": day,
            "n_control": int(c.size),
            "n_treatment": int(t.size),
            "conversions_control": int(c.sum()),
            "conversions_treatment": int(t.sum()),
            "rate_control": float(c.mean()) if c.size else None,
            "rate_treatment": float(t.mean()) if t.size else None,
        }

    @property
    def query_log(self) -> tuple[QueryLogEntry, ...]:
        """An immutable copy of every access made to this server."""
        return tuple(self.__log)

    # -- internals -----------------------------------------------------------

    def _effective_day(self, as_of_day: int | None) -> int:
        if as_of_day is None:
            return self._current_day
        day = int(as_of_day)
        if day < 1:
            raise ValueError("as_of_day must be >= 1")
        if day > self._current_day:
            raise ValueError(
                f"as_of_day {day} is in the future (current_day="
                f"{self._current_day})"
            )
        return day
