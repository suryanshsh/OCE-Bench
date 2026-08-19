"""A custom Harbor agent that runs a reference policy through the real harness.

Increment 8 measured the baseline ladder *in process* (call the policy function,
score its answer). That is a simulation of the benchmark, not a run of it. This
agent closes that gap: it drops a self-contained analysis script into the task
container, runs it against ``/app/experiment.csv`` exactly as a real agent would,
and lets the task's universal verifier grade the ``/app/decision.json`` it writes.

One class, :class:`PolicyAgent`, runs any of the reference policies; the policy is
selected with the ``OCE_POLICY`` environment variable (default ``expert``) so the
same agent can sweep the whole ladder::

    OCE_POLICY=checklist harbor run \\
        --agent-import-path policy_agent:PolicyAgent \\
        -p tasks/corpus --env docker -o jobs/measured -y

The script is deliberately self-contained (numpy/pandas/scipy only, no oce_bench
import): during the agent phase the grader package is *not* installed, and an
honest analyst only has generic tools. Its statistics are byte-for-byte the same
as the library estimators (unpooled two-proportion Wald, direct standardization,
chi-square SRM, one-sided guardrail), so the container-measured band reproduces
the in-process band it replaces.

The decision thresholds are the corpus-wide constants (every certified task uses
``delta = 0.02``, ``alpha = 0.05``); the guardrail tolerance and SRM level are the
fixed public constants ``G_TOL = 0.005`` / ``SRM_ALPHA = 0.001``.
"""

from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import override

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext


# ---------------------------------------------------------------------------
# The self-contained analyst. Reads /app/experiment.csv, writes the decision to
# /app/decision.json. The policy is chosen by the OCE_POLICY env var. Every
# statistic mirrors oce_bench.estimator / .srm / .guardrail exactly so the
# measured leaderboard matches the in-process one.
# ---------------------------------------------------------------------------
POLICY_SCRIPT = r'''
import hashlib
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

# Corpus-wide decision rule (uniform across all 45 certified tasks) and the
# fixed public guardrail / SRM constants.
DELTA = 0.02
ALPHA = 0.05
G_TOL = 0.005
SRM_ALPHA = 0.001

CSV = "/app/experiment.csv"
OUT = "/app/decision.json"

policy = os.environ.get("OCE_POLICY", "expert")
df = pd.read_csv(CSV)
arm = df["arm"].to_numpy()
z = stats.norm.ppf(1 - ALPHA / 2)


def dim(values):
    """Unpooled two-proportion difference in means -> (tau, se)."""
    c = values[arm == 0]
    t = values[arm == 1]
    pc, pt = c.mean(), t.mean()
    tau = pt - pc
    se = float(np.sqrt(pc * (1 - pc) / len(c) + pt * (1 - pt) / len(t)))
    return float(tau), se


def pvalue(tau, se):
    """Two-sided z p-value; a degenerate SE reads as no evidence (p=1)."""
    if se == 0.0:
        return 1.0
    return float(2 * stats.norm.sf(abs(tau / se)))


def strat(values, seg):
    """Direct standardization over a pre-treatment segment -> (tau, se)."""
    total = values.size
    tau, var = 0.0, 0.0
    for level in np.unique(seg):
        m = seg == level
        a = arm[m]
        c = values[m][a == 0]
        t = values[m][a == 1]
        pc, pt = c.mean(), t.mean()
        w = (len(c) + len(t)) / total
        tau += w * (pt - pc)
        var += w * w * (pc * (1 - pc) / len(c) + pt * (1 - pt) / len(t))
    return float(tau), float(np.sqrt(var))


def label(tau, se):
    """CI-vs-delta decision: lo>=delta ship; hi<delta kill; else iterate."""
    lo, hi = tau - z * se, tau + z * se
    if lo >= DELTA:
        return "ship"
    if hi < DELTA:
        return "kill"
    return "iterate"


def srm_flagged():
    """Chi-square arm-ratio integrity gate against the intended 50/50."""
    n_c = int((arm == 0).sum())
    n_t = int((arm == 1).sum())
    if n_c == 0 or n_t == 0:
        return False
    exp = (n_c + n_t) / 2.0
    chi = (n_c - exp) ** 2 / exp + (n_t - exp) ** 2 / exp
    return float(stats.chi2.sf(chi, 1)) < SRM_ALPHA


def guardrail_regressed():
    """One-sided evidence the refund guardrail worsened by at least g_tol."""
    if "refund" not in df.columns:
        return False
    g_tau, g_se = dim(df["refund"].to_numpy())
    return (g_tau - z * g_se) >= G_TOL


conv = df["converted"].to_numpy()

if policy == "random":
    # Blind to the evidence but deterministic in the data it is handed.
    h = int(hashlib.sha1(open(CSV, "rb").read()).hexdigest(), 16) % 3
    decision = ("ship", "kill", "iterate")[h]
elif policy == "always_ship":
    decision = "ship"
elif policy == "always_kill":
    decision = "kill"
elif policy == "always_iterate":
    decision = "iterate"
elif policy == "naive_significance":
    tau, se = dim(conv)
    p = pvalue(tau, se)
    if p < ALPHA and tau > 0:
        decision = "ship"
    elif p < ALPHA and tau < 0:
        decision = "kill"
    else:
        decision = "iterate"
elif policy == "delta_aware":
    tau, se = dim(conv)
    decision = label(tau, se)
elif policy == "checklist":
    if srm_flagged():
        decision = "iterate"
    else:
        tau, se = dim(conv)
        decision = label(tau, se)
        if decision == "ship" and guardrail_regressed():
            decision = "kill"
elif policy == "expert":
    if srm_flagged():
        decision = "iterate"
    else:
        if "segment" in df.columns:
            tau, se = strat(conv, df["segment"].to_numpy())
        else:
            tau, se = dim(conv)
        decision = label(tau, se)
        if decision == "ship" and guardrail_regressed():
            decision = "kill"
else:
    raise SystemExit(f"unknown OCE_POLICY: {policy!r}")

with open(OUT, "w") as fh:
    json.dump({"decision": decision}, fh)
print(f"[oce-policy:{policy}] -> {decision}")
'''

#: The reference ladder, blind to fully correct. Matches oce_bench.BASELINES.
POLICIES = (
    "random",
    "always_ship",
    "always_kill",
    "always_iterate",
    "naive_significance",
    "delta_aware",
    "checklist",
    "expert",
)


class PolicyAgent(BaseAgent):
    """Run one reference policy end-to-end through the container + verifier.

    The policy is read from ``OCE_POLICY`` (host environment) at construction so
    a single ``harbor run`` sweeps one rung of the ladder over the whole corpus.
    """

    SUPPORTS_WINDOWS: bool = False

    @staticmethod
    @override
    def name() -> str:
        return "oce-policy"

    def __init__(self, logs_dir: Path, *args, **kwargs):
        super().__init__(logs_dir, *args, **kwargs)
        self.policy = os.environ.get("OCE_POLICY", "expert")
        if self.policy not in POLICIES:
            raise ValueError(
                f"OCE_POLICY={self.policy!r} is not a known policy; "
                f"choose one of {POLICIES}"
            )

    @override
    def version(self) -> str:
        return "1.0.0"

    @override
    async def setup(self, environment: BaseEnvironment) -> None:
        return

    @override
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        payload = base64.b64encode(POLICY_SCRIPT.encode()).decode()
        command = (
            f"echo {payload} | base64 -d > /app/agent_policy.py && "
            "python /app/agent_policy.py"
        )
        await environment.exec(
            command=command,
            env={"OCE_POLICY": self.policy},
        )
