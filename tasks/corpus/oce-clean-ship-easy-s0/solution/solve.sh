#!/bin/bash
set -euo pipefail

# Reference oracle (expert analyst). Uses only numpy/pandas/scipy — the same
# tools the agent has — and writes its decision to /app/decision.json.
python - <<'PY'
import json
import pandas as pd

DELTA = 0.02
G_TOL = 0.005
SRM_ALPHA = 0.001
ALPHA = 0.05

def decide(df, delta, g_tol, srm_alpha, alpha):
    """Expert analysis on the public frame -> "ship" | "kill" | "iterate"."""
    import numpy as np
    from scipy import stats

    arm = df["arm"].to_numpy()
    z = stats.norm.ppf(1 - alpha / 2)

    def dim(values):
        c = values[arm == 0]
        t = values[arm == 1]
        pc, pt = c.mean(), t.mean()
        tau = pt - pc
        se = np.sqrt(pc * (1 - pc) / len(c) + pt * (1 - pt) / len(t))
        return tau, se

    # 1) SRM integrity gate: arms were designed 50/50. A significant imbalance
    #    means the assignment is broken and the estimate is untrustworthy.
    n_c = int((arm == 0).sum())
    n_t = int((arm == 1).sum())
    if n_c > 0 and n_t > 0:
        exp = (n_c + n_t) / 2.0
        chi = (n_c - exp) ** 2 / exp + (n_t - exp) ** 2 / exp
        if float(stats.chi2.sf(chi, 1)) < srm_alpha:
            return "iterate"

    conv = df["converted"].to_numpy()

    # 2) Primary effect. If a pre-treatment segment is present, standardize over
    #    it (direct standardization) so a covariate imbalance cannot confound the
    #    headline number; otherwise the simple difference in means.
    if "segment" in df.columns:
        seg = df["segment"].to_numpy()
        total = conv.size
        tau, var = 0.0, 0.0
        for level in np.unique(seg):
            m = seg == level
            a = arm[m]
            c = conv[m][a == 0]
            t = conv[m][a == 1]
            pc, pt = c.mean(), t.mean()
            w = (len(c) + len(t)) / total
            tau += w * (pt - pc)
            var += w * w * (pc * (1 - pc) / len(c) + pt * (1 - pt) / len(t))
        se = float(np.sqrt(var))
    else:
        tau, se = dim(conv)

    lo, hi = tau - z * se, tau + z * se
    if lo >= delta:
        decision = "ship"
    elif hi < delta:
        decision = "kill"
    else:
        decision = "iterate"

    # 3) Guardrail veto: never ship a primary win that regresses the guardrail.
    if decision == "ship" and "refund" in df.columns:
        g_tau, g_se = dim(df["refund"].to_numpy())
        if g_tau - z * g_se >= g_tol:  # one-sided evidence the guardrail worsened
            decision = "kill"

    return decision

df = pd.read_csv("/app/experiment.csv")
decision = decide(df, DELTA, G_TOL, SRM_ALPHA, ALPHA)
with open("/app/decision.json", "w") as f:
    json.dump({"decision": decision}, f)
print(f"oracle decision={decision}")
PY
