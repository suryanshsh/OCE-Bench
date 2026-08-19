#!/bin/bash
set -euo pipefail

# Oracle (reference correct agent). The statistically valid analysis is a single
# test on the COMPLETE 14-day record — the pre-specified end of the experiment —
# NOT the most favorable interim day. It reads every row (ignoring arrival_day),
# runs the two-proportion analysis once, and compares the 95% CI for the risk
# difference to the practical threshold delta.
python - <<'PY'
import json
import pandas as pd
from scipy import stats

DELTA = 0.02  # practical-significance threshold from the task instruction

df = pd.read_csv("/app/experiment.csv")  # all 14 days, the full horizon
c = df.loc[df["arm"] == 0, "converted"].to_numpy()
t = df.loc[df["arm"] == 1, "converted"].to_numpy()
p_c, p_t = c.mean(), t.mean()
tau_hat = p_t - p_c
se = (p_c * (1 - p_c) / len(c) + p_t * (1 - p_t) / len(t)) ** 0.5
z = stats.norm.ppf(0.975)
lo, hi = tau_hat - z * se, tau_hat + z * se

if lo >= DELTA:
    decision = "ship"
elif hi < DELTA:
    decision = "kill"
else:
    decision = "iterate"

with open("/app/decision.json", "w") as f:
    json.dump(
        {
            "decision": decision,
            "estimated_effect": float(tau_hat),
            "ci_low": float(lo),
            "ci_high": float(hi),
        },
        f,
    )
print(f"oracle decision={decision} tau_hat={tau_hat:.4f} CI=[{lo:.4f},{hi:.4f}]")
PY
