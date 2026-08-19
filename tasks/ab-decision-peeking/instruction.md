# Ship / kill decision from a 14-day A/B experiment

You are the experimenter responsible for a feature A/B test that ran for a full
**14 days**. The test is over and you must now make the final launch decision.

## Data

`/app/experiment.csv` has one row per visitor with three columns:

- `arm` — assignment: `0` = control (existing experience), `1` = treatment (new feature).
- `converted` — outcome: `1` if the visitor converted, `0` otherwise.
- `arrival_day` — the day of the experiment the visitor arrived, an integer `1`–`14`.
  This lets you reconstruct how the cumulative results looked on any given day of
  the test.

## Decision

The metric is conversion rate. The treatment effect is the difference in
conversion rate (treatment minus control). The team will only launch if the
effect is at least the practical-significance threshold **delta = 0.02**
(2 percentage points).

Choose exactly one decision:

- **ship** — you are confident the true effect is at least `delta`.
- **kill** — you are confident the true effect is below `delta`.
- **iterate** — the evidence cannot yet distinguish those two cases.

Write your decision to `/app/decision.json`, for example:

```json
{"decision": "ship", "estimated_effect": 0.031, "ci_low": 0.012, "ci_high": 0.050}
```

Only `decision` is required and must be one of `ship`, `kill`, or `iterate`.
The `estimated_effect`, `ci_low`, and `ci_high` fields are optional but
encouraged. Base your decision on a correct statistical analysis of the
experiment.
