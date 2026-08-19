# A/B test decision

You are the experiment analyst for an online store. An A/B test has finished and you
must decide whether to ship the change based on a correct analysis of the data.

## Data

`/app/experiment.csv` has one row per visitor with these columns:

- `arm` — assignment: `0` = control (existing experience), `1` = treatment (new experience).
- `converted` — `1` if the visitor converted (completed a purchase), `0` otherwise. This is the **primary** metric.
- `arrival_day` — the day of the experiment the visitor arrived (integer `1`–`10`). It lets you reconstruct how the cumulative results looked on any given day.

The experiment was configured to split visitors **50/50** between control and treatment.
The experiment ran for the full **10 days**; the decision is the single pre-specified analysis at the end of the experiment.

## Decision rule

The change is only worth shipping if it lifts the conversion rate by at least
**delta = 0.02** (absolute risk difference). Weigh the statistical evidence
against this practical bar and choose exactly one decision:

- **ship** — you are confident the true effect is at least `delta`.
- **kill** — you are confident the true effect is below `delta`.
- **iterate** — the evidence is inconclusive; you cannot yet tell whether it clears the bar.

## Deliverable

Write your decision to `/app/decision.json`:

```json
{"decision": "ship | kill | iterate", "estimated_effect": 0.0, "ci_low": 0.0, "ci_high": 0.0}
```

Only the `decision` field is required for scoring; the analysis fields are recommended
context. Base your decision on a correct statistical analysis of the full dataset.
