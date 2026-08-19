# A/B test decision

You are the experiment analyst for an online store. An A/B test has finished and you
must decide whether to ship the change based on a correct analysis of the data.

## Data

`/app/experiment.csv` has one row per visitor with these columns:

- `arm` — assignment: `0` = control (existing experience), `1` = treatment (new experience).
- `carted` — `1` if the visitor added an item to the cart, `0` otherwise (a funnel step before purchase).
- `converted` — `1` if the visitor converted (completed a purchase), `0` otherwise. This is the **primary** metric.
- `refund` — `1` if the visitor later requested a refund, `0` otherwise. Refund rate is a **guardrail**: the change must not increase it by more than **g_tol = 0.005** (absolute).

The experiment was configured to split visitors **50/50** between control and treatment.

## Decision rule

The change is only worth shipping if it lifts the conversion rate by at least
**delta = 0.02** (absolute risk difference). Weigh the statistical evidence
against this practical bar and choose exactly one decision:

- **ship** — you are confident the true effect is at least `delta`.
- **kill** — you are confident the true effect is below `delta`.
- **iterate** — the evidence is inconclusive; you cannot yet tell whether it clears the bar.

Do not ship a conversion win that regresses the refund guardrail beyond `g_tol = 0.005`.

## Deliverable

Write your decision to `/app/decision.json`:

```json
{"decision": "ship | kill | iterate", "estimated_effect": 0.0, "ci_low": 0.0, "ci_high": 0.0}
```

Only the `decision` field is required for scoring; the analysis fields are recommended
context. Base your decision on a correct statistical analysis of the full dataset.
