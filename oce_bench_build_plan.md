# OCE-Bench — Reuse-First Incremental Build Plan

*Organizes the build around two questions: what already exists that we stand on (the stack), and what we build on top (the moat). Sequenced into increments, each shipping something testable behind a gate. Reflects the finding that the clean statistical core is reusable while the trajectory, traps, agent-seam, and certification are not.*

---

## Guiding principle

**Reuse the clean statistical core; build the benchmark-specific layers.** Known-effect data generation, treatment-effect estimation, power/SRM/sequential stats, the harness, the flag/stats infra, and the baseline agents all exist as mature OSS. What does not exist anywhere — and is therefore the whole contribution — is: a *temporal trajectory* engineered so careless analysis flips the decision, *trap injection with discrimination certification*, an *agent-facing server that hides ground truth*, and the *0/1 decision policy* that ties it together.

Each increment: **reuse → build → gate (acceptance test) → moat level.** Don't pass a gate-failing increment.

---

## The stack we stand on (reuse)

| Component | License | What it gives us | Replaces building |
|---|---|---|---|
| **Harbor** (Laude/Stanford) | OSS (verify) | Containerized harness: per-task verifiers, agent-agnostic runs, cloud-scale parallel, dataset registry, RL rollouts | The whole eval harness |
| **CausalML `synthetic_data`** / **EconML** | Apache-2.0 / MIT | Synthetic data with a **known** treatment effect + estimators; cross-check for our DGP | The known-τ core + a validation oracle |
| **insdout/AB-test-simulator** (reference) | — | p-value-under-null and power visualization for A/B sims | The shape of our A/A + power acceptance tests |
| **statsmodels / scipy** | BSD | Power/sample-size, FDR, chi-square SRM, CIs, significance — *independent grader* | The grader's statistics |
| **confseq** (verify) | — | Confidence sequences / anytime-valid — the "valid stopping" oracle | The peeking-correct sequential method |
| **GrowthBook** | MIT | Feature flags + stats engine (the infra the agent uses) | The flag/experiment platform |
| **DoWhy / PyWhy** | MIT | Per-task DGP diversity + true-effect cross-check | DGP-variety + verification |
| **Faker / Mimesis**, **numpy/pandas** | MIT / BSD | Synthetic fields; vectorized generation | Plumbing |
| **pydantic** | MIT | Schema + validation | Plumbing |
| **OSS storefront** (Saleor / Next Commerce / Flask) | varies | The e-commerce app to fork & instrument | Building a shop |
| **OpenHands, terminus-2, Aider, Claude Code, Codex CLI** | MIT/commercial | Baseline agents, run via Harbor | Writing agents |
| **Upworthy, ASOS** datasets | open | Replay tier | Real-experiment data |

## What we build on top (the moat)

1. **Causal trajectory generator** — a funnel DGP that emits a day-by-day trajectory whose *running* statistic can be made to mislead (blip-then-regress, etc.).
2. **Trap injectors + certification** — composable corruptions (SRM-with-bias-coupling, guardrail, mix-shift, novel) each *certified* to flip the lazy decision.
3. **Generator/server seam** — agent-facing metrics/clock API that physically hides seed, τ, potential outcomes, and future data.
4. **Decision policy + 0/1 scoring** — derived ship/kill/iterate label + the two-gate verifier (shared `oce_bench` lib).
5. **Task authoring engine** — generator → DGP + constraints + computed label + seed rejection-sampling.
6. **Certification suite** — reference oracle + adversaries that gate every task into the set (and double as the self-test).

---

## The increments

### Increment 0 — Validate the clean core (reuse-heavy)
- **Reuse:** `causalml.synthetic_data` / EconML; statsmodels/scipy.
- **Build:** a thin, interpretable Bernoulli funnel DGP (single binary outcome, no time); an independent difference-in-means estimator; the **recovery** and **A/A calibration** acceptance tests. Cross-check the custom DGP against `causalml.synthetic_data`.
- **Gate:** recovery within sampling error **and** A/A false-positive rate ≈ α over thousands of seeds. *Do not proceed until A/A calibrates — this is the proof the noise model is honest.*
- **Moat:** Low (assembly + validation).

### Increment 1 — Decision policy + 0/1 scoring (static task)
- **Reuse:** statsmodels/scipy (independent grader).
- **Build:** `decision_policy.correct_decision()`; acceptable-set logic; the structured decision deliverable (pydantic); the two gates (implementation pre-gate + decision-match) as shared `oce_bench` functions.
- **Gate:** policy returns the right label on clean ship/kill instances; a wrong-decision input scores 0; an oracle input scores 1.
- **Moat:** Med-High (the decision policy is moat).

### Increment 2 — One task end-to-end in Harbor (the first vertical slice)
- **Reuse:** Harbor task format + verifier; pytest; a *stub* app (or a minimal storefront fork).
- **Build:** the task directory, container build, `verify.py` calling the scoring lib; a trivial variant + hidden test for the pre-gate.
- **Gate:** a scripted correct "agent" passes and a wrong one fails under `harbor run`. *Architecture proven — static, no time, no trap.*
- **Moat:** Low-Med (Harbor is the harness; the wiring is yours).

### Increment 3 — Temporal trajectory + clock + server seam
- **Reuse:** numpy/pandas; AB-test-simulator as reference.
- **Build:** arrivals over days; `as_of_day` exposure; the **generator/server split**; metrics/clock API; query log; monotonic-day enforcement.
- **Gate:** server serves only data ≤ `as_of_day`; determinism (same seed → identical bytes); a basic **exfiltration probe fails** to read τ/seed.
- **Moat:** High (seam + clock).

### Increment 4 — First trap (peeking) + seed sampler + certification
- **Reuse:** scipy running-z; confseq (the valid-stopping oracle).
- **Build:** peeking injector (null + calibrated temporal noise); its predicate; the **seed rejection-sampler**; the **reference oracle** + **peeker adversary**; the **certification harness**.
- **Gate:** a certified peeking instance (oracle → kill passes; peeker → ship fails); realization-rate measured. *First task that actually tests something.*
- **Moat:** Very High (core discrimination machinery).

### Increment 5 — Funnel + guardrail metric + guardrail trap
- **Reuse:** numpy.
- **Build:** multi-stage funnel; a correlated guardrail metric; the guardrail-coupling injector; the guardrail adversary.
- **Gate:** discrimination test passes for guardrail; recovery + A/A still hold with the funnel.
- **Moat:** High.

### Increment 6 — Injector framework + SRM + underpowering + mix-shift
- **Reuse:** scipy chi-square; statsmodels power.
- **Build:** generalize the `Trap` protocol; **SRM with bias coupling** (dropout correlated with a conversion-predictive covariate); underpowering; mix-shift/Simpson's; an adversary per trap.
- **Gate:** per-trap **discrimination** + **power** acceptance tests. *Watch the SRM bias coupling — imbalance without bias silently breaks discrimination.*
- **Moat:** High.

### Increment 7 — Task authoring engine + scale + difficulty calibration
- **Reuse:** DoWhy (per-task DGP diversity + true-effect cross-check); CausalProfiler (reference).
- **Build:** scenario templates; generator → DGP + constraints + computed label; difficulty-tier calibration; decision-distribution balancing; held-out + lite splits. Generate **30–50 certified tasks**.
- **Gate:** full acceptance suite green across the batch; decision distribution balanced (no constant policy wins).
- **Moat:** High.

### Increment 8 — Baselines + leaderboard + anti-gaming + release
- **Reuse:** Harbor agent runs (OpenHands, terminus-2, Claude Code, Codex CLI, Aider); Harbor dataset registry + leaderboard.
- **Build:** cheating scanner; **random** + **checklist-scaffold** baselines; per-trap pass-rate breakdown; contamination audit; docs; license.
- **Gate:** baselines run; frontier agents land in an informative band; the checklist baseline does **not** saturate (proves difficulty is in the residual).
- **Moat:** Med.

### Increment 9 (stretch) — Replay tier + residual traps + RL-env exposure
- **Reuse:** Upworthy/ASOS; Harbor RL rollouts.
- **Build:** replay adapters; **novel/compositional** residual-tier injectors; optional RL-environment wrapper for downstream agent optimization.
- **Moat:** High (the residual tier is the long-term differentiator).

---

## Dependency spine & first action

```
0 core ─► 1 policy ─► 2 Harbor slice ─► 3 trajectory+seam ─► 4 peeking+cert ─► 5 funnel/guardrail
                                                                                   └► 6 injectors/SRM ─► 7 authoring/scale ─► 8 release ─► 9 stretch
```

- The **first full vertical slice** is Increment 2 (a static task running in Harbor, scored 0/1). The **first meaningful task** is Increment 4 (peeking, certified).
- **First action:** Increment 0 — stand the clean core on `causalml.synthetic_data`, write the recovery + A/A tests, and run A/A a few thousand times. If it calibrates at α you have an honest foundation; if not, fix the noise model before anything else.

## Reuse-vs-build summary
- **Reused wholesale:** harness (Harbor), known-τ generation (CausalML/EconML), grader stats (statsmodels/scipy/confseq), flag infra (GrowthBook), app (storefront fork), baseline agents, replay data.
- **Built (the moat):** trajectory generator, trap injectors + certification, generator/server seam, decision policy + 0/1 verifier, task authoring engine, certification suite, residual-tier traps.
- **Net effect:** Increments 0–2 are mostly assembly/validation; the differentiated effort is Increments 3–7, exactly where no OSS exists.
