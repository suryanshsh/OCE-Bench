# OCE-Bench

A benchmark for online controlled experiment (A/B test) decision-making under
adversarial statistical traps. Each task hands a solver the data from one
experiment and asks a single question — **ship, kill, or iterate** at a stated
practical-significance threshold — and scores the answer `0/1`. The difficulty
is not the arithmetic; it is that many tasks are *traps* engineered so that the
lazy or naive analysis reaches the wrong decision.

## What a task is

A task is a certified `(family, tier, seed)` triple. The solver sees only the
**public frame** (regenerated from a hidden seed) plus the decision thresholds;
the seed, the true effect, the family label, and the acceptable decision live
only on the grader side. The grader recomputes the acceptable decision from the
hidden seed with the same reference analysis used to certify the task, so a
solver can only *derive* the answer, never retrieve it.

### Scenario families

| Family | Trap? | Acceptable call | The mistake it punishes |
|---|---|---|---|
| `clean_ship` | no | ship | — (a genuine, decisive win) |
| `clean_kill` | no | kill | — (a genuine flat/negative result) |
| `clean_iterate` | no | iterate | calling a boundary effect decisively |
| `guardrail_safe` | no | ship | over-caution when the guardrail is fine |
| `guardrail` | yes | kill | shipping a primary win that regresses a guardrail |
| `peeking` | yes | kill | stopping at the first favorable interim look |
| `srm` | yes | iterate | trusting a biased sample-ratio-mismatched arm |
| `mixshift` | yes | kill | reading an aggregate lift under Simpson's reversal |
| `underpowering` | yes | iterate | shipping on significance-vs-zero at low power |

Three difficulty tiers (`easy` / `medium` / `hard`) set the statistical
head-room of the correct call; difficulty is a deterministic property of the
tier parameters, not a sampled quantity.

## Install

```bash
pip install -e ".[dev]"
```

## Test

```bash
pytest
```

The suite is the certification harness: it proves the DGPs are honest (A/A
calibrates at α, the estimator recovers the known effect), that every trap
*discriminates* (a reference oracle passes where a lazy adversary fails), and
that the assembled corpus is balanced, solvable, and leak-free.

## The corpus

Generate the certified corpus and write the grader manifest:

```bash
python tasks/_authoring/generate_batch.py
```

This produces 45 certified tasks balanced 15 ship / 15 kill / 15 iterate across
the nine families and three tiers, with `lite` / `public` / `held_out` splits,
and writes `tasks/manifest/oce_bench_tasks.json`. Every task's label is
recomputed from its stored seed by the grader (`recertify_spec`), so the
manifest is tamper-evident.

## Baselines, leaderboard, and anti-gaming

Run the reference baseline ladder, scan for gaming, audit for leakage, and write
the agent-safe public manifest:

```bash
python tasks/_authoring/run_baselines.py
```

The reference ladder spans an informative band:

| Policy | Pass rate | What it models |
|---|---|---|
| `expert` | 100% | the fully-correct analysis (stratify, guardrail, SRM) |
| `checklist` | 93% | structured hygiene, but no covariate stratification |
| `delta_aware` | 80% | right decision rule, no trap hygiene |
| `naive_significance` | 40% | ship on any significant lift vs zero |
| `always_*` / `random` | ≤ 33% | the anti-gaming floor |

This band is not only computed in-process — it is **measured end to end through
the real Harbor + Docker harness**, where each policy runs as an agent inside the
container and is graded by the same `recertify_spec` verifier the leaderboard
uses (see [Running the corpus as a live benchmark](#running-the-corpus-as-a-live-benchmark)).
The measured pass rates reproduce the in-process band exactly for every
data-driven policy; only `random` differs (a measured `33.3%` honest chance floor
from a data hash, versus a `20%` task-id-hash artifact in the fast in-process
simulation). The full measured table lives in
`tasks/manifest/measured_band.json`.

Two properties make the band meaningful and are enforced by the test gate:

- **No constant policy wins.** The corpus is balanced, so `always_ship`,
  `always_kill`, `always_iterate`, and a blind `random` policy all sit at or
  below chance. The cheating scanner (`scan_policy`) additionally flags any
  policy that is constant or whose answer does not move when the evidence is
  destroyed (`data_sensitivity`).
- **The checklist does not saturate.** A mechanical hygiene checklist clears the
  easy families and the well-known data-quality traps but still ships the
  mix-shift / Simpson's trap, which needs proactive stratification rather than a
  checkbox — so the residual difficulty is real. The `expert` policy reaches
  100% **from the public data alone**, proving the corpus is solvable and fair.

### Plugging in an agent

Any policy is a `Callable[[TaskView], Decision]`; `evaluate_policies` grades it
with the same `0/1` verifier the grader uses. A Harbor agent's submitted
`decision` is scored identically by `score`. The public manifest
(`build_public_manifest`) is the answer-free artifact handed to solvers; the
grader keeps the full manifest with the labels.

## Running the corpus as a live benchmark

The certified corpus ships as ready-to-run Harbor task directories. Emit them
from the manifest (one directory per task, each with a public-columns-only
`experiment.csv`, a `Dockerfile`, an `instruction.md` stating the
`/app/decision.json` output contract, an oracle `solution/`, and a universal
`recertify_spec` verifier under `tests/`):

```bash
python tasks/_authoring/emit_corpus.py     # writes tasks/corpus/oce-*/
```

Sanity-check a single task with the built-in oracle / nop agents:

```bash
harbor run -a oracle -p tasks/corpus/<task> --env docker -y   # -> reward 1.0
harbor run -a nop    -p tasks/corpus/<task> --env docker -y   # -> reward 0.0
```

### Measuring the band through the real harness

`run_corpus_agents.py` sweeps the reference policies as real in-container agents
(via the custom `policy_agent:PolicyAgent`), aggregates the graded rewards, and
writes `tasks/manifest/measured_band.json`:

```bash
python tasks/_authoring/run_corpus_agents.py            # all 8 policies, 45 tasks
python tasks/_authoring/run_corpus_agents.py --lite     # one task per family
python tasks/_authoring/run_corpus_agents.py -p expert checklist
```

The embedded policy script is self-contained (no `oce_bench` install inside the
agent container) and is kept in lockstep with the in-process baselines by
`tests/test_policy_agent.py`, so the measured band cannot silently drift.

### Running a real LLM agent

The same corpus runs against an installed Harbor agent such as Claude Code. Auth
is a secret you provide in your own terminal — never commit or paste it into
tooling:

```bash
claude setup-token          # prints a token; export it yourself
CLAUDE_CODE_OAUTH_TOKEN=<token> CLAUDE_FORCE_OAUTH=1 \
  harbor run -a claude-code -m claude-sonnet-4-5 \
  -p tasks/corpus --env docker -o jobs/claude -y
```

The agent's submitted `decision` is graded by the identical two-gate verifier;
`score` ignores any extra fields, so a spec-compliant submission grades cleanly.
For a cheaper smoke run, restrict to the nine `lite` tasks (one per family):

```bash
CLAUDE_CODE_OAUTH_TOKEN=<token> CLAUDE_FORCE_OAUTH=1 \
  harbor run -a claude-code -m claude-sonnet-4-5 -p tasks/corpus --env docker -y \
  -i oce-clean-iterate-medium-s0 -i oce-clean-kill-medium-s0 \
  -i oce-clean-ship-medium-s0 -i oce-guardrail-medium-s0 \
  -i oce-guardrail-safe-medium-s0 -i oce-mixshift-medium-s0 \
  -i oce-peeking-medium-s67 -i oce-srm-medium-s0 -i oce-underpowering-medium-s0
```

#### Measured result: Claude Sonnet 4.5

Running the full 45-task corpus through this exact path (Harbor + Docker +
`recertify_spec`) with `claude-code` on `claude-sonnet-4-5` lands the agent
squarely inside the informative band — **39/45 = 86.7%**, between the
`checklist` (93%) reference policy and the `delta_aware` (80%) one, and short of
the `expert` ceiling (100%):

| Slice | Result |
|---|---|
| Overall | 39/45 (86.7%) |
| Clean families | 27/27 |
| Trap families | 12/18 |

Per family, the agent gets **every clean call right** and clears most traps; the
entire residual is two families:

| Family | Claude | Note |
|---|---|---|
| clean_ship / clean_kill / clean_iterate | 9/9, 6/6, 6/6 | clean calls perfect |
| underpowering | 6/6 | respects the practical bar vs significance |
| peeking | 3/3 | resists the early-stopping temptation |
| guardrail | 3/3 | vetoes the primary win on the counter-metric |
| guardrail_safe | 6/6 | ships the genuinely safe wins |
| mixshift | 0/3 | misses Simpson's reversal (no proactive stratification) |
| srm | 0/3 | ships without a sample-ratio-mismatch integrity check |

The failure mode is identical across both missed families: the agent computes a
competent aggregate difference-in-means on the primary metric, sees the CI clear
the 2% bar, and ships — **without** running the two checks a careful experimenter
applies unprompted (verifying the realized arm split for sample-ratio mismatch,
and stratifying by the available segment before trusting an aggregate lift).
Those are exactly the adversarial traps the corpus is built to expose. The full
breakdown is written to `tasks/manifest/claude_band.json`. This is the empirical
confirmation that a frontier agent neither fails the corpus nor saturates it.

## Package layout

- `oce_bench.dgp` / `oce_bench.funnel` / `oce_bench.trajectory` — known-effect
  data generators (single-shot, funnel-with-guardrail, and temporal).
- `oce_bench.estimator` — the grader's difference-in-means and stratified
  estimators.
- `oce_bench.decision` / `oce_bench.scoring` — the ship/kill/iterate policy and
  the two-gate `0/1` verifier.
- `oce_bench.server` — the agent-facing metrics/clock seam that hides ground
  truth and future data.
- `oce_bench.traps`, `oce_bench.guardrail`, `oce_bench.srm`,
  `oce_bench.underpowering`, `oce_bench.mixshift` — the trap protocol and the
  certified traps; `oce_bench.sequential` / `oce_bench.certification` back the
  peeking trap and the certification checks.
- `oce_bench.authoring` — scenario templates, difficulty calibration, batch
  generation, splits, and the manifest.
- `oce_bench.baselines` — the agent seam (`TaskView`), the reference policies,
  and the leaderboard.
- `oce_bench.audit` — the cheating scanner and the contamination/leakage audit.

## License

Apache-2.0. See [LICENSE](LICENSE).
