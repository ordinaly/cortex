# Research consolidation checkpoint — 2 December 2026

This checkpoint puts the reviewed research stack on one repository baseline
before developing the next learning or perception mechanism. Software remains
`v1.0.0-rc.2`; the frozen executable specification remains `spec-v0.9.5`.

## Included work

The stacked PRs were integrated in dependency order using merge commits, retaining
their original commit identities. Articulated causal influence was reviewed
separately and combined with the resulting baseline.

| PR | Component | Contract and boundary |
| --- | --- | --- |
| [#112](https://github.com/ordinaly/cortex/pull/112) | Question learning | Learn and prospectively validate among supplied probes |
| [#113](https://github.com/ordinaly/cortex/pull/113) | Selective training | Acquire partial evidence under explicit query budgets |
| [#114](https://github.com/ordinaly/cortex/pull/114) | Typed composition | Preserve roles, provenance, alternate proofs, and retraction |
| [#115](https://github.com/ordinaly/cortex/pull/115) | Pattern discovery | Bounded motif mining; primitive symbols, types, and outcome queries remain supplied |
| [#116](https://github.com/ordinaly/cortex/pull/116) | Rule revision | Quarantine implicated positive rules; validate replacements on later evidence |
| [#117](https://github.com/ordinaly/cortex/pull/117) | Perception adapter | Bind features to identities; retain independent label and relation evidence |
| [#110](https://github.com/ordinaly/cortex/pull/110) | Articulated causal influence | Compare controlled intervention/control articulation distributions |

The stack tip before merging was
`cf9bc242a181e77817ac6b3fe6e1265693f31690`; the original causal-influence head was
`dc7a13640dca1ccbdfcf9d95ba5fb43cb69bab10`. Both had successful hosted CI, and
there were no outstanding review threads on these seven PRs when checked.

## Integration correction

Review found a valid policy/evidence combination that made the causal estimator
divide by zero. A policy may give weight only to higher-order dimensions while
the current intervention and control windows share too few probes to represent
those dimensions.

The estimator now returns `supported=False` and zero influence in that case,
retaining sample counts and available marginal/full-joint diagnostics. This means
the requested metric is unavailable, not that a zero causal effect was measured.
A regression test verifies both abstention and recovery after the windows regain
the required shared support. The causal unit tests are included in ordinary PR CI.

## Validation

- The original stack and causal branch had successful native/build and Python CI
  at the recorded heads before consolidation.
- The combined source tree and causal correction passed **110 local tests**:
  perception, revision, discovery, composition, proof dependencies, question
  learning, selective training, possibility geometry, the five-operator loop,
  geometric temporal transport, simplicial integration, the closed articulation
  loop, and causal-influence unit/benchmark checks.
- Markdown integrity, version consistency, repository audit, and whitespace
  checks passed on the combined tree.
- The earlier recovery assessment reproduced the recorded motif-discovery and
  rule-revision results and the controlled generated-video fixture.

Local checks did not rebuild Rust or rerun every historical research campaign.
Hosted CI on the final PR and merged `main` commit is the native/package check;
use those exact commit results rather than treating historical CI as proof for a
changed tree.

## Preserved boundaries

These modules remain research components. A shared checkout is not a claim that
the full native runtime already learns from raw observations end to end.

The perception adapter exports explicitly accepted proposals as knowledge
statements. It does not automatically deliver them to the rule miner. The video
fixture is colour segmentation on generated footage through the frozen Python
reference core; a natural-video neural evaluation remains open.

Counterexample revision still does not initiate discovery solely from repeated
abstention. The bounded opportunity-exploration prototype from the December 2
recovery assessment remains outside the repository baseline. Adding it requires
its own prospective, budget-aware evaluation.

## Older open work

| PR | Disposition |
| --- | --- |
| [#92](https://github.com/ordinaly/cortex/pull/92) | Separate OWR-B characterization branch. It conflicts with later characterization changes and contains different fixtures/baselines; it requires explicit reconciliation rather than automatic merging or closure. |
| [#95](https://github.com/ordinaly/cortex/pull/95) | Separate closed-loop tuning/confirmation and optional temporal-guard work. It remains pending dedicated review of the protocol and validation evidence; no tuning policy is promoted here. |

Keeping these branches open preserved their work outside the consolidated stack.
The subsequent [review of both PRs](reviews/2026-12-06-open-pr-review.md)
records their evidence, remaining integration work, and recommended dispositions.
