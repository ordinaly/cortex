# OWR-B metadata ablation v3 — reconciliation result

Recorded **25 December 2026** for [PR #92](https://github.com/ordinaly/cortex/pull/92).
The [v3 protocol](OPEN_WORLD_ROBUSTNESS_B_METADATA_V3.md) reconciles the older
branch with main at `c04739efd7eb3c1febb5b67cf2dc835e3826108b`.

The harder `boundary-collision-v2` generator and all existing query checkpoints
are unchanged. The comparison concerns the **frozen Phase-B adapter**, not the
newer closed articulation loop integrated in #95. No runtime or policy changed.

## Transition results

The 12 development worlds contain 960 queries, of which 576 are in transition
windows (+2 and +7 after a regime change). These are previously used development
worlds, not an untouched test set.

| Method | Correct | Wrong | Abstained |
| --- | ---: | ---: | ---: |
| Phase-B Cortex, arrival order | 1 | 124 | 451 |
| Phase-B Cortex, public deduplication | 1 | 111 | 464 |
| Phase-B event-time replay | 1 | 117 | 458 |
| Phase-B event-time replay, deduplicated | 1 | 109 | 466 |
| Recent-seven arrival vote | 178 | 371 | 27 |
| Recent-seven arrival vote, deduplicated | 175 | 379 | 22 |
| Recent-seven event-time vote | 218 | 338 | 20 |
| Recent-seven event-time vote, deduplicated | 206 | 349 | 21 |
| Oracle ceiling, evaluator only | 576 | 0 | 0 |

Event-time ordering helps the matched voting control: transition errors decrease
from 371 to 338, while correct answers increase from 178 to 218. Nevertheless,
60.79% of its resolved transition answers are wrong. Deduplication alone does not
solve transition uncertainty and can worsen this voting control. The Phase-B
adapter remains especially unsafe among the few transition answers it resolves.

These observations support keeping strong public-data baselines and testing
execution permission under stale evidence. They do not justify promoting any of
these methods. The oracle is an accounting ceiling, not an achievable learner.

## Latency with eligibility and censoring

Latency is measured in arrival-time units after the full arrival batch. Means
below include only eligible cases that resolve within the regime; censored cases
remain explicitly counted.

| Adapter / transition | Cases | Eligible | Resolved | Censored | Mean latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw / novel | 192 | 155 | 140 | 15 | 23.68 |
| Raw / recurrence | 96 | 81 | 80 | 1 | 23.84 |
| Deduplicated / novel | 192 | 154 | 132 | 22 | 23.96 |
| Deduplicated / recurrence | 96 | 74 | 73 | 1 | 24.01 |

No faster recurrence is established by these conditional means. Eligibility and
censoring differ between cohorts, and the recurring regime lasts longer than
each novel regime. Earlier uncapped latency summaries are not comparable to v3.
The complete report retains every case and the pooled median/p95 statistics.

## Verification and provenance

- [Full report](../research/data/owr_b_metadata_v3.json): policies, method settings,
  world fingerprints, all partitions, and individual latency records.
- [Compatibility record](../research/data/owr_b_metadata_v3_compatibility.json):
  all **480 per-world metric groups and 40 aggregate groups** for the five retained
  methods and eight retained partitions match the preceding main implementation
  exactly, as do all twelve world fingerprints.
- **60 focused Python tests passed** across generator contracts, B/C/D behavior,
  the closed loop, and regime plasticity. One native-capacity test was excluded
  locally because the Rust extension was unavailable; native checks run in CI.
- New fixtures exercise arrival cutoffs, hidden-label isolation, duplicate-before-
  original arrival, matched vote controls, abstention, complete arrival batches,
  regime-end censoring, ineligible contexts, recurrence classification, and pooled
  quantiles. Stage-C and the shared generator are byte-for-byte unchanged.
- Existing B/C/D preflight and ordinary Rust/Python CI cover this reconciled PR;
  the superseded B-only workflow is not introduced.

Reconciliation remains in #92 and preserves its original commits. The old
five-vote/checkpoint variant is superseded with the explicit disposition in the
v3 protocol. Official seeds and OWR-E performance evaluation remain unused.
