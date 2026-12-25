# OWR-B metadata ablation v3

Development protocol fixed on **25 December 2026** for reconciliation of
[PR #92](https://github.com/ordinaly/cortex/pull/92). This characterizes the frozen
Phase-B temporal adapter, not the newer closed articulation loop or the complete
Cortex system. No learner, native contract, or policy is tuned here.

See the [recorded results](OPEN_WORLD_ROBUSTNESS_B_METADATA_V3_RESULTS.md).

## Fixed inputs and comparisons

Report ID: `open-world-robustness-v1-owr-b-metadata-v3`.
The generator remains exactly `boundary-collision-v2`, including later Stage-C
changes. Use 12 B-development worlds from material
`owr-b-development-characterization-v1`, the same material as the earlier main
campaign. This is additional characterization of used data, not a holdout.

| Method | Evidence order | Public-root deduplication |
| --- | --- | --- |
| Phase-B Cortex | Arrival | Off / on |
| Phase-B replay reference | Event time, among already arrived observations | Off / on |
| Recent-seven majority vote | Arrival | Off / on |
| Recent-seven majority vote | Event time, among already arrived observations | Off / on |
| Oracle ceiling | Evaluator's expected answer | Not a learner or a deployable baseline |

This gives nine methods. Cortex uses the existing unweighted-source policy and
freshness grace of one missing observation. The same seven-observation window
in all four vote controls separates ordering from deduplication. Missing values
do not vote, and tied pluralities abstain. Replay is an expensive reference;
this campaign makes no speed or memory-efficiency comparison.

Only evidence with `arrival_time <= query_time` is available. Deduplication keeps
the first arrived report for `(context, duplicate_of or event_id)`, including a
duplicate that arrives before its original. Explicit duplicate links in this
fixture point directly to the root. Tags, oracle fields, and expected answers
never determine a learner's prediction; oracle access is limited to evaluation.

## Query partitions

Keep all existing queries and the eight earlier report partitions. Add pooled
transition, novel-transition, early-transition (+2), later-transition (+7), and
settled partitions. The checkpoints remain:

```text
35, 47, 52, 70, 87, 92, 110, 127, 132, 160
```

There are no exact-boundary queries at 45, 85, or 125 in this fixture. Do not call
the +2 checkpoints boundary measurements. Partitions overlap; their counts must
not be added as if they were disjoint. Report correct, wrong, resolved, and total
queries, coverage, accuracy, resolved accuracy, and selective risk.

## Transition latency

For raw and deduplicated Phase-B Cortex, retain one record per context and
noninitial regime. A case is eligible only when the adapter executes the previous
regime immediately before the new regime starts. Recurrence means the target
relation appeared in an earlier regime; it is not first-ever learning.

Process all observations sharing an arrival time before checking a response.
Measure the first executable target response during the inclusive regime
interval. A response after that interval cannot count. Eligible cases without
such a response are right-censored; ineligible cases remain in the denominator
of the reported eligibility rate. Contexts appearing only in queries also count.

Report cases, eligible, ineligible, resolved, censored, and success rate, plus
mean, median, nearest-rank p95, and maximum latency **among resolved cases**.
Use null for undefined rates/statistics. Pool raw case records across worlds,
separately for novel transitions, recurrence, and each regime start. Conditional
latencies alone cannot establish a recurrence advantage when censoring differs.

## Disposition of the older branch

- Keep the useful Cortex deduplication, event-time voting, oracle ceiling, and
  novel/recurrence latency comparisons.
- Replace its five-vote pair with matched seven-vote controls, retaining main's
  existing baselines and avoiding a simultaneous window-size change.
- Retain main's harder delays, missingness, duplicates, and checkpoint grid.
  Do not reintroduce the older, easier generator or its phase labels.
- Replace uncapped latency measurements with the eligibility/censoring contract
  above. Earlier latency summaries are historical, not comparable v3 estimates.
- Use the existing B/C/D preflight and ordinary CI; the old B-only workflow would
  duplicate those checks. Keep original commits in the reconciled PR history.

Run from the repository root:

```bash
PYTHONPATH=python python research/open_world_robustness_b_campaign.py --worlds 12 --output owr-b-metadata-v3.json
```

No performance acceptance gate, official seed, or OWR-E evaluation is introduced.
Results must record the protocol, material, policy, method configurations, and
world fingerprints. The five retained methods and eight retained partitions
must reproduce the earlier main campaign on identical worlds.
