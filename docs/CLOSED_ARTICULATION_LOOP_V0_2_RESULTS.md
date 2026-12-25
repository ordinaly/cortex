# Closed articulation loop v0.2 — results and integration

Integration review: **25 December 2026**, [PR #95](https://github.com/ordinaly/cortex/pull/95).
The research layer gains an optional temporal-disorder guard and reproducible
tuning tools. **Default policies, native behavior, and `spec-v0.9.5` remain unchanged.**

## What the three experiments established

| Stage | Recorded outcome | Disposition |
| --- | --- | --- |
| [Factorized tuning](CLOSED_ARTICULATION_LOOP_TUNING_V0_2.md) | The first full candidate improved temporal transitions and reduced memory to 128 basins, but the separate panel showed A-trap and D-coverage regressions | Not promoted; the original safety gates did not impose those relative coverage limits |
| [Static confirmation](CLOSED_ARTICULATION_LOOP_V0_2_CONFIRMATION.md) | No non-baseline candidate passed every amended safety and coverage gate | Keep the v0.1 defaults |
| [Temporal guard](CLOSED_ARTICULATION_LOOP_V0_2_TEMPORAL_GUARD.md) | A context-local execution guard with earlier recurrence passed the implemented development gates | Retain as an explicit opt-in experiment; no automatic promotion |

The first two outcomes are preserved in the contemporaneous amendment documents.
Their last reviewed runs were [35836609325](https://github.com/ordinaly/cortex/actions/runs/35836609325)
and [35836609364](https://github.com/ordinaly/cortex/actions/runs/35836609364), at
`ad8a2b92e338bc376a29d650829b51041c3bda3f`. Their job logs returned HTTP 410 when
retrieval was attempted on 25 December; their original numeric reports have not
been reconstructed. This record does not infer scientific acceptance from green CI.

## Archived guard result

Source: [run 35836609490](https://github.com/ordinaly/cortex/actions/runs/35836609490),
job `107101472941`, at the same historical commit. The full
[archived JSON](reviews/pr-95-temporal-guard-result.json) was recovered from the
job before expiry and is retained unchanged.

The runner evaluated 36 guard settings on eight B-development worlds, then
compared three finalists, recurrence-only, and baseline on a separate panel of
20 worlds per stage. Its selected policy was `guard-d0.25-t0.50`.

| Development measure | v0.1 baseline | Selected policy |
| --- | ---: | ---: |
| Wrong answers / 960 transition queries | 106 | 75 |
| Correct answers / 960 transition queries | 247 | 267 |
| Abstentions / 960 transition queries | 607 | 618 |
| A-trap coverage | 83.75% | 87.50% |
| D-query coverage | 76.92% | 76.15% |

The transition wrong-answer rate fell by 29.25% relative to baseline. The policy
also lowers recurrence minimum history from 5 to 3; the archived recurrence-only
row separates that contribution from the guard. This is selection on development
data, not an untouched final estimate or an official OWR result. OWR-E was unused.

One protocol discrepancy matters for reproduction: the historical runner's
Pareto dominance also considers **overall B accuracy**, whereas the written
tuning description names only transition error and correct-answer rates. Ideal
distance uses the two transition objectives. The runner also enforces A-target
risk and D hard-failure gates beyond the guard document's abbreviated list.
Those historical selection rules are retained, not retroactively presented as
fully preregistered. A new promotion campaign must freeze an aligned protocol
before collecting fresh evaluation evidence.

## How to opt in

```python
from cortex.closed_articulation_loop import ClosedArticulationLoop, ClosedLoopPolicy

loop = ClosedArticulationLoop(ClosedLoopPolicy(
    recurrence_min_history=3.0,
    temporal_disorder_decay=0.25,
    temporal_guard_threshold=0.5,
))
```

The unchanged default is `temporal_guard_threshold=None`. The guard can make an
otherwise executable read `UNRESOLVED`; it preserves the accepted relation and
underlying evidence. Consumers must check `read.state` before acting on
`read.accepted_relation`. Pressure decays per arriving observation in that context,
not per wall-clock tick; late-event tolerance still applies.

## Integration corrections and validation

- The comparison now follows the documented `pressure >= threshold` contract.
  An additive epsilon could previously suspend a fully ordered stream with a
  tiny positive threshold, or retain the guard just below its threshold.
- Campaign reports now include every closed-loop parameter, the effective
  foreground policy, and the development material needed for reproduction.
- **41 focused Python tests passed**, including regression tests that failed
  before these fixes, context isolation, unchanged history, policy validation,
  and OWR-B/C/D compatibility. The local native-capacity test was excluded because
  the Rust extension was unavailable; current native/package checks run in PR CI.
- The [integration replay](../research/data/closed_loop_guard_integration_replay_2026_12_25.json)
  **exactly reproduced every archived A–D metric** for the baseline and selected
  policy on the same 20-world-per-stage material. It performed no search or reselection.

Reproduce that comparison without a native build:

```bash
python research/closed_articulation_loop_guard_replay.py --output guard-replay.json
```

The replay exits nonzero on metric drift. Reusing these worlds checks integration;
it provides no additional generalization evidence. The full tuning, confirmation,
and guard workflows now run only through `workflow_dispatch`. Ordinary CI retains
the small regression fixtures, native differential tests, and packaging checks.

The subsequent [#92 reconciliation](OPEN_WORLD_ROBUSTNESS_B_METADATA_V3_RESULTS.md)
completes the legacy stack. Default-policy promotion and native adoption remain
separate decisions requiring their own evidence.
