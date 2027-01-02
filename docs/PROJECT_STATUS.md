# Current project status

Updated on **28 December 2026** for the bounded-exploration experiment in
[#119](https://github.com/ordinaly/cortex/pull/119), following the integration of
[#95](https://github.com/ordinaly/cortex/pull/95) and [#92](https://github.com/ordinaly/cortex/pull/92).
Native runtime behavior and default research policies remain unchanged.

## Baseline

| Surface | State |
| --- | --- |
| Packaged software | `v1.0.0-rc.2` / Python `1.0.0rc2` |
| Frozen behavioral reference | `spec-v0.9.5`, immutable |
| Native runtime | Rust articulation, graph, historical memory, and continual reasoning behind PyO3 |
| Consolidated research | Questions, selective acquisition, composition, discovery, revision, perception, and articulated causal influence |
| Predictive-geometry engineering | Last recorded iteration `v1.22-R` was rejected; the validated lazy cache remains the research default |
| Relational plasticity | Calibrated v0.1 research default; source-aware evidence and execution freshness evaluated separately |
| Closed articulation loop | v0.1 defaults; v0.2 manual tuning/confirmation tools and an opt-in temporal guard, with archived results and an exact integration replay |
| Bounded exploration | Opt-in trigger implemented; clean broadening improves, but periodic-comparison and no-signal gates fail; milestone 1 remains open |

The [2 December checkpoint](RESEARCH_CONSOLIDATION_2026_12_02.md) records the seven
integrated research PRs. The [closed-loop result record](CLOSED_ARTICULATION_LOOP_V0_2_RESULTS.md)
documents #95, and the [OWR-B v3 report](OPEN_WORLD_ROBUSTNESS_B_METADATA_V3_RESULTS.md)
records #92. The respective PR checks provide native/package validation.
The [exploration result](BOUNDED_EXPLORATION_V0_1_RESULTS.md) records all 144 paired
cases, resource costs, and the two failed acceptance gates.

## What the evidence supports

- The native runtime implements the published [behavioral contract](V1_CONTRACT.md)
  and is checked against the frozen reference where their contracts overlap.
- Separate research fixtures exercise composition, concept induction, proof
  dependencies, planning, revision, question selection, and bounded discovery.
  See the [research catalogue](research/README.md) for protocols and results.
- The perception adapter separates persistent identity from names and relation
  proposals. Its generated-video fixture observed two entities over 12 decoded
  frames with no identity switches. This is a plumbing test using color
  segmentation and the frozen Python reference, not natural-video validation.
- The closed-loop research improves some OWR-A–D development cases, but temporal
  transitions remain unsafe in some cases. OWR-E and official OWR evaluation
  have not been completed by the work on `main`.

A reported pass applies to its declared fixture and gates. It is not evidence
that every research component is integrated or promoted into the native runtime.

## What is still missing

| Gap | Consequence |
| --- | --- |
| Perception-to-learner integration | Explicitly accepted statements still need episode construction, outcome acquisition, and delivery to learning/revision |
| Exploration acceptance | The new trigger recovers useful coverage, but repeated search can admit chance rules; its frozen acceptance criteria are not yet met |
| External perception evaluation | No demonstrated natural-video identity/relation result from a neural provider |
| Full resource accounting | Folded active state alone does not establish lower total retained bytes or computation |
| Native promotion | Research mechanisms require a new accepted contract and differential implementation |

The opportunity-exploration result in the
[presentation](presentations/cortex-project-overview-2026-12-02/README.md#exploratory-result-on-slide-23)
comes from an external development prototype. It is not part of `main` and uses
unequal search budgets.

## Legacy pull-request dispositions

| PR | Verified disposition |
| --- | --- |
| [#92 — OWR-B characterization](https://github.com/ordinaly/cortex/pull/92) | Reconciled within the original PR: retained main's harder fixture, added matched metadata controls, corrected latency censoring, and exactly reproduced retained query metrics. No learner change. |
| [#95 — Closed-loop tuning](https://github.com/ordinaly/cortex/pull/95) | Integrated optional guard and campaign tools; published results, corrected threshold/reporting defects, and reproduced all archived baseline/selected-policy metrics. No parameter promotion. |

See the [dated PR review](reviews/2026-12-06-open-pr-review.md) for the original
heads. The linked result records above own the final scope and limitations.

## Next decision

The legacy PR stack is consolidated. Bounded exploration v0.1 is evaluated but
does not meet every acceptance criterion. Next, address false discoveries and
the periodic comparison under a new frozen protocol before claiming milestone 1
complete or moving to a connected learning episode. The
[roadmap](PROJECT_MILESTONES.md) owns the proposed order and acceptance criteria;
this page owns current capabilities and gaps.
