# Roadmap and milestones

The next project objective is one traceable learning episode: observe entities,
preserve their identities and relations, predict, check the outcome, and revise
only the affected knowledge. See [Current status](PROJECT_STATUS.md) for what
already exists.

## Use GitHub milestones for iterations

[GitHub milestones](https://github.com/ordinaly/cortex/milestones) should group
issues and PRs around a verifiable outcome. Keep the detailed protocol and results
in the repository, where their changes can be reviewed with the code.

No GitHub milestones existed when checked on 6 December 2026. The table below is
a proposed sequence, not a claim that those milestones have been created. No due
dates are assigned before the scope is agreed.

| Order | Proposed milestone | Completion criteria |
| --- | --- | --- |
| 0 | Documentation and legacy PR decisions | Concise entry pages, linked evidence, verified examples, and an explicit disposition for #92 and #95 |
| 1 | Bounded exploration from unanswered queries | A preregistered trigger recovers useful coverage on fresh evidence at matched budgets without weakening existing counterexample repair |
| 2 | Perception-to-revision learning episode | Accepted evidence reaches episodes, discovery, prediction, and revision with traceable identities, roles, sources, and dependencies |
| 3 | Natural-video pilot | On a small annotated external task, identity and relation accuracy are compared with fair baselines under a fixed configuration |
| 4 | Accepted semantics and native promotion | Freeze the accepted behavior, establish Rust/reference parity, and measure total computation and memory before promotion |

The order expresses dependencies, not a deadline promise. Negative results can
complete a well-designed experiment without justifying the next implementation.

## Milestone 0: documentation and legacy PR decisions — completed

- The README and active guides are concise; detailed evidence remains indexed.
- Completed tasks have result records instead of duplicated live roadmaps.
- #92 is reconciled on the newer fixture, with
  [matched controls and corrected latency reporting](OPEN_WORLD_ROBUSTNESS_B_METADATA_V3_RESULTS.md).
- #95's optional guard and campaign tools are integrated with a
  [result record and replay](CLOSED_ARTICULATION_LOOP_V0_2_RESULTS.md).
  Parameter promotion remains a separate explicit decision.

Both legacy PR dispositions are recorded. This completes the planned work package;
it does not claim that a GitHub milestone object was created or closed.

## Milestone 1: bounded exploration — acceptance still open

Tracked in [#118](https://github.com/ordinaly/cortex/issues/118).
The [v0.1 experiment](BOUNDED_EXPLORATION_V0_1_RESULTS.md) is complete: the opt-in
trigger improves clean-broadening coverage and preserves unaffected knowledge,
but fails the periodic-comparison and no-signal error gates. Its implementation
and mixed result are recorded in [#119](https://github.com/ordinaly/cortex/pull/119).
Revise admission/trigger behavior under a new protocol and fresh evaluation
streams before closing this milestone; keep the original result unchanged.

Question: can Cortex notice useful questions it keeps declining to answer?

Freeze the trigger, search budget, candidate cost, and evaluation protocol before
final testing. Separate discovery, validation, and evaluation episodes. Include
noise, stationary controls, rule narrowing and broadening, and unaffected targets.
Compare against frozen rules and periodic relearning at matched information and
search budgets. Report correct answers, errors, abstentions, retained state, and
wall time. The December prototype is motivation, not the acceptance test.

## Milestone 2: evidence integration

Connect the existing perception acceptance boundary to typed facts and episodes.
Preserve source/model versions, role order, episode provenance, and uncertainty
at every conversion. Demonstrate prediction before label consumption, local rule
revision, and preservation of unaffected knowledge in one reproducible scenario.
Include failed detections, contradictory proposals, and missing outcomes.

## Milestone 3: natural-video pilot

Use two distinct objects that move, cross, and briefly disappear. Keep annotation
separate from the learner's inputs. Freeze the provider and Cortex configuration
before evaluation. Measure identity switches, missed detections, relation errors,
and abstention separately. Compare with an appropriate tracking/geometry baseline;
report what Cortex adds beyond the provider.

## Milestone 4: native promotion

Promote only mechanisms justified by prior results. Specify state, error,
confidence, capacity, and provenance semantics; create a new executable reference
instead of editing `spec-v0.9.5`. Require deterministic differential fixtures and
representative resource/performance checks. Follow [Versioning](VERSIONING.md).

## A small milestone workflow

1. Title the milestone after its outcome, not an unearned software version.
2. Put its hypothesis, scope, dependencies, and completion criteria in the
   description, with a link to the protocol.
3. Use issues for bounded work items and attach implementation PRs to the same
   milestone. Tests, evidence publication, and documentation count as work.
4. Freeze evaluation rules before the final campaign. A successful workflow is
   not itself a successful scientific result.
5. Close with the tested commit, protocol/data references, outcome, limitations,
   and promotion decision. Keep failed hypotheses in the record.
6. Update current status and this short roadmap. Link completed work through the
   research catalogue rather than appending another results section to the README.

## Completed work and longer-term questions

The [December consolidation](RESEARCH_CONSOLIDATION_2026_12_02.md),
[research history](RESEARCH_HISTORY.md), and [catalogue](research/README.md) preserve
completed iterations. Existing research protocol versions remain independent of
software release numbers; they do not need retrospective renumbering.

Deeper composition, hidden-context discovery, encoder training feedback, broader
planning, and further performance optimization remain research questions. They
are not commitments in the immediate sequence above.
