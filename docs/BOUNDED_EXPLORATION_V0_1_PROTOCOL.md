# Bounded exploration v0.1 — frozen evaluation protocol

Recorded on **25 December 2026**, before implementing or running this campaign.
This is milestone 1 of the [roadmap](PROJECT_MILESTONES.md). Research only;
native behavior and existing revision defaults are unchanged.

## Question and mechanism

Can repeated unanswered queries initiate useful discovery while preserving
counterexample repair and unaffected knowledge?

Extend the existing positive, single-stratum revision controller. An exploration
request depends on predictions and query identities, before consuming the current
labels. Count at most one abstention per target symbol per episode. Request a
cycle after four abstaining episodes among the last eight queried episodes.
Starts for a target must be at least 16 stream steps apart. Only one exploration
cycle runs at a time; ties use symbol order. Missing outcomes supply no evidence
and, in this bounded labeled-episode interface, no new queried episode.

Each cycle collects four proposal episodes and then four disjoint validation
episodes for its target. Include all available target labels in those blocks,
including negative labels and previously answered queries. Freeze candidates
before collecting validation. Existing search bounds, positive-rule semantics,
and the single predictive stratum remain in force. Validate additions against
the retained portfolio: at least two correct predictions, zero explicit errors,
and marginal validation-loss reduction exceeding 0.1 per syntax unit. Previously
covered answers earn no marginal reward. Score every episode before admission.

Counterexample suspension takes priority. Cancel exploration involving a target
that enters repair; its consumed allowance is not refunded. Separate repair and
exploration allowances prevent exploration from exhausting repair's budget.
No negative heads, hidden-context invention, sensor diagnosis, or automatic
native-memory writeback are introduced.

## Fixed allowances and comparisons

All adaptive methods use two counterexamples in the last four applicable labeled
episodes, four-plus-four repair blocks, and these identical allowances per run:

| Resource | Allowance |
| --- | ---: |
| Stream episodes | 96 |
| Facts / labeled queries per episode | 16 / 8 |
| Repair discovery calls | 8 |
| Exploration discovery cycles | 6 |
| Examined subsets and outcome pairings per discovery call | 10,000 |
| Candidate motif size | 2–3 atoms |

Compare four methods on identical initial evidence and streams:

- **Frozen:** retain the initial rules without revision or exploration.
- **Revision only:** the existing counterexample mechanism with the stated cap.
- **Abstention-triggered:** revision plus the trigger above.
- **Periodic:** the same repair and admission machinery, with exploration every
  16 steps over all currently queried targets not in repair. Its phase is
  `seed % 16`; it does not inspect future labels or borrow adaptive timing.

These are matched **allowances**, not artificially equal amounts of work.
Report actual calls, examined candidates, incomplete/cancelled cycles, and
validation rounds separately. Frozen and revision-only policies can leave their
exploration allowance unused. Do not infer equal runtime from equal allowances.
Initial training and validation are shared and reported separately.

## Worlds and evidence separation

Use three supplied relational shapes: a directed chain, a shared-subject fork,
and a reversed chain. Entities and primitive symbol names are anonymized per
seed; disconnected nuisance facts and fact order vary. Each episode has a target
query and an unaffected positive query. A unary observed marker determines a
narrow target law. Four discovery and four validation episodes initialize rules;
all subsequent entity/fact/episode IDs are fresh.

Run these eight conditions, each for 96 episodes:

| Condition | Target law |
| --- | --- |
| Stationary broad | Always positive |
| Stationary narrow | Positive only with the marker |
| Broadening | Narrow, then always positive |
| Narrowing | Broad, then marker-dependent |
| Recurrence | Narrow, broad, narrow, broad |
| Complete reversal | Broad, then always negative |
| Noisy broadening | Broadening with independently flipped target labels at probability 0.1 |
| No signal | Independent fair target labels; no target rule supplied initially |

The first change is at zero-based episode `13 + 8 * (seed % 3)`. Recurrence changes
again 24 and 48 episodes later. Marker presence alternates; the unaffected query
never changes. Noise-only initialization retains only the unaffected rule and
does not prefit a target rule. Score against the observed target labels; latent
clean labels and change positions are evaluator data and never reach the learner.

Use seeds 0–1 for implementation fixtures only. The final campaign uses seeds
100–105 for every shape/condition: 144 cases, four policies each. Those seeds
have not been run when this document is frozen. Do not tune parameters from
their results. Future changes require a new protocol and new evaluation streams.
Seeds vary realizations of these declared families, not arbitrary external laws.

## Measurements and decision

Report correct, wrong, abstained, and `loss = 2 * wrong + abstained`, both overall
and separately for the changing and unaffected targets. Record learning-cycle
evidence IDs and admission events. Check budgets, pre-update scoring, validation
separation, unchanged unaffected rules, and transactional failure behavior in
regression tests. Preserve the previous revision campaign's results.

Measure complete controller-step wall time, including proof evaluation, copying,
mining and selection. Exclude fixture generation and reporting. Measure retained
Python object-graph bytes at initialization, every eight episodes, and the end,
including histories, evidence IDs, audit state, and pending candidates. The maximum
of these samples is not peak allocation or RSS. Timing is descriptive on the
recorded environment; no general speedup claim is an acceptance criterion.

The experiment earns a positive milestone result only if:

1. Every correctness, resource-bound, and legacy-regression check passes.
2. Clean broadening improves correct answers and loss over revision-only in
   each shape's seed mean, without additional wrong answers.
3. Aggregate clean-broadening loss is no greater than periodic's at the same
   allowances. A failure here is retained rather than changing its schedule.
4. Stationary and narrowing controls introduce no extra errors relative to
   revision-only; unaffected queries stay correct throughout all conditions.
5. In each of noisy broadening and no-signal controls, the additional target
   error rate over revision-only is at most two percentage points.

Publish every condition and gate, including negative outcomes. Passing supports
this bounded mechanism and progression to an integrated episode; it does not
promote native behavior or establish general sample efficiency. Failure completes
the experiment but leaves the relevant milestone acceptance criterion open.
