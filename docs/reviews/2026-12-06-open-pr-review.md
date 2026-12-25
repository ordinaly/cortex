# Open PR review — 6 December 2026

Reviewed against `main` at
[`1d24caf`](https://github.com/ordinaly/cortex/commit/1d24cafee4b59705b3dfc250f1a48e39dbeb4447).
The only open PRs were #92 and #95; neither had review threads or a milestone.
This review does not merge, close, or change either branch.

Rechecked on **23 December 2026**: main and both PR heads are unchanged.

| PR | Reviewed head | Merge against this baseline | Recommendation |
| --- | --- | --- | --- |
| [#92: OWR-B characterization](https://github.com/ordinaly/cortex/pull/92) | `0ea69b23d3aaaf256c4e58c34c6baf5129df674a` | Three conflicting files | Port useful unique comparisons onto current fixtures, then supersede the old PR |
| [#95: Closed-loop tuning](https://github.com/ordinaly/cortex/pull/95) | `ad8a2b92e338bc376a29d650829b51041c3bda3f` | Clean local merge | Finish the result record and current integration checks; keep default promotion explicit |

## PR #92: reconcile the experiment, not just the merge markers

The branch contains a different OWR-B characterization from the version that
subsequently landed on `main`. `git merge-tree` reports conflicts in:

- `research/open_world_robustness_b_campaign.py` — independently added campaigns;
- `research/open_world_robustness_world.py` — incompatible fixture changes;
- `tests/test_open_world_robustness_b.py` — independently added expectations.

Current `main` has the harder `boundary-collision-v2` fixture: stale evidence is
concentrated near regime transitions. Its shared world generator also contains
later Stage-C schema/outcome separation. Taking the older branch's whole file
would discard later work.

The PR still has potentially useful distinct contributions: a Cortex-only
duplicate-removal ablation, event-time recent-five voting, an oracle ceiling,
boundary/early/settled/stable partitions, and separate novel/recurrence latency
summaries. Main already has event-time replay and recent-seven vote comparisons,
so these are complementary experiments, not missing copies of the same result.

Recommended completion:

1. Start the reconciliation from current `main`; retain its Stage-B and Stage-C
   fixtures and existing comparisons.
2. Port only the additional comparisons that answer a distinct question. If
   checkpoints or workloads change, give the fixture/protocol an explicit new
   version and retain the old results.
3. Test provenance handling, event-time use, all transition partitions, and
   absence of Stage-C regressions. Re-run the affected development campaign;
   do not mix numbers from different fixtures.
4. Land the reconciled work, then close #92 with a link to its replacement and
   the disposition of any intentionally dropped comparison. Keep the branch
   history available.

[Historical CI](https://github.com/ordinaly/cortex/actions/runs/35694042205) and
the [OWR-B preflight](https://github.com/ordinaly/cortex/actions/runs/35694042374)
passed at the PR head. They do not validate a conflict resolution against main.
The current fixture is documented in the
[OWR-B/C/D characterization](../OPEN_WORLD_ROBUSTNESS_BCD_DEVELOPMENT.md).

## PR #95: recover and publish the guard result

The PR body still describes initial tuning infrastructure. Its twelve commits
also add a confirmation panel, an optional temporal-disorder execution guard,
tests, and dedicated workflows. The three protocol documents record two earlier
rejected static-policy stages. The guard remains disabled by default with
`temporal_guard_threshold=None`; no selected policy is automatically promoted.

The hosted guard workflow completed a frozen 36-candidate tuning grid on eight
OWR-B development worlds, then compared three finalists, recurrence-only, and
baseline on a separate 20-world-per-stage development panel. The runner selected
`guard-d0.25-t0.50`: decay 0.25, threshold 0.50, recurrence minimum history 3,
with the global foreground regime policy unchanged.

| Validation measure | v0.1 baseline | Selected guard |
| --- | ---: | ---: |
| Wrong answers in 960 transition queries | 106 | 75 |
| Correct answers in those queries | 247 | 267 |
| Abstentions in those queries | 607 | 618 |
| OWR-A trap coverage | 83.75% | 87.50% |
| OWR-D query coverage | 76.92% | 76.15% |

The transition wrong-answer rate is 70.75% of baseline, below the declared 75%
gate, with more correct answers. All stated promotion gates passed for this
candidate; a threshold-0.75 candidate produced the same recorded counts.
This is development selection/validation, not an official OWR result or an
untouched final estimate after selecting among finalists. OWR-E was not used.

Evidence: [guard run 35836609490](https://github.com/ordinaly/cortex/actions/runs/35836609490),
job `107101472941`, artifact `10739148497`, at the reviewed PR head. The
[recovered result JSON](pr-95-temporal-guard-result.json) preserves the report
emitted by that job, including all candidate parameters, validation counts, and
selection decisions. It is an archived result, not a new run. The hosted artifact
was marked to expire on 22 December 2026.

Recommended completion:

1. Update the PR title/body and add a result document covering rejected static
   tuning, confirmation, the guard result, its exact source commit, and limits.
   Link the recovered guard report below and preserve any other available
   machine-readable reports with their provenance.
2. Rebase or merge current main and run current native/Python CI. Move full
   tuning grids to deliberate campaign runs; keep routine PR checks focused on
   the contract and small deterministic fixtures.
3. Land reviewed infrastructure and the optional guard without silently changing
   global defaults. Decide separately whether the selected candidate should be
   exposed as a named opt-in policy or receive a new prospective promotion test.
4. Record the outcome in the iteration milestone and current status, then merge
   only the reviewed final scope.

## Verification scope

- Main's [hosted CI](https://github.com/ordinaly/cortex/actions/runs/47616867636)
  passed at the recorded baseline.
- #95's [head CI](https://github.com/ordinaly/cortex/actions/runs/35836609360),
  tuning, confirmation, and guard workflows all completed successfully.
  Scientific acceptance was checked in the guard report, not inferred from CI.
- A temporary merge of #95 into the recorded main baseline was conflict-free.
  **29 focused Python tests passed** across the closed loop, its campaign,
  regime plasticity, and OWR-B/C/D behavior.
- One additional native-capacity test could not run because the local Rust
  extension was not installed; it was explicitly excluded from the passing run.
  No local Rust rebuild or full tuning campaign was performed.
- #92 was reviewed by source comparison and a merge-conflict check. No resolved
  integration tree exists yet, so no claim of integrated test success is made.

These findings belong to the exact recorded heads. Recheck changes to either PR
before acting on the recommendation.

Follow-up, 25 December: the [#95 integration record](../CLOSED_ARTICULATION_LOOP_V0_2_RESULTS.md)
documents the result publication, guard/report corrections, and current checks.
The subsequent [#92 reconciliation](../OPEN_WORLD_ROBUSTNESS_B_METADATA_V3_RESULTS.md)
retains main's fixture and adds matched controls and censored latency reporting
within the original PR. The historical findings above remain tied to their heads;
the newer result records own the completed scope.
