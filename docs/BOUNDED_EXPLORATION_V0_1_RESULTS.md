# Bounded exploration v0.1 — results

Recorded **28 December 2026** for [#119](https://github.com/ordinaly/cortex/pull/119).
**Mixed result: useful recovery, two acceptance gates failed. Milestone 1 remains
open.** Native behavior and existing revision defaults are unchanged.

The [protocol](BOUNDED_EXPLORATION_V0_1_PROTOCOL.md) was published at
[`c6bd06a`](https://github.com/ordinaly/cortex/commit/c6bd06ae3bc146eef59f9a9ca2aec36679edcd08)
before implementation. The evaluated implementation is
[`61cfe2a`](https://github.com/ordinaly/cortex/commit/61cfe2a9dd3d35faca64c1f5b61d923b021db237).
All 144 cases ran: eight conditions, three relational shapes, six seeds, and four
policies. Parameters were not changed after evaluation.

## What improved

Mean counts per run, for the 96 changing-target queries in clean broadening:

| Policy | Correct | Wrong | Abstained | Discovery calls |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 48.00 | 0 | 48.00 | 0 |
| Revision only | 48.00 | 0 | 48.00 | 0 |
| Abstention-triggered exploration | 78.33 | 0 | 17.67 | 2.33 |
| Periodic exploration with repair | 79.17 | 0 | 16.83 | 6.00 |

The new trigger recovered previously unanswered positive cases without adding
errors in this condition. Each shape's seed mean improved over revision-only.
Periodic exploration still recovered slightly more answers. The smaller search
count is a measured trade-off, not grounds to waive the frozen quality gate.

All methods answered the 96 unaffected queries correctly in every case and
preserved their original supporting rule IDs.

## Full comparison

Mean changing-target loss, `2 * wrong + abstained`; lower is better:

| Condition | Frozen | Revision only | Abstention-triggered | Periodic |
| --- | ---: | ---: | ---: | ---: |
| Stationary broad | 0 | 0 | 0 | 0 |
| Stationary narrow | 48 | 48 | 48 | 48 |
| Broadening | 48 | 48 | 17.67 | 16.83 |
| Narrowing | 74 | 43 | 43 | 43 |
| Recurrence | 48 | 48 | 36.67 | 36.67 |
| Complete reversal | 150 | 77 | 77 | 77 |
| Noisy broadening | 58.11 | 55.33 | 42.17 | 44.00 |
| No signal | 96 | 96 | 95.83 | 95.83 |

The no-signal row must not be read as a useful learning result. Across its 1,728
target queries, the trigger produced **52 correct, 49 wrong, and 1,627 abstentions**.
Its additional target error rate over revision-only was **2.84 percentage points**,
exceeding the frozen two-point limit. Repeated small validation batches can admit
chance regularities; the current admission heuristic does not control that risk.
In noisy broadening, the corresponding additional rate was 1.85 points and passed.
These are descriptive finite-fixture results, without confidence guarantees.

| Acceptance check | Outcome |
| --- | --- |
| Correctness, legacy behavior, resource bounds, evidence separation | Pass |
| Clean-broadening improvement in all three shapes | Pass |
| Clean-broadening loss no greater than periodic | **Fail** |
| Stationary/narrowing error controls and unaffected knowledge | Pass |
| Additional noise/no-signal error rate at most two points each | **Fail: no signal** |

## Costs and reproducibility

Means across all 144 cases; timing covers all 96 controller steps per run.

| Policy | Discovery calls | Examined subsets/pairings | Step time | Final retained state |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 0 | 0 | 0.46 s | 43,034 bytes |
| Revision only | 1.37 | 72.97 | 0.97 s | 64,891 bytes |
| Abstention-triggered | 5.01 | 267.47 | 1.30 s | 80,419 bytes |
| Periodic | 7.96 | 488.17 | 2.16 s | 98,217 bytes |

Allowances are identical; actual expenditure is not. State includes retained
histories, evidence IDs, audit events and pending candidates. The report also
retains sampled maxima, incomplete cycles and cancellation counts. These are
Python object-graph bytes, not peak allocation or RSS. Timing is one recorded
environment and does not establish a general speedup. Initial evidence and
discovery work are shared and recorded separately.

- [Full report](../research/data/bounded_exploration_v0_1.json): every case,
  admission/evidence records, costs, fingerprints, parameters and source hashes.
- **96 focused Python tests passed**, including 22 new exploration tests.
- Every metric of the previous rule-revision campaign reproduced exactly.
- [Hosted CI](https://github.com/ordinaly/cortex/actions/runs/52351121418) passed
  Rust, Python 3.11/3.13, wheel, version/audit and Markdown checks on the evaluated
  implementation. Source hashes and the complete frozen case grid were verified.

Reproduce with `python research/bounded_exploration_campaign.py --output report.json`.
The manual workflow runs the same command. Scientific gate failure is recorded in
the report; a successful command or CI run is not scientific acceptance.

## Disposition

Keep the mechanism opt-in. The original revision controller still has no
abstention trigger; `research/bounded_exploration.py` provides `ExploringLanguage`
with explicit policy and separate allowances. Its interface still requires
caller-supplied labeled episodes and positive rules.

Before declaring milestone 1 complete, address false discoveries from repeated
searches and unproductive retries. Freeze any revised admission/trigger policy
and its comparison against periodic exploration before using fresh evaluation
streams. Do not retune against these seeds. The connected perception-to-revision
episode remains the next milestone after that acceptance decision.
