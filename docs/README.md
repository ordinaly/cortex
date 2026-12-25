# Cortex documentation

Start with the [project README](../README.md) or the
[visual presentation](presentations/cortex-project-overview-2026-12-02/README.md).
Then choose the question you want to answer.

## Read and use Cortex

| Question | Document |
| --- | --- |
| How do I install it and run an example? | [Getting started](GETTING_STARTED.md) |
| How do identity, relations, memory, and reasoning fit together? | [Architecture](ARCHITECTURE.md) |
| What is implemented, experimental, or still missing? | [Current status](PROJECT_STATUS.md) |
| What should we complete next? | [Roadmap and milestones](PROJECT_MILESTONES.md) |
| How was the older PR stack consolidated? | [#92 reconciliation result](OPEN_WORLD_ROBUSTNESS_B_METADATA_V3_RESULTS.md), [#95 integration result](CLOSED_ARTICULATION_LOOP_V0_2_RESULTS.md) |

## Inspect the implementation and evidence

| Need | Reference |
| --- | --- |
| Native matching, memory, refinement, uncertainty, and snapshots | [Native runtime reference](architecture/NATIVE_RUNTIME.md) |
| Required release behavior | [Behavioral contract](V1_CONTRACT.md) |
| Software, specification, and protocol version rules | [Versioning](VERSIONING.md) |
| A particular research mechanism, protocol, or result | [Research catalogue](research/README.md) |
| Earlier experiments and retained negative results | [Research history](RESEARCH_HISTORY.md) |
| What the December integration included | [2 December checkpoint](RESEARCH_CONSOLIDATION_2026_12_02.md) |

The immutable Python specification is in
[`reference/v0_9_5/`](../reference/v0_9_5/). Native source lives in
[`crates/`](../crates/), Python interfaces in [`python/cortex/`](../python/cortex/),
and research implementations in [`research/`](../research/).

## How to read the evidence

A protocol defines an experiment; a result reports what happened under that
protocol. A historical report can remain useful after its implementation or
proposed next step has been superseded. The current status and roadmap pages
are the entry points for present decisions.

Distinguish a development result, an evaluation on untouched data, a successful
software test, and promotion into the native contract. A green workflow means
its checks completed; a research runner may correctly finish after rejecting
its candidate.

## Keep the documentation small

- Keep the README focused on purpose, scope, a runnable example, and navigation.
- Keep present capabilities in status and pending work in the roadmap.
- Give each mechanism one primary explanation; link to its protocol and results.
- Put implementation detail in the runtime reference or the relevant module report.
- Track an iteration with a GitHub milestone and its issues/PRs. Close it with
  evidence and a disposition, including rejection when appropriate.
- Preserve protocols, result data, failed experiments, and the frozen reference.
  Remove superseded instructions and duplicated summaries from the active guides.
- Run `python scripts/check_markdown_integrity.py` after documentation changes.
