# Cortex

**Cortex is an experimental learner that builds and revises a compact world model
from a stream of structured observations.** It asks what persists, what relates,
what has changed, and when the evidence is insufficient to decide.

> Explain new evidence with the smallest structural change that future evidence
> can justify.

For example, two objects can move, cross, or briefly disappear while retaining
their identities. Their relationships can change without replacing everything
Cortex has learned about them.

## What is implemented

- **Rust runtime:** persistent identity, simultaneous binding, sparse relation
  evidence, bounded memory, and predictive regimes that adapt, recur, split,
  or merge. Insufficient evidence or capacity remains explicit.
- **Python research modules:** typed relational composition, pattern discovery,
  rule revision, question selection, and a model-neutral perception interface.
  These mechanisms have separate experimental contracts and validation.

The modules are not yet one complete perception-to-learning system. In particular,
accepted perception relations do not automatically reach the rule learner.
Published demonstrations use controlled fixtures; natural-video performance and
broader external generalization remain to be established.

Cortex can receive features from a neural encoder. It does not require a language
model to own its memory or perform the native state transition.

## Try a small example

From a checkout, with Python 3.11 or later:

```bash
python research/pattern_discovery_demo.py
```

This research demo discovers a relation pattern and tests it on unseen entities.
It also shows the rule failing after the world changes. It needs no native build.
See [Getting started](docs/GETTING_STARTED.md) to install the Rust-backed package,
run the runtime, or execute tests.

## Explore the project

| I want to… | Start here |
| --- | --- |
| Understand the idea visually | [Project presentation](docs/presentations/cortex-project-overview-2026-12-02/README.md) |
| Find the right documentation | [Documentation guide](docs/README.md) |
| Understand how Cortex works | [Architecture](docs/ARCHITECTURE.md) |
| See what works and what is missing | [Current status](docs/PROJECT_STATUS.md) |
| Follow the next iterations | [Roadmap and milestone workflow](docs/PROJECT_MILESTONES.md) |
| Examine an experiment or reproduce a result | [Research catalogue](docs/research/README.md) |

Software releases, executable specifications, and experiment versions are
independent; see [Versioning](docs/VERSIONING.md). Research success does not
silently change the native behavioral contract.

## License

[Apache 2.0](LICENSE). Original author and project creator:
**Arnold von Bauer-Gauss**. See [NOTICE](NOTICE) and [AUTHORS.md](AUTHORS.md).
