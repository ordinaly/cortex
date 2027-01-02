# Cortex architecture

Cortex maintains a revisable world model from structured evidence. Persistent
identity, relation evidence, historical recall, and predictive rules are distinct
responsibilities. The implementation contains a native runtime and separately
validated Python research mechanisms.

For present implementation status, see [Current status](PROJECT_STATUS.md).
For equations, configuration semantics, and detailed native behavior, see the
[Native runtime reference](architecture/NATIVE_RUNTIME.md).

## The native state transition

```mermaid
flowchart TD
    O["Structured observations"] --> A["Identity and simultaneous binding"]
    A --> G["Sparse relation and causal evidence"]
    G --> S["12-dimensional structural summary"]
    S --> M["Bounded historical memory"]
    S --> C["Continual predictive regimes"]
    C --> D{"Evidence supports a change?"}
    D -->|"Yes"| U["Adapt, reactivate, split, merge, or create"]
    D -->|"Insufficient evidence or capacity"| N["Maintain or remain unresolved"]
```

A single `CortexRuntime.step(...)` call performs this transition in Rust.
It accepts detection vectors and optional relation, intervention, and outcome
observations. It returns bindings, graph changes, memory information, predictions,
and structural diagnostics through the Python/PyO3 interface.

Historical memory and continual reasoning consume the same summary independently.
A compressed historical reconstruction does not feed back into the active
reasoner. The 12-D vector is a compact runtime interface; it does not encode all
the typed relations and proof dependencies used by the research modules.

## Identity and relations

**Identity** is supported by feature evidence across observations. Articulation
scores allowed transformations of existing prototypes, weights unreliable
features less, and matches all detections jointly. The assignment is injective
within a frame: two simultaneous detections cannot become the same entity.
New identities compete with reuse, subject to explicit capacity limits.

The native nuisance family uses cyclic feature-coordinate shifts. These shifts
are meaningful only for appropriate features; arbitrary neural embeddings should
use a justified configuration, usually identity-only matching.

**Relations** have two different representations:

| Representation | Meaning |
| --- | --- |
| Native sparse graph | Generic pairwise relation evidence and separately directed intervention-sensitive causal evidence |
| Python knowledge and composition layers | Typed relations with named roles, contexts, sources, symbol versions, and explicit derivations |

A provider's confidence score is not proof of a relation. Temporal succession is
not automatically causal evidence. The articulated causal research estimator
requires intervention/control support and can report that support is unavailable.

## Memory and structural change

| State | Purpose | Important boundary |
| --- | --- | --- |
| Entity prototypes | Preserve identity and feature reliability | A display name is separate evidence |
| Relation evidence | Accumulate support and track dependencies | Missing support is not a negative fact |
| Historical prototypes | Recall similar past articulation states within a budget | Approximation cannot rewrite active state |
| Predictive regimes | Explain outcomes; adapt, recur, split, and merge | A proposed split needs prospective predictive support |
| Research accordion memory | Fold distinctions and reopen them using retained witnesses | Its byte accounting and recall contract differ from native memory |

Cortex prefers local adaptation and known recurrence when they explain the
observations. Persistent novelty may justify new structure. Exhausted capacity
or conflicting evidence must remain visible as uncertainty or budget pressure.
See the [behavioral contract](V1_CONTRACT.md).

## Learning through the research modules

The consolidated modules support the following operations. This is a map of
available components, not a claim that one controller already connects them all.

| Component | Responsibility | Primary explanation |
| --- | --- | --- |
| Perception adapter | Bind feature observations to identities; preserve names and directed proposals separately | [Perception](CORTEX_PERCEPTION_ADAPTER_V0_1.md) |
| Possibility geometry | Maintain and update supplied competing explanations | [Finite possibility model](CORTEX_POSSIBILITY_GEOMETRY_V0_1.md) |
| Question selection | Choose among supplied probes under acquisition budgets | [Question learning](CORTEX_QUESTION_LEARNING_V0_2.md), [selective training](CORTEX_SELECTIVE_TRAINING_V0_3.md) |
| Typed composition | Preserve roles, contexts, alternative proofs, and retraction | [Composition](CORTEX_COMPOSITIONAL_LANGUAGE_V0_1.md) |
| Pattern discovery | Propose bounded recurring motifs and validate predictive rules | [Discovery](CORTEX_PATTERN_DISCOVERY_V0_1.md) |
| Rule revision | Quarantine implicated rules and validate replacements on later evidence | [Revision](CORTEX_RULE_REVISION_V0_1.md) |
| Bounded exploration | Opt-in discovery after repeated abstention, with separate repair allowance and fresh marginal validation | [Frozen exploration protocol](BOUNDED_EXPLORATION_V0_1_PROTOCOL.md) |
| Closed articulation loop | Connect foreground structure, bounded research memory, and guarded reactivation | [Closed loop](CLOSED_ARTICULATION_LOOP_V0_1.md) |

```mermaid
flowchart TD
    P["Perception proposals"] --> A["Explicit caller acceptance"]
    A --> K["Knowledge statements"]
    K -.->|"Integration still required"| E["Episodes and observed outcomes"]
    E --> D["Discover candidate rules"]
    D --> V["Validate on later episodes"]
    V --> R["Active rules and proof dependencies"]
    R --> Q["Predict before observing the answer"]
    Q -->|"Proof-backed counterexample"| X["Quarantine implicated rules"]
    X --> V
    Q -->|"Repeated abstention, opt-in"| B["Bounded exploration"]
    B --> D
```

Episode boundaries, primitive types, observed outcomes, and acceptance decisions
still come from the caller. The original revision monitor responds only to
counterexamples. The opt-in exploration controller can also initiate discovery
from repeated abstention; its trigger and acceptance gates have a separate
protocol. The [roadmap](PROJECT_MILESTONES.md) owns the remaining integration work.

## Engineering choices

| Choice | Why it exists | Cost or constraint |
| --- | --- | --- |
| Rust state transition, Python research | Keep native execution efficient while testing mechanisms independently | Research code needs explicit promotion |
| Frozen executable reference | Detect semantic drift during implementation and optimization | New semantics require a new specification |
| One coarse PyO3 call | Avoid crossing the language boundary for each internal operation | Public inputs and outputs need a stable contract |
| Sparse graph and explicit budgets | Allocate represented evidence and expose capacity limits | Boundedness must be checked per layer |
| Prospective validation and abstention | Avoid accepting distinctions solely because they fit past data | More evidence may be needed before answering |
| Provenance and alternative proofs | Retract affected conclusions while retaining independent support | Retained evidence and computation have real costs |

The **Logical Processing Unit (LPU)** performs exact local operations on supplied
values and relations. It owns no persistent world model and does not automatically
write its answers back into memory. See [Autonomous core and LPU](AUTONOMOUS_CORE_LPU_V0_1.md).

The five-operator research overlay uses distinguishability, temporal transport,
causal influence, valuation, and integration. These are typed computational
operators, not biological neurons. See [Five-operator articulation](FIVE_OPERATOR_ARTICULATION_V0_1.md).

## Where to find the code

| Path | Responsibility |
| --- | --- |
| [`crates/cortex-articulation/`](../crates/cortex-articulation/) | Identity, reliability, transforms, and matching |
| [`crates/cortex-graph/`](../crates/cortex-graph/) | Sparse relation and causal evidence |
| [`crates/cortex-memory/`](../crates/cortex-memory/) | Bounded historical memory |
| [`crates/cortex-core/`](../crates/cortex-core/) | Continual predictive regimes and refinement |
| [`crates/cortex-runtime/`](../crates/cortex-runtime/) | Composed native transition and snapshots |
| [`crates/cortex-python/`](../crates/cortex-python/) | PyO3 boundary |
| [`python/cortex/`](../python/cortex/) | Ingestion, perception, knowledge, controllers, and research interfaces |
| [`research/`](../research/) | Experiments and reference mechanisms |

Research becomes native behavior only after its semantics are frozen and
appropriate differential, resource, and performance checks pass. A successful
synthetic demonstration does not establish broad real-world generalization.
