# Native runtime reference

This reference explains the native `v1.0.0-rc.2` behavior and its relationship to
the frozen `spec-v0.9.5` contract. Start with the shorter
[architecture overview](../ARCHITECTURE.md) for the complete project map.
Research mechanisms and results are indexed separately in the
[research catalogue](../research/README.md).

The descriptions below are retained from the native implementation guide;
they do not imply promotion of later research mechanisms.

## What "articulation" means in Cortex

Articulation is the process of turning raw feature vectors into persistent, structured entities.

Suppose a frame contains detections

```math
x_1,\ldots,x_k \in \mathbb{R}^d.
```

Cortex must decide whether each detection corresponds to:

- an existing persistent entity;
- an existing entity under an allowed nuisance transformation;
- or a genuinely new entity.

At the same time it learns which feature dimensions are trustworthy and which nuisance transformations are consistently supported by evidence.

The stable implementation uses **cyclic coordinate shifts** as its native nuisance group. This is deliberately a simple, auditable transformation family. External adapters should only expose transformation families whose semantics are justified by the observations; identity-only matching is the conservative default for arbitrary latent coordinates.

---

## Entity prototypes and reliability

Every persistent entity stores running evidence including:

- accumulated aligned feature values;
- observation count;
- most recent raw observation;
- per-feature anomaly evidence;
- a prototype vector;
- a per-feature reliability vector;
- a per-feature discrete noise state.

For entity $e$, the prototype is the running aligned mean:

```math
\mu_e(f)
=
\frac{1}{n_e}
\sum_{t \in e}
x_t^{\text{aligned}}(f).
```

Feature reliability is derived from anomaly evidence. A feature repeatedly behaving like unexplained noise is downweighted during matching.

The matching distance is a weighted mean squared error:

```math
d_w(x,y)
=
\frac{
\sum_f w_f(x_f-y_f)^2
}{
\sum_f w_f
}.
```

This matters because identity should not depend equally on dimensions that the system has learned are unstable.

---

## Nuisance transformations

For an existing entity $e$, Cortex evaluates the observation against transformed versions of the prototype:

```math
g\cdot\mu_e,
\qquad
g\in G.
```

For each candidate transformation,

```math
c_g
=
d_w(x,g\cdot\mu_e).
```

The best transform determines the hard alignment used for the state update, but Cortex also computes a soft transform-evidence distribution:

```math
q(g)
=
\frac{
\exp(-\beta c_g)
}{
\sum_h \exp(-\beta c_h)
}.
```

So the architecture distinguishes:

- **the selected alignment** used operationally;
- **the distribution of evidence over alignments** used for nuisance-structure learning.

---

## Global simultaneous binding

A subtle but important constraint is that Cortex does not greedily bind detections one at a time.

It builds a cost matrix for the complete frame and solves a rectangular Hungarian assignment problem.

```mermaid
flowchart TD
    D["Frame detections — x1 ... xk"]
    E["Existing entities — e1 ... en"]
    T["Evaluate allowed transforms — weighted MSE"]
    C["Cost matrix — existing entities + spawn columns"]
    H["Hungarian assignment"]
    B["Injective bindings — one entity per detection within frame"]
    S["Spawn new entity — when matching cost exceeds gate"]

    D --> T
    E --> T
    T --> C
    C --> H
    H --> B
    H --> S
```

Spawn columns are added to the assignment matrix. Therefore "create a new identity" participates in the same optimization as "reuse an existing identity."

The resulting binding must be **injective within the frame**: two simultaneous detections cannot be assigned to the same persistent entity.

This avoids a common tracking failure where locally plausible greedy matches become globally inconsistent.

### Entity confidence and the attractor interpretation

It is useful to interpret a persistent entity prototype as an **attractor-like
center** in articulation space. The current native implementation does not,
however, expose a single scalar such as "entity confidence = 0.87."

For an existing entity $e$, the articulation layer already computes a
transformation-minimized matching cost of the form

```math
d_e(x)
=
\min_{g\in G}
d_w\!\left(x,g\cdot\mu_e\right).
```

The selected entity is determined by the **global assignment problem**, with
new-entity spawn columns competing against existing entities. Therefore the
effective basin of an entity is defined jointly by:

- its prototype $\mu_e$;
- its per-feature reliability weights;
- the currently admissible nuisance transformations;
- competing entity prototypes;
- the current spawn gate;
- simultaneous injectivity constraints from the rest of the frame.

The implementation already retains several uncertainty-related signals:

| signal | current meaning | publicly exposed? |
|---|---|---|
| entity matching cost | geometric fit to an entity under its best transform | not in `ArticulationRead` |
| transform evidence $q(g)$ | uncertainty over nuisance alignment for a chosen entity | internal `BindingResult` |
| per-feature reliability | stability of each feature dimension for an entity | snapshot |
| subgroup evidence margin | confidence that one nuisance subgroup is better supported than the runner-up | yes |
| observation count / history | temporal support accumulated by an entity | internal state |

So Cortex currently has **evidence for confidence**, but no calibrated
entity-identity confidence scalar.

A natural future quantity is an **attractor-separation margin**. If $e^*$ is
the chosen entity and $d_{\mathrm{alt}}$ is the best competing explanation
(other entity or spawn), then

```math
\Delta_e
=
d_{\mathrm{alt}}
-
d_{e^*}.
```

Large positive $\Delta_e$ means the selected attractor basin is well separated;
a value near zero means the observation lies close to a decision boundary.

Because binding is solved jointly with the Hungarian assignment, the most
rigorous confidence would use **global assignment regret**:

```math
\Delta_{\mathrm{global}}
=
C_{\mathrm{best\ alternative\ assignment}}
-
C_{\mathrm{optimal\ assignment}}.
```

That quantity respects simultaneous competition between detections, whereas a
simple row-wise margin is only an approximation.

Neither margin should automatically be called a probability. To obtain a
probability such as $P(\text{identity correct}\mid\text{evidence})$, Cortex
would need calibration against held-out identity outcomes.

---

## Learning the active nuisance subgroup

Cortex does not automatically prefer maximal invariance.

It accumulates transformation evidence and compares candidate transformation groups. A candidate is rewarded when its member transformations consistently explain observations, with evidence normalized by group size.

The active subgroup is used only when evidence has become sufficiently decisive. Otherwise Cortex remains conservative and retains the larger candidate set.

The runtime exposes both:

- the selected subgroup;
- a **subgroup evidence margin** representing confidence in that choice.

This is architecturally important:

> invariance itself is learned under evidence rather than treated as a free simplification.

---

## Residual and noise state

After alignment, Cortex computes the residual between the aligned observation and the entity prototype.

Per feature, repeated large residuals accumulate evidence that the dimension behaves like noise. Repeated small residuals accumulate evidence that it reflects stable structure.

The native discrete states are conceptually:

| State | Interpretation |
|---|---|
| structure-supported | residuals are persistently small |
| unresolved | insufficient or ambiguous evidence |
| noise-supported | residuals are persistently anomalous |

The public articulation vector does not expose every feature state separately. Instead it exposes the **fractions** of feature coordinates currently in these categories.

---

## Why the graph is sparse

If Cortex tracks $N$ entities, a naïve relation system allocates all

```math
O(N^2)
```

possible pairs.

The native graph does not.

A relation or causal cell is created only after the stream supplies evidence for that pair.

```mermaid
flowchart TD
    A["Potential entity pair"]
    B{"Has the stream supplied evidence?"}
    C["No graph cell allocated"]
    D["Allocate sparse evidence cell"]
    E["Update sufficient statistics"]
    F["unresolved / active / absent or null"]

    A --> B
    B -->|"no"| C
    B -->|"yes"| D
    D --> E
    E --> F
```

Worst-case storage can still become quadratic if evidence genuinely touches every pair. The important guarantee is narrower:

> Cortex does not pay quadratic storage merely because the pairs are theoretically possible.

---

## Relation evidence

Undirected relation cells maintain Beta-style sufficient statistics.

Conceptually, after binary observations $y \in \{0,1\}$,

```math
a \leftarrow a+y,
\qquad
b \leftarrow b+(1-y).
```

The posterior mean is

```math
\hat p
=
\frac{a}{a+b}.
```

After a minimum number of exposures, configured thresholds classify the pair as:

- **active**;
- **absent**;
- or **unresolved**.

Until enough evidence exists, the graph explicitly remains unresolved.

---

## Intervention-sensitive causal evidence

Directional causal cells distinguish observations collected:

- when a source entity was the declared intervention source;
- from matched control observations.

Each directed pair stores separate Beta-style sufficient statistics for intervention and control.

If

```math
p_{\text{do}}
=
\frac{a_{\text{do}}}{a_{\text{do}}+b_{\text{do}}},
\qquad
p_{\text{ctrl}}
=
\frac{a_{\text{ctrl}}}{a_{\text{ctrl}}+b_{\text{ctrl}}},
```

then evidence is based on

```math
\Delta
=
p_{\text{do}}-p_{\text{ctrl}}.
```

With enough intervention and control samples:

- sufficiently positive $\Delta$ supports a causal edge;
- sufficiently small $|\Delta|$ supports a null edge;
- intermediate evidence remains unresolved.

This is not a full causal-discovery framework. It is an explicit online evidence contract for intervention-sensitive directional effects.

---

## Local dependency closure

The graph crate also provides a directed dependency graph.

When a node becomes dirty, Cortex can compute the transitive closure of only its dependents:

```math
\mathrm{closure}(S)
=
S
\cup
\{v : \exists u\in S,\; u\leadsto v\}.
```

This supports a broader architectural principle:

> local change should reopen only the structure that depends on it unless a global witness requires more.

---

## Why compress the structural state

Articulation and graph state can be large:

- many entity prototypes;
- many feature reliabilities;
- many residual/noise states;
- many sparse relation and causal cells.

The continual reasoner does not consume this complete internal state directly.

Instead, `cortex-runtime` constructs a fixed 12-dimensional public summary:

```math
z_t \in \mathbb{R}^{12}.
```

This creates a stable contract between "perceptual/relational articulation" and "continual structural reasoning."

The current coordinates are:

| Index | Meaning |
|---:|---|
| 0 | active entity fraction relative to configured entity capacity |
| 1 | normalized nuisance-subgroup evidence margin |
| 2–5 | one-hot indicators for up to four configured/default nuisance groups |
| 6 | fraction of residual features supporting stable structure |
| 7 | fraction of residual features unresolved |
| 8 | fraction of residual features supporting noise |
| 9 | fraction of possible entity pairs with active relations |
| 10 | fraction of possible entity pairs whose relation state is resolved |
| 11 | fraction of possible directed entity pairs with active causal evidence |

The last three denominators are based on the complete active entity population, not merely allocated sparse cells. An unallocated pair therefore has the same unresolved meaning it had in the frozen dense reference.

This is a good example of an implementation optimization that preserves semantics:

```math
\text{sparse storage}

\neq
\text{different meaning}.
```

---

## The role of historical memory

The `cortex-memory` crate implements **Fuzzy Accordion Memory**.

Its purpose is not to choose the active regime. Instead it answers a different question:

> Which previously stored structural states resemble the current one, and can history be compressed without exceeding a declared distortion budget?

For prototypes $c_i$, Cortex computes RMS distances

```math
d_i
=
\mathrm{RMS}(z,c_i)
```

and fuzzy membership scores

```math
m_i
=
\frac{
\exp(-d_i/\tau)
}{
\sum_j \exp(-d_j/\tau)
}.
```

An $\alpha$-cut determines which memories are considered actively relevant.

The reconstruction is the membership-weighted prototype mixture:

```math
\hat z
=
\frac{
\sum_i m_i c_i
}{
\sum_i m_i
}.
```

---

## Memory update policy

Historical memory follows a bounded decision process.

```mermaid
flowchart TD
    A["New articulation vector z"]
    B{"Memory empty?"}
    C["Store first prototype"]
    D{"Nearest prototype within fit tolerance?"}
    E["Update prototype in place"]
    F{"Capacity available?"}
    G["Append new prototype"]
    H{"Certified safe recompression possible?"}
    I["Merge redundant prototypes — then append new one"]
    J{"Existing fuzzy reconstruction — within distortion budget?"}
    K["Compress implicitly — no new structural state"]
    L["UNRESOLVED — do not fabricate capacity"]

    A --> B
    B -->|"yes"| C
    B -->|"no"| D
    D -->|"yes"| E
    D -->|"no"| F
    F -->|"yes"| G
    F -->|"no"| H
    H -->|"yes"| I
    H -->|"no"| J
    J -->|"yes"| K
    J -->|"no"| L
```

The term **certified recompression** means that two stored prototypes may be merged only when:

1. they are sufficiently redundant;
2. their weighted merged prototype stays within the configured distortion budget.

The system therefore does not silently delete information simply because memory is full.

---

## Why memory reconstruction does not drive the continual core

This boundary is intentional.

A fuzzy memory reconstruction is an approximation:

```math
z_t
\mapsto
\hat z_t.
```

If the continual reasoner consumed $\hat z_t$, then a storage optimization could alter active structural decisions.

The current runtime instead sends the original public articulation vector $z_t$ to both consumers:

```text
                 ┌──> historical memory
articulation z ──┤
                 └──> continual reasoner
```

Thus:

> approximate historical storage cannot silently rewrite the present.

---

## Regime prototypes

The `cortex-core` crate maintains bounded predictive regimes.

Each regime prototype stores, among other fields:

- a stable unique ID;
- a centroid in the 12-D articulation space;
- soft count and utility;
- predictive successes/failures;
- creation and last-use times;
- recent predictive statistics;
- lineage information for splits;
- refinement depth.

Given the current state $z_t$, Cortex computes distances to all prototypes and soft memberships similar to fuzzy memory:

```math
m_i
\propto
\exp(-d_i/\tau).
```

These memberships contribute to prediction and to decisions about whether the current state belongs to:

- the current regime;
- another known regime;
- or no known regime.

---

## The structural action vocabulary

At a high level, the continual core implements the following decision vocabulary:

```mermaid
stateDiagram-v2
    [*] --> Maintain

    Maintain --> Adapt: nearby drift
    Maintain --> Reactivate: another known regime gains sufficient evidence
    Maintain --> Novel: persistent evidence supports no known regime
    Maintain --> SplitCandidate: local predictive residual shows structured multi-directional variation

    Adapt --> Maintain
    Reactivate --> Maintain
    Novel --> Maintain

    SplitCandidate --> Split: prospective validation shows predictive gain
    SplitCandidate --> Maintain: evidence insufficient / candidate rejected
    Split --> MergeCandidate: descendants later reconverge
    MergeCandidate --> Maintain: merge evidence insufficient
    MergeCandidate --> Merge: sustained predictive + geometric compatibility
    Merge --> Maintain

    Novel --> Unresolved: budget exhausted and safe recompression impossible
    SplitCandidate --> Unresolved: split requires unavailable capacity
    Unresolved --> Maintain: later evidence/capacity permits resolution
```

This diagram is conceptual: the implementation exposes booleans and counters rather than a single explicit enum for every arrow. But the behavioral contract follows this logic.

---

## Maintain and adapt

If the current observation remains sufficiently close to the active regime, Cortex stays in place.

Small local drift updates the existing regime rather than creating a new one.

This is the default bias:

```math
\text{adapt existing structure}
<
\text{create new structure}
```

unless evidence justifies the latter.

---

## Recurrence and reactivation

If the current regime no longer fits but another stored regime is sufficiently plausible, Cortex accumulates recurrence evidence.

Only when that evidence passes a threshold does the active regime switch.

Thus recurrence is not represented as:

> "This looks different from now, therefore it is new."

Instead:

> "This looks inconsistent with now, but consistent with a previously known state."

A successful switch is recorded as **reactivation**, not discovery.

---

## Novelty and explicit budget pressure

If the observation is far from both:

- the current regime;
- and every known regime,

Cortex accumulates novelty evidence.

When novelty evidence crosses threshold, Cortex attempts to store a new regime.

If capacity exists, or if a safe recompression can free capacity, the regime is created.

Otherwise:

```math
\boxed{
\text{novel evidence}
+
\text{no safe capacity}
\Rightarrow
\text{unresolved + budget pressure}
}
```

not "pretend the closest existing regime is correct."

This is one of the central Cortex invariants.

---

## Why Cortex has a tensor side path

A regime centroid can be a good coarse model while still hiding a structured predictive residual.

For example, two observations may occupy nearly the same structural region but have systematically different outcomes along some local direction.

The continual core therefore maintains a small conditional tensor/residual system per regime.

Its purpose is diagnostic and corrective:

1. detect coherent predictive residual structure;
2. provide a low-amplitude predictive correction;
3. monitor whether residual geometry suggests that the regime itself may need to split.

The tensor machinery is conditional: it can sleep, wake, refresh, and run in bursts. This prevents expensive refinement work from becoming permanently active when it is not useful.

---

## Curvature and rank evidence

For an active regime with centroid $\mu$, define local displacement

```math
\delta_t = z_t-\mu.
```

With predictive residual

```math
e_t = y_t-\hat y_t,
```

the core maintains a curvature-like matrix using terms of the form

```math
e_t\,\delta_t\delta_t^\top.
```

The implementation periodically examines the eigenspectrum of this matrix.

If significant structure persists in more than one direction, the regime becomes a candidate for refinement.

This is not enough to split.

It is only a **proposal mechanism**.

That distinction is fundamental:

> suspicious geometry may propose a structural distinction; only future predictive evidence may promote it.

---

## Prospective split validation

When a split candidate is launched, Cortex creates temporary **shadow directions** rather than immediately modifying active state.

For candidate direction $u$, observations are provisionally separated by the sign of

```math
u^\top(z-\mu).
```

Cortex then compares:

- the predictive loss of the unsplit parent;
- the predictive loss of the provisional two-branch model.

The candidate moves through two phases:

1. **selection** — compare candidate directions;
2. **validation** — evaluate the best candidate prospectively on later evidence.

A split is promoted only if:

- both branches receive enough evidence;
- mean predictive gain exceeds threshold;
- gain exceeds an explicit complexity penalty;
- the two resulting centroids are not effectively redundant;
- budget permits the new representation.

```mermaid
flowchart TD
    A["Residual curvature — rank witness"]
    B["Candidate directions"]
    C["Shadow branch models — active state unchanged"]
    D["Prospective future evidence"]
    E{"Predictive gain survives — complexity penalty?"}
    F["Reject candidate"]
    G["Promote split"]
    H["Two lineage-linked regimes"]

    A --> B --> C --> D --> E
    E -->|"no"| F
    E -->|"yes"| G --> H
```

This is one of the strongest architectural protections against overfitting.

---

## Merge and reversibility

A structural distinction is not permanent merely because it was once useful.

Split descendants retain lineage information. Cortex periodically asks whether they have reconverged sufficiently in:

- geometry;
- predictive behavior;
- recent evidence.

Only after persistent merge evidence are descendants recombined.

Therefore the structure is **reversible**:

```math
\text{coarse}
\rightarrow
\text{split}
\rightarrow
\text{coarse again}.
```

This is architecturally different from systems where model complexity only grows.

---

## Does `unresolved` have a confidence score?

Not yet as one universal scalar.

Different Cortex layers already expose the evidence from which an
**unresolved strength** could be constructed:

- **Historical memory** returns fuzzy `memberships`, `nearest_dist`, and a
  boolean `unresolved`. Memory becomes unresolved only when capacity is full,
  safe recompression fails, and reconstruction distortion exceeds the declared
  budget.
- **Continual reasoning** returns regime memberships, nearest-regime distance,
  `unresolved`, and `budget_pressure`. Its snapshot also retains
  `pending_score`, `pending_count`, the adaptive hazard, and the current
  pending structural hypothesis.
- **Relations and causal edges** retain Beta-style sufficient statistics and
  discrete unresolved states internally, although the public graph read does
  not currently expose a calibrated posterior confidence.
- **Entity articulation** has no `unresolved` identity state in the stable
  runtime. It binds to an existing entity, spawns a new one, or raises an error
  if a required spawn exceeds `max_entities`.

For fuzzy historical memory, a natural non-probabilistic severity measure would
be the amount by which reconstruction error exceeds the allowed distortion:

```math
u_{\mathrm{mem}}
=
\max\!\left(
0,
\frac{d_{\mathrm{RMS}}(z,\hat z)-\varepsilon_D}
     {\varepsilon_D}
\right),
```

where $\varepsilon_D$ is the configured distortion budget.

For a pending continual transition, an evidence margin could similarly compare
the accumulated score with the current decision threshold:

```math
u_{\mathrm{struct}}
=
s_{\mathrm{pending}}
-
\theta_t.
```

These are useful **evidence margins**, but they are not yet part of the frozen
public runtime contract and should not be described as calibrated
probabilities.

A future confidence interface should therefore preserve the distinction between:

1. confidence that a particular entity/regime is the best explanation;
2. confidence in a nuisance transformation;
3. evidence that the current state is genuinely unresolved;
4. confidence that a new structural distinction is needed.

Collapsing all four into one number too early would discard useful structure.

## Bounded state is a design constraint

Several parts of Cortex have explicit budgets:

- maximum active entities;
- historical memory budget;
- continual regime budget;
- refinement depth;
- conditional tensor activity/refresh policy;
- sparse graph allocation only after evidence.

Fixed configuration therefore induces explicit finite bounds on important state components.

But Cortex does not treat "bounded" as "always able to explain everything."

When the system cannot represent new evidence without violating its declared resource or distortion contract, it exposes the failure.

```mermaid
flowchart TD
    E["New evidence"]
    K{"Known structure sufficient?"}
    A["Adapt / reactivate"]
    N{"New structure justified?"}
    B{"Budget / safe recompression available?"}
    S["Create structure"]
    U["UNRESOLVED — budget pressure"]

    E --> K
    K -->|"yes"| A
    K -->|"no"| N
    N -->|"no"| A
    N -->|"yes"| B
    B -->|"yes"| S
    B -->|"no"| U
```

The governing principle is:

```math
\boxed{
\text{resource exhaustion must reduce certainty, not fabricate certainty.}
}
```

---

## Inspectable state

Each major layer exposes a serializable snapshot.

The runtime snapshot contains:

- articulation state;
- sparse graph state;
- fuzzy memory state;
- continual reasoner state;
- the current 12-D articulation vector.

This matters for two reasons.

First, Cortex is intended to be inspectable: structural changes should be visible rather than buried in an opaque hidden state.

Second, the native implementation is validated through deterministic differential replay against the frozen Python specification.

---

## Differential implementation contract

The native Rust implementation is not considered correct because it "looks similar" or because benchmark averages match.

For shared semantics, deterministic fixtures compare:

- numerical predictions;
- entity bindings;
- relation/causal state transitions;
- memory behavior;
- regime decisions;
- split/merge behavior;
- final snapshots.

Floating-point outputs use explicit tolerances. Discrete structural decisions are expected to agree.

```mermaid
flowchart TD
    I["Identical chronological input"]
    P["Frozen Python spec-v0.9.5"]
    R["Native Rust runtime"]
    SP["Python snapshots / reads"]
    SR["Rust snapshots / reads"]
    D{"Differential contract"}
    PASS["Semantics accepted"]
    FAIL["Migration/optimization rejected"]

    I --> P
    I --> R
    P --> SP
    R --> SR
    SP --> D
    SR --> D
    D -->|"within numerical tolerance + same structural decisions"| PASS
    D -->|"otherwise"| FAIL
```

This makes optimization safer: performance work can be rejected if it silently changes reasoning semantics.

---

## Approximate scaling surfaces

The exact cost depends strongly on configuration and realized state, but the main scaling surfaces are understandable.

Let:

- $k$ = detections visible in the current frame;
- $N$ = active persistent entities;
- $d$ = articulation feature dimension;
- $\lvert G\rvert$ = active nuisance-transform count;
- $R$ = represented sparse relation cells;
- $C$ = represented causal cells;
- $B_m$ = fuzzy-memory prototype count;
- $B_r$ = continual regime count.

A rough architecture-level map is:

| Component | Dominant scaling idea |
|---|---|
| Entity/transform scoring | approximately $O(kN\lvert G\rvert d)$ |
| Hungarian assignment | polynomial in the frame assignment matrix; measured smaller than transform scoring in current fixtures |
| Current-frame relation updates | approximately quadratic in visible entities, not total entity capacity |
| Stored graph memory | $O(R+C)$, allocated from observed evidence |
| Public 12-D summary | constant-dimensional output; graph counts maintained incrementally |
| Fuzzy memory matching | approximately $O(12B_m)$ |
| Continual regime matching | approximately $O(12B_r)$ |
| Exact curvature rank checks | dense in the fixed continual dimension and conditional/sampled rather than every frame |

These expressions are architectural guides, not formal asymptotic theorems for every code path.

---
