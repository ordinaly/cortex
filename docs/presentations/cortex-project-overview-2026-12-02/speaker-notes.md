# Cortex project presentation: speaker notes

Presentation date: 2 December 2026.
Repository baseline: `dc9cf33aa54502f2f69ad9dd6b501174c5f77574`.

These notes accompany the [PDF](Cortex_Project_Overview_2026-12-02.pdf) and [editable PowerPoint](Cortex_Project_Overview_2026-12-02.pptx).

## 1. Cortex

**Notes**

- Cortex asks how a finite learner can keep a useful model of a changing world. This presentation connects that goal to the code, measured demonstrations and next integration milestone.
- The cover is an editorial illustration of memory and persistent identity. It is not a measured representation or a literal implementation diagram.


**Sources**

- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/README.md
- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/RESEARCH_CONSOLIDATION_2026_12_02.md

## 2. A guided tour of Cortex

**Notes**

- The architecture section uses editable diagrams. Results slides name the benchmark and its limits so readers can distinguish demonstrated behavior from the longer-term goal.

## 3. A compact model that learns from change

**Notes**

- The central research goal is persistent structural learning. A perceptual encoder can supply observations, while Cortex owns the persistent state.
- The project principle is to explain new evidence with the smallest structural change that future evidence can justify. This is a design objective rather than a proved global optimization guarantee.


**Sources**

- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/README.md
- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/ARCHITECTURE.md

## 4. Two objects, one continuing story

**Notes**

- The example separates identity, visibility and relation evidence. Disappearance should not force a new entity, and a reversed spatial relation should not swap object identities.
- The current generated-video fixture tests this plumbing with easy color features. The diagram illustrates the desired task rather than a claim about natural-video accuracy.


**Sources**

- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/CORTEX_PERCEPTION_ADAPTER_V0_1.md

## 5. Refine useful distinctions, compress the rest

**Notes**

- This slide presents the design interpretation of differentiation and abstraction, not a claim that every part of the Sigma–Lambda theory is implemented.
- Native regime splits require prospective predictive support. Experimental memory folds and relational motif abstraction are separate mechanisms with distinct contracts.
- Complexity penalties, hysteresis and bounded search approximate local decisions. They do not establish globally optimal compression.


**Sources**

- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/ARCHITECTURE.md sections 25, 34 and 39
- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/SL_BENCH_ACCORDION_V0_3.md
- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/CORTEX_PATTERN_DISCOVERY_V0_1.md

## 6. The implemented architecture

**Notes**

- One native step binds observations, updates graph evidence, constructs a 12-dimensional articulation vector, and calls memory and continual reasoning independently.
- Research modules now share the same main branch. Their presence does not mean all are wired into one native learning pipeline.
- The public 12-D summary is deliberately compact. Detailed relational evidence and proof dependencies cannot be treated as interchangeable with that summary.


**Sources**

- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/ARCHITECTURE.md sections 1–3
- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/RESEARCH_CONSOLIDATION_2026_12_02.md

## 7. Identity comes from evidence across observations

**Notes**

- Colored regions are an explanatory metaphor for prototype basins. They are not a plotted embedding or a biological neuronal field.
- The native articulation layer handles its declared transformations and performs simultaneous binding. A vision provider must supply informative instance features and declare its feature-space version.
- Names never enter the perception adapter matching features. Identity confidence and label scores are different evidence channels.


**Sources**

- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/ARCHITECTURE.md sections 5–7
- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/CORTEX_PERCEPTION_ADAPTER_V0_1.md

## 8. Typed relations preserve roles and context

**Notes**

- A typed hyperedge binds a tuple of entities through named roles. The giver, transferred object and recipient belong to one relation rather than three independent unrelated facts.
- The same entities can participate in a different event with the giver and recipient reversed. Context, symbol versions and source evidence preserve the distinction.
- The example illustrates the relational research representation, not a demonstrated video transfer detector. The native generic binary relation channel is narrower.
- The grammar also permits multiple values for a property, such as several capitals of one country. Uniqueness is a revisable model assumption.


**Sources**

- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/ARCHITECTURE.md soft relational hypergeometry
- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/CORTEX_COMPOSITIONAL_LANGUAGE_V0_1.md
- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/CORTEX_PERCEPTION_ADAPTER_V0_1.md

## 9. Memory has several distinct jobs

**Notes**

- The native runtime has a deliberate fork. Its historical reconstruction is not an input that silently determines active continual truth.
- AccordionMemory is an independent experimental binary fold/witness/reopen mechanism. Accepted folds physically discard full per-context windows only after complete retained-size accounting. It is not connected to native allocation.
- Earlier SL-Bench folding reduced active cells without a net storage or predictive benefit, so that adapter keeps folding off by default. Compression must earn its costs.


**Sources**

- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/ARCHITECTURE.md sections 15–17
- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/SL_BENCH_V0_1_RESULTS.md
- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/SL_BENCH_ACCORDION_V0_3.md

## 10. Different evidence calls for different changes

**Notes**

- These are the native continual reasoner’s conceptual actions. A regime is a recurring predictive situation, not necessarily an object category.
- Prospective evidence governs splits and reversibility permits later merges. Explicit bounds can force unresolved results rather than unbounded allocation.
- Hysteresis and switching costs limit rapid oscillation. This supports stable local adaptation but does not guarantee a unique globally optimal model.


**Sources**

- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/ARCHITECTURE.md sections 18–26 and 34

## 11. Discover a pattern that survives new entities

**Notes**

- R7, R2 and R9 are the actual opaque relation symbols in the demonstration. Candidate motifs are mined rather than supplied. A disconnected nuisance predicate is ignored.
- The selected rule answered eight fresh entity triples correctly. Reversing premise roles caused eight abstentions. Changing the outcome law caused eight errors in the frozen model, which motivates revision.
- The default miner examines connected motifs up to three atoms, with an exact upper limit of four. Syntax cost is a heuristic regularizer, not measured compression in bytes.


**Sources**

- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/CORTEX_PATTERN_DISCOVERY_V0_1.md
- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/research/pattern_discovery_demo.py

## 12. A counterexample changes the implicated rule

**Notes**

- Proof dependencies identify the rules that supported a contradicted query. They do not establish whether the sensor, premise or world caused the mismatch.
- The default suspends after one counterexample. A second policy requires two counterexamples within four applicable labeled episodes. Repair uses disjoint proposal and validation blocks.
- Only subsequent predictions benefit from admission. A rule that remains correct where it answers can stay too narrow because abstention alone does not trigger this controller.


**Sources**

- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/CORTEX_RULE_REVISION_V0_1.md

## 13. Keep explanations until evidence separates them

**Notes**

- Assume the illustrative model says a fragile cup on a hard floor breaks. Observing an intact cup eliminates that candidate but does not distinguish the other two.
- The exact rational possibility layer preserves competing explanations and reports model failure if the observation has zero support under every candidate.
- Choosing a query by expected decision benefit is demonstrated separately with supplied binary probes. This is not unrestricted sensor invention or autonomous model generation.


**Sources**

- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/CORTEX_POSSIBILITY_GEOMETRY_V0_1.md
- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/CORTEX_QUESTION_LEARNING_V0_2.md

## 14. Five operations act on a shared representation

**Notes**

- DistinctionNeuron objects return normalized responses in [0,1]. They are typed computational operators, not simulated biological spiking neurons.
- K represents temporal transport. V supplies contextual orientation axes. I evaluates local/global compatibility. The initial overlay uses a fixed potential simplicial complex with a changing active subcomplex.
- Later causal research compares intervention/control articulation distributions and can include higher-order information. Missing support is reported explicitly.
- These functional mechanisms are not evidence of subjective consciousness.


**Sources**

- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/FIVE_OPERATOR_ARTICULATION_V0_1.md
- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/ARTICULATED_CAUSAL_INFLUENCE_V1_2.md

## 15. Perception supplies evidence through a neutral interface

**Notes**

- The interface records source, frame, model and feature-space versions. Feature-space changes require explicit migration. Names never determine identity.
- Directed relation proposals remain separate from the native generic undirected channel. accepted_statements exports chosen proposals, but currently does not insert them into the graph or rule miner automatically.
- The controlled fixture uses generated lossless video, RGB segmentation and the frozen Python reference core. It includes an empty frame and both left-of directions.
- Provider scores are uncalibrated. Empty frames currently do not advance native time through this adapter. These are relevant constraints for the next video evaluation.


**Sources**

- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/CORTEX_PERCEPTION_ADAPTER_V0_1.md
- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/research/perception_video_demo.py

## 16. Rust runs the core, Python tests new ideas

**Notes**

- The runtime is intentionally coarse grained across the Python/Rust boundary, reducing conversion overhead. Its stateful transition coordinates the native crates shown here.
- The stateless Logical Processing Unit handles Boolean operations, equality/comparison, exact rational arithmetic and directed reachability with witnesses. Cortex retains ownership of facts, memory and uncertainty.
- A neural model is optional at the perception boundary rather than a required teacher in the main autonomous cognitive loop. The Python reference and research code make semantic changes easier to evaluate before native promotion.


**Sources**

- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/ARCHITECTURE.md sections 30–31, 36 and repository map
- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/Cargo.toml

## 17. A mechanism must earn its promotion

**Notes**

- CI and differential tests establish software properties. They do not establish broad scientific generalization.
- In predictive-geometry v1.22-R, single-buffer refresh preserved numerical behavior but failed development performance gates. Its six-seed median full-step speedup was 0.988, so the prior lazy cache remained active.
- Likewise, counting active memory cells alone can hide witness storage and computation. The project retains negative results rather than retrofitting acceptance thresholds.


**Sources**

- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/SINGLE_BUFFER_KERNEL_REFRESH_V1_22_RESULT.md
- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/ARCHITECTURE.md sections 29 and 36
- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/SL_BENCH_V0_1_RESULTS.md

## 18. Choosing useful questions reduces wasted observation

**Notes**

- Active querying selects a supplied probe when expected decision improvement exceeds its cost. The random comparison receives the same total evaluation quota.
- Mean active and random question counts are both 260.6 per 512 episodes. Decision error is 10.12% versus 25.10%. Asking both probes uses 1,024 evaluation queries and has the same 10.12% error.
- These are averages across ten held-out learnable seeds. Ten noise-only controls rejected refinement. Candidate sensors and the small stochastic world are supplied. No universal calibration or SOTA claim follows.
- The selective-training follow-up separately measures acquisition during training. It reports 12.01% active versus 13.85% random error at its smallest equal budget, with convergence at larger budgets.


**Sources**

- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/CORTEX_QUESTION_LEARNING_V0_2.md results and protocol
- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/research/data/question_learning_v0_2.json
- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/CORTEX_SELECTIVE_TRAINING_V0_3.md

## 19. Fast revision trades repeated errors for caution

**Notes**

- Under complete reversal, immediate revision reduces target errors from 40 to one, but it mostly abstains afterward. It does not learn negative-head rules. The stable query stays correct.
- Under one isolated wrong label, immediate suspension creates seven unnecessary abstentions and loss 9. The two-counterexample policy retains loss 2. Neither threshold dominates in all conditions.
- The periodic baseline, omitted from these focused charts, has loss 48 in reversal and 2 for isolated noise. Context narrowing favors periodic loss 24 over immediate 25 because the declared loss also penalizes abstentions.
- The chart values are means over three seeds with identical underlying law families. This is controlled mechanism evidence, not calibrated real-world robustness.


**Sources**

- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/CORTEX_RULE_REVISION_V0_1.md
- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/research/data/rule_revision_v0_1.json

## 20. Milestones built several complementary capabilities

**Notes**

- The dates summarize repository history, not a single linear version ladder. The v1.22-R label belongs to predictive-geometry engineering, while other research tracks use their own versions.
- Earlier reasoning campaigns cover law induction, structural analogy, proof dependency, planning/replanning and novelty attribution in bounded synthetic settings.
- October’s later learning/perception work remained a PR stack until the December consolidation. Native promotion is distinct from merging research modules into main.


**Sources**

- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/PROJECT_MILESTONES.md
- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/PROJECT_STATUS.md
- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/RESEARCH_CONSOLIDATION_2026_12_02.md

## 21. The research stack now shares one baseline

**Notes**

- The merged research stack preserves its original commit identities. Causal influence was reviewed separately and combined with the baseline.
- A valid higher-order-only policy could have no weighted shared support and divide by zero. The guard now returns unsupported with diagnostics, and regression coverage verifies recovery when support returns.
- The 110 local tests cover the combined research modules. Rust was not rebuilt locally in that consolidation session. Hosted CI at the final merged main commit provides native/package validation.
- A common checkout does not close the perception-to-rule integration gap. The bounded exploration prototype remains outside this baseline.


**Sources**

- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/RESEARCH_CONSOLIDATION_2026_12_02.md
- https://github.com/ordinaly/cortex/actions/runs/46890698243

## 22. A learner can stay cautious for too long

**Notes**

- After a rule narrows successfully, broader applicability may later return. The still-correct narrow rule can keep abstaining outside its known scope.
- An initially uncovered target has the same issue: no active rule predicts it, so no rule can receive a counterexample. The separate miner can learn it if explicitly invoked.
- This motivates a bounded opportunity to search again, conditioned on meaningful missed outcomes and sufficient evidence. The operational goal is recovery of useful coverage.


**Sources**

- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/CORTEX_RULE_REVISION_V0_1.md
- https://github.com/ordinaly/cortex/tree/main/docs/presentations/cortex-project-overview-2026-12-02#exploratory-result-on-slide-23

## 23. One bounded search can recover useful coverage

**Notes**

- The prototype permits one additional exploration when two missed positive outcomes occur in four labeled episodes. It uses later proposal and validation blocks and preserves unaffected rules.
- In the final 24 episodes of broader-scope return, correct counts improve from 12 to 18, while abstentions fall from 12 to 6. Periodic relearning reaches 20 correct at six searches. Search totals cover the entire 48-episode run.
- The stable target remains correct throughout. In the uncovered-target fixture the prototype answers 38 of 48 correctly after one search, compared with 48 abstentions for the current monitor.
- These are development fixtures with supplied targets and labels. Equal-budget comparisons, actual runtime/storage costs, noise admission and production transaction semantics still require evaluation. The prototype is not merged.


**Sources**

- https://github.com/ordinaly/cortex/tree/main/docs/presentations/cortex-project-overview-2026-12-02#exploratory-result-on-slide-23

## 24. The next milestones close the learning loop

**Notes**

- This is a recommended sequence, not a dated delivery commitment. Consolidation is already complete.
- The controller must budget discovery, prediction, copying and retained evidence. Evaluate noise, drift frequency and error/abstention costs using untouched cases.
- Integration should preserve provenance, temporal ordering, role identity and uncertainty. Do not silently treat provider scores as calibrated truth probabilities.
- For video, use a frozen perception stack for both Cortex and a simple tracker baseline. Compare identity switches, false merges/fragmentation, relation precision, coverage and total resource cost.
- Promote only mechanisms that earn their cost. Freeze the next executable contract before treating the result as native behavior.


**Sources**

- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/PROJECT_MILESTONES.md
- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/CORTEX_PERCEPTION_ADAPTER_V0_1.md
- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/RESEARCH_CONSOLIDATION_2026_12_02.md

## 25. The next test is a complete learning episode

**Notes**

- The next compelling result is a small, reproducible end-to-end episode, followed by a prospective rule-change experiment. Success requires persistent identities, useful relational predictions, local revision and explicit resource accounting.
- Cortex’s distinct research direction is the maintenance of a compact, revisable structural model. The next milestone should demonstrate that contribution against fair baselines rather than add another isolated mechanism.


**Sources**

- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/README.md
- https://github.com/ordinaly/cortex/blob/dc9cf33aa54502f2f69ad9dd6b501174c5f77574/docs/PROJECT_MILESTONES.md
- https://github.com/ordinaly/cortex
