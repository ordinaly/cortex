# Cortex project presentation

**Cortex: Learning a world model that can change**

Project creator: Arnold von Bauer-Gauss

Presentation date: 2 December 2026

Published to the repository: 6 December 2026

This 25-slide overview explains the project goal, architecture, engineering
choices, measured research results, completed milestones, and proposed next steps.
The presentation describes the repository at
[`dc9cf33`](https://github.com/ordinaly/cortex/commit/dc9cf33aa54502f2f69ad9dd6b501174c5f77574).
It is a dated checkpoint, not a continuously updated status report.

## Read or present

- [PDF](Cortex_Project_Overview_2026-12-02.pdf): view the slides without presentation software.
- [PowerPoint](Cortex_Project_Overview_2026-12-02.pptx): editable diagrams, tables, charts, and speaker notes. Chart values are embedded in the file.
- [Speaker notes](speaker-notes.md): searchable explanations and source references for every slide.

| Slides | Topic |
| --- | --- |
| 1–2 | Introduction and guide |
| 3–5 | Goal, persistent identity, refinement and abstraction |
| 6–15 | Native architecture, typed relations, memory, learning, revision, and perception |
| 16–19 | Engineering choices, validation gates, and measured results |
| 20–25 | Milestones, consolidation checkpoint, exploratory recovery result, and next steps |

The native runtime, opt-in research modules, and proposed work are distinguished
throughout. The video result uses generated footage, color segmentation, and the
frozen Python reference core. It does not establish natural-video or neural
perception accuracy. The cover is an AI-generated editorial illustration of
memory and identity, not a measured representation of Cortex.

## Exploratory result on slide 23

This slide archives a result from the project's 2 December recovery assessment.
The bounded opportunity-exploration prototype remains outside the consolidated
repository baseline. These are development fixtures with supplied targets and
labels, not held-out or external validation.

After a rule narrows, its original broad applicability returns after episode 24.
The current counterexample monitor can remain too narrow because it is still
correct wherever it predicts. The prototype permits one additional search after
two missed positive outcomes in four labeled episodes. Four later episodes
propose candidates, and four further, disjoint episodes validate them. Admission
accounts for validation loss, syntax cost, and a switching charge. Existing
counterexample repair has priority, and unaffected rules stay active.

| Method | Correct target answers | Wrong target answers | Abstentions | Total mining searches |
| --- | ---: | ---: | ---: | ---: |
| Current counterexample monitor | 12 | 0 | 12 | 1 |
| Bounded opportunity prototype | 18 | 0 | 6 | 2 |
| Periodic relearning | 20 | 0 | 4 | 6 |

Prediction counts cover the final **24 episodes**. Search totals cover the entire
**48-episode run**. Three seeds varied names and distracting facts and produced
these same counts; they did not represent independent world families. The stable
control target remained correct throughout. Search counts exclude proof
evaluation, state copying, storage, and wall time. Unequal search budgets prevent
an equal-budget superiority or overall speedup claim. Noise calibration and
production integration remain open.

## Repository references

- [Architecture](../../ARCHITECTURE.md)
- [Project status](../../PROJECT_STATUS.md)
- [Milestones](../../PROJECT_MILESTONES.md)
- [2 December consolidation checkpoint](../../RESEARCH_CONSOLIDATION_2026_12_02.md)
- [Question-learning protocol and results](../../CORTEX_QUESTION_LEARNING_V0_2.md)
- [Rule-revision protocol and results](../../CORTEX_RULE_REVISION_V0_1.md)
- [Perception-adapter contract](../../CORTEX_PERCEPTION_ADAPTER_V0_1.md)

For later project changes, consult the live status and milestone documents.
