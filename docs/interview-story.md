# Interview story draft

> Do not present this as personal mastery until the learning checklist has been reproduced without agent assistance.

## 90 seconds

I started this project as an AI and coding beginner who wanted to understand what sits underneath an Agent. I chose nanoGPT because its full data-to-training-to-generation loop is small enough to inspect, while being explicit that the upstream project is now deprecated for modern training work.

I first turned my reading notes into an interactive course. Then I noticed that explanations alone did not prove I could work with the code, so I added an evidence-first experiment layer without rewriting the upstream training loop. Every run preserves its config, environment, Git commit, raw log, parsed metrics, and result. I compared two CPU runs that changed only `block_size`.

The most important result was not that one loss was lower. My first timing metric was misleading because the mean included evaluation and checkpoint long tails. I went back to the raw trace, added a median metric with tests, and regenerated the runs. That taught me the Agent-engineering lesson I wanted from the project: a model or automation is only useful when its actions and claims are observable, testable, and reproducible.

## Likely follow-ups

### Did you write nanoGPT?

No. The model and training loop are Andrej Karpathy's upstream MIT-licensed work. My contribution is the tested experiment runner, evidence protocol, comparison, generated dashboard, learning materials integration, and documented measurement correction.

### Why use a deprecated repository?

Not to represent current frontier training. I use it as a controlled learning environment because the complete loop is small enough to understand. A future step would compare the learned concepts with `nanochat` rather than pretending nanoGPT is current.

### What was AI-generated?

AI assisted with code and documentation. I treat tests, real runs, raw evidence, reviewable diffs, and my ability to reproduce and explain them as the proof—not the volume of generated code.

### How does this connect to Agent engineering?

The CLI exposes bounded tools that convert an action into structured, auditable evidence. An Agent could later plan and call these tools, but the current milestone first makes the underlying tool behavior deterministic and testable.

