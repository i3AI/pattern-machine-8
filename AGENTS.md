# Pattern Machine 8

## Research priority from 29 December 2026

At the next experiment decision, make this the central question. Can one autonomous unit, repeated across scales and learning continuously from a local objective, produce increasingly capable collective prediction and control? Use earlier behavioral tasks to evaluate the same running architecture. Reconsider any queued follow-up that adds a task-specific mechanism. Preserve work already underway.

Start by testing whether a unit can learn what to communicate from the improvement it causes in its neighbors’ later predictions. A receiver could occasionally withhold a message from a comparison prediction, score both forecasts when the observation arrives, and return the difference to the sender. Keep the comparison local and account for its cost. This is a candidate, not a required solution. In 092 a helper recovered its own performance while misleading another controller. Can the same learning rule prevent that conflict without assigning special roles?

Identify what breaks as units interact, then seek the simplest local rule that addresses it. Consider self-selected connections, learned timescales and regulation of exploration or plasticity when evidence warrants them. Use Chung and Du (https://arxiv.org/html/2612.41475v1) as an example of diagnosing a scaling failure and testing a local remedy.

For the first test, compare intact, shuffled and absent feedback and a simple pooled predictor under comparable resource budgets. Check whether benefits survive changes in network size and transfer across streams. Judge statistical effects and uncertainty. Distinguish what emerged from supplied timing, roles, wiring and supervision. Record in EVIDENCE.md which architectural assumption changed and what evidence would overturn it.

Read GUIDE.md and the latest EVIDENCE.md before choosing an experiment. State the architectural decision, alternatives, controls and success criteria in experiments/NNN/PROTOCOL.md before running it. Preserve raw records and distinguish planned tests from exploratory follow-ups.

## Finish every experiment with a report and an updated notebook

Apply this to negative, mixed and inconclusive results too. Use ~/work/eikonal/index.html and its numbered reports as design references. Follow the working PM8 example in experiments/001/report.html. Keep everything usable offline by opening index.html directly. Never overwrite the notebook with a single report.

1. Audit the saved runs against the protocol. Check sample counts, failed seeds, controls, calculations and any deviations. Preserve enough code, configuration, data and commands to reproduce the figures and verdict.
2. Write an illustrated, interactive HTML report at experiments/NNN/report.html. Open with a concrete question in an h1. Include a dated .kicker, a .verdict badge (held, partly, not or open as the second CSS class) and a short .lead paragraph stating the result and its main limitation. Link back to ../../index.html#experiments.
3. Explain the objective, setup, findings, lessons and next decision in plain language. Show what the learner observes and predicts, how it learns, and what was supplied. Include an architecture diagram, measured plots, matched input–prediction–target examples for each model, and a failure case when available. Distinguish schematics from measurements. Define axes, metrics, baselines, thresholds, uncertainty and limits.
4. Give readers a meaningful way to inspect the evidence, such as choosing a run, varying the time point or comparing models. Drive the controls from real records. Include readable static results and keyboard-accessible controls. Embed data and scripts for offline use.
5. Generate a representative plot at experiments/NNN/plots/thumb.svg or thumb.png. Reread GUIDE.md, update EVIDENCE.md with the decision, and revise the progress table in index.html against the long-term goal. Keep earlier reports and the manually written notebook sections intact.
6. Run python3 build_index.py from the project root after every report change. It discovers numbered folders and refreshes only the marked list. Confirm the newest card, summary, verdict, thumbnail, report link and return link work. Check the interactive states against saved measurements, narrow and wide layouts when possible, and repeatable builds. Document reproduction commands in README.md.

## Ongoing research direction

After every experiment, reassess cumulative progress against GUIDE.md and choose the next question independently of the recent branch. Continue while there is a material architectural decision, fundamental uncertainty or new capability to pursue. Favor a common architecture that retains earlier capabilities, discovers abstractions, connects evidence with predictions at different scales and transfers across domains. Judge proposals by generality, scalability, adaptability and emergent capabilities. Treat specialists as controls. Reject benchmark tuning, minor variations, rediscovery and branches whose answers would not change the research direction. Record the reasoning for continuing or leaving a branch in EVIDENCE.md.

### Check the actual goals before deciding what to run

After every experiment, finish the audit, report and notebook, then reread GUIDE.md and the cumulative evidence. Before selecting, registering or executing another experiment, check relevant findings and updates in the sibling PM7, Eikonal and PM6 projects. Start with ../pattern-machine-7/EVIDENCE.md, ../eikonal/experiments/*/findings.md and ../pattern-machine-6/NOTES.md. Use their guides and underlying records as needed. Distinguish tested findings from proposals and diagnoses. If a source is unavailable, record that limitation.

Treat each suggested follow-up as provisional. In EVIDENCE.md record what the same running learner can now do, what was supplied, what failed and which broader capabilities are still missing. Cite the relevant sibling results, explain how they affect the choice, and compare continuing the current branch with at least one materially different direction. Only then choose and run the experiment whose possible outcomes would most change the architecture. Avoid duplicating work already done in another project. Recheck this decision if new evidence arrives.
