# Pattern Machine 8

**[Open the research notebook](https://i3ai.github.io/pattern-machine-8/)** · [Browse the experiments](https://i3ai.github.io/pattern-machine-8/#experiments) · [MIT license](LICENSE)

Can a group of simple learners keep making useful predictions while each one changes what it tells its neighbors?

Pattern Machine 8 tests that question with units that observe a stream, make a forecast, and update from what happens next. Each unit has limited memory. The experiments ask what these units can learn together, how their messages change over time, and when those changes help or mislead another learner.

## Where to start

| Question | Interactive report |
| --- | --- |
| Can a reader still use a signal after its sender changes? | [001 · Three units learning at once](https://i3ai.github.io/pattern-machine-8/experiments/001/report.html) |
| When does feedback help one controller and mislead another? | [092 · Learning from delayed outcomes](https://i3ai.github.io/pattern-machine-8/experiments/092/report.html) |
| Can the same unit learn at three different timescales? | [137 · Predicting changes in a rule](https://i3ai.github.io/pattern-machine-8/experiments/137/report.html) |

Read [GUIDE.md](GUIDE.md) for the research goals and [EVIDENCE.md](EVIDENCE.md) for the decisions that followed each experiment. Each numbered folder contains the protocol, code, and report for that experiment.

## Read the reports offline

Clone this repository and open `index.html` in a browser. You can also open an individual file such as `experiments/001/report.html`. The interactive reports embed their data and scripts, so you can explore them without installing anything or starting a server.

## Reproduce an experiment

The repository includes the reports, plots, and summary tables. Raw runs, binary input arrays, and compiled libraries stay local. In a fresh clone, follow the generation steps for the experiment before running checks that read saved records. Some later experiments require input files from Pattern Machine 7. See the instructions for experiments 089 and 125.

The sections below document each experiment in order. Run the commands from the repository root unless a section specifies another directory.

## Experiment 001 · Can every unit learn at once?

This experiment builds on Pattern Machine 7 experiment 339 and the four-dial overlap pilot. The original run used Python 3.13.12 and NumPy 2.5.5 on CPU. Use Bash with `seq` and `xargs`. In a fresh clone, generate the main and diagnostic records, verify them, and rebuild the summaries and report.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
export PY=python3 JOBS=5
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
bash run.sh
bash diagnostic.sh
"$PY" verify.py
"$PY" verify.py --rerun
"$PY" analyze.py
"$PY" diagnose.py
"$PY" report.py  # renders 001, its thumbnail and the index
```

To refresh just the experiment list, run `python3 build_index.py`. The source for report 001 is `experiments/001/report.html.in`. The generator reads the saved measurements without retraining.

If you already have the original records, skip `bash run.sh` and `bash diagnostic.sh` to audit them in place. For a fresh replication, use a separate copy with empty `experiments/001/runs` and `experiments/001/diagnostic` directories. The main script skips existing records. The diagnostic probes reproduce their source trajectories. Slight numerical differences are possible across linear algebra backends.

The runs and diagnostic folders contain the complete 96-block records and separate diagnostic scores. The original pilots were exploratory and excluded from reported comparisons. File prefixes identify seeds. The legacy variant name drift denotes the full joint challenge. Static retains rewiring. Ordered retains changing sensor coordinates. Forced supplies the correct upper port on ordered inputs.

### Code for experiment 001

- pm8/unit.py implements the shared local update. All units are instances of Unit, fitted independently.
- pm8/world.py defines the continuous four-dial world, unannounced changes and candidate streams.
- experiment.py simulates the unit network and applies the fixed and diagnostic readers after the stream ends.
- analyze.py scores the primary gates. The printed command-line training progress is only a quick check. Use seeds.csv for all final windows.
- diagnose.py and probe.py summarize interventions described in experiments/001/DIAGNOSTIC.md.
- verify.py checks input and target samples, route choice, matched initial behavior, causality, control invariants and representative numerical reproductions.

A block record contains all three picks and timing gains, alignment with true routing, current physical errors, +12 fixed-reader error, same-block diagnostic scores, and one example at offset 800. Its example lists the four sensors, three transmitted states, +12 prediction, and actual +12 target. Native error is a secondary within-block score for the emitted coordinates and is degenerate for constant codes. Use only post-calibration blocks for comparisons.

These tests are passive, discrete and synthetic. G is fitted but unused for forecasting. Input selection is a finite local choice within a prescribed graph. Lifetime memory is bounded in each learner. The simulation separately retains full data for auditing. The two lower units each retain at most 4,096 × 20 float64 input values and the parent 4,096 × 8, totaling 1.5 MiB for the three input histories. This excludes parameters, intermediate feature matrices and evaluation records. Each update fits up to eight projections per unit. One inference needs one encoder per unit plus direct prediction.

## Experiment 002 · Predictions during sensor motion

Open [the report](experiments/002/report.html) directly. The report embeds the measured examples and outage explorer. The planned comparison and follow-up are documented separately in [PROTOCOL.md](experiments/002/PROTOCOL.md) and [DIAGNOSTIC.md](experiments/002/DIAGNOSTIC.md).

Use Python 3.13 with NumPy 2.5.5 (see requirements.txt). From the project root, audit the saved records and rebuild the tables, report, thumbnail and notebook with these commands.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" experiments/002/verify.py
"$PY" experiments/002/score.py
"$PY" experiments/002/diagnostic_scores.py
"$PY" experiments/002/report.py
```

For a fresh replication, use a separate project copy with empty experiments/002/runs and experiments/002/diagnostics directories. Set the same environment above and run these commands before the audit and rebuild.

```sh
mkdir -p experiments/002/runs experiments/002/diagnostics
seq 80200 80219 | xargs -P 5 -n1 "$PY" experiments/002/oracle.py
seq 80200 80219 | xargs -P 5 -n1 "$PY" experiments/002/run.py
seq 80200 80219 | xargs -P 5 -n1 "$PY" experiments/002/diagnose.py
```

The exact-state test passed its prerequisite before the comparison. The primary runner skips files already present. The diagnostic runner replays the anchor and all three tracking conditions, checks identical records, and saves the extra interventions separately. Use the same numerical backend and thread settings for byte-level comparisons. The report builder requires the index and build_index.py in the root.

The shared local rule is in pm8/tracking.py. The reverse variant in pm8/world.py changes only the second moving sensor's rotation schedule. Primary JSON records include input and target samples, per-method codes, forecasts, block metrics, 256 motion-window losses, routing accuracy and post-turn error. Each seed has two paired challenges and a separate exact-state record. The 20 seeds are the independent units. The fixed reader uses only the common pre-change calibration. The time-shuffled and feedback forecasts share the local trajectory. Changed messages never feed back into their own fitting targets.

## Experiment 003 · Sensor or world?

The [report](experiments/003/report.html) includes matched cases and the [protocol](experiments/003/PROTOCOL.md). Run with the environment exports from 002 at the project root. The first command regenerates all records. Skip it to audit the archive.

```sh
seq 80300 80319 | xargs -P 5 -n1 "$PY" experiments/003/run.py
"$PY" experiments/003/score.py
"$PY" experiments/003/verify.py
"$PY" experiments/003/report.py
```

The new observed_phase argument to pm8/world.py is an optional simulation intervention. Physical targets are generated separately by experiments/003/run.py. pm8/evidence.py implements the local calibration and evidence checks. Each seed file contains all 48 forks per case, their two error windows and measured examples. Traces are included for the first three forks. Reports from 003 onward use shared files under reports/ and embed their styles and data.

## Experiment 004 · Repeated evidence

Open [report 004](experiments/004/report.html). With the same environment as 002, run the following from the project root. Skip the first command to reuse the supplied 40 files.

```sh
seq 80400 80419 | xargs -P 5 -n1 "$PY" experiments/004/run.py
"$PY" experiments/004/score.py
"$PY" experiments/004/verify.py
"$PY" experiments/004/report.py
```

pm8/votes.py learns covariance weights and performs the pairwise check. The dial source uses the 003 generator. Each file holds all five matched cases, covariance, channel origins, learned weights, decisions, early and late scores and matched examples. The second domain changes the source model while preserving the combiner.

## Experiment 005 · Conditional reconstruction

Open [report 005](experiments/005/report.html). Use the environment exports from 002 at the project root. Skip the first command for a check of the saved archive.

```sh
seq 80500 80519 | xargs -P 4 -n1 "$PY" experiments/005/run.py
"$PY" experiments/005/score.py
"$PY" experiments/005/verify.py
"$PY" experiments/005/report.py
python3 build_index.py
```

pm8/completion.py fits the inverse and selects a peer. Each seed's NumPy archive stores the exact messages, candidates' calibration costs, linear maps, coded estimates, decoded outputs and physical targets. Each case has 48 contiguous groups of 64 time points. Outputs are ordered by MODELS in run.py, then child now and parent +12. Input planes hold left, aligned context, held parent, delayed context, selected peer and the two relevant peer lower codes. The interactive view includes the first three gaps. Summaries use all 48.

## Experiment 006 · Active observation

Open [report 006](experiments/006/report.html). With the 002 environment exports from the repository root, skip the first command to use the supplied 40 files.

```sh
seq 80600 80619 | xargs -P 4 -n1 "$PY" experiments/006/run.py
"$PY" experiments/006/score.py
"$PY" experiments/006/verify.py
"$PY" experiments/006/report.py
python3 build_index.py
```

The request policy lives in pm8/attention.py. Each compressed NumPy file stores both possible requests and primary forecasts, choice histories, delayed sensory consequences, predicted gains, fixed calibration maps, decoded outputs and external targets. The trial axis has 320 entries. The model axis follows MODELS in run.py. Audit logic checks prefix independence with all unchosen requests masked, recreates outputs, verifies intervention timing and replays a full seed per domain. The invalid directory preserves the initial mistimed dial simulation and is excluded from all estimates. The optional fork_block parameter in experiments/003/run.py defaults to its original block 24. Experiment 006 uses block 20.

## Experiment 007 · What a neighbor needs

The [interactive report](experiments/007/report.html) includes the registered comparison and a separate [diagnostic](experiments/007/DIAGNOSTIC.md). Use the 002 environment exports from the project root. To audit saved data, omit the first and third commands.

```sh
seq 80700 80719 | xargs -P 4 -n1 "$PY" experiments/007/run.py
"$PY" experiments/007/score.py
"$PY" experiments/007/diagnostic.py
"$PY" experiments/007/verify.py
"$PY" experiments/007/report.py
python3 build_index.py
```

pm8/message.py implements the projection with a potentially different output space. Archives preserve the original 49,152 prediction slots plus causal warm-up, observations, symbols, truth labels for evaluation, projections, quantized messages, first consumer heads, baseline weights, uncompressed predictions and losses. score.decode reconstructs all primary predictions from block 4 to 12 using zero-based block numbers 3–11. Diagnostic records use the same inputs and separate fixed heads. The initial subfolder preserves the original differences for the corrected training boundary and is excluded from analysis. verify.py checks saved codes and predictions against the maps, regenerates every stream, replays both fits on a seed and perturbs the test suffix to test for leakage.

## Experiment 008 · Multi-listener transfer

Open [report 008](experiments/008/report.html). From the root, use the environment exports from 002. Skip the first command when auditing the supplied records.

```sh
seq 80800 80819 | xargs -P 4 -n1 "$PY" experiments/008/run.py
"$PY" experiments/008/score.py
"$PY" experiments/008/verify.py
"$PY" experiments/008/report.py
python3 build_index.py
```

pm8/message.py now factors out input whitening for multiple projections. A single return group retains the 007 projection. The 008 archives contain every map and fixed head, seed, block scores and every 32nd origin with matched inputs, messages, predictions and targets. world(seed) reconstructs the full stream. The numerical checks regenerate each unsampled forecast, verify code precision and costs, and check isolation from transfer and test data. Blocks in code are zero-based. Results in the report are numbered 1–10.

## Experiment 009 · Connection selection

Open [report 009](experiments/009/report.html) from the notebook. Run from the root with the 002 environment exports. Skip the first command to audit the 60 saved records.

```sh
seq 80900 80919 | xargs -P 4 -n1 "$PY" experiments/009/run.py
"$PY" experiments/009/score.py
"$PY" experiments/009/verify.py
"$PY" experiments/009/report.py
python3 build_index.py
```

pm8/connections.py implements a temporary contact, two production slots and group validation. Archives record each contact, link birth times (−1 means absent), epoch paths, matched samples every 64 ticks and loss sums cut at epoch, switch and recovery boundaries. The report embeds every eighth sample. The first three model rows are group, marginal and locked, then given routes, local only and, for the interaction, privileged joint access. world(seed,case) reconstructs the full streams. verify.py checks all decisions with an independent cost table, regenerates forecasts, checks matched inputs and perturbs future observations.

## Experiment 010 · Pooled interaction search

Open [report 010](experiments/010/report.html). With the environment exports from 002, skip the first command to reproduce the reported numerical results from saved data.

```sh
seq 81000 81019 | xargs -P 3 -n1 "$PY" experiments/010/run.py
"$PY" experiments/010/score.py
"$PY" experiments/010/verify.py
"$PY" experiments/010/report.py
python3 build_index.py
```

Each archive contains the address draws, matched presence and absence controls, screening scores, validation gains, maps, forecasts, costs and samples for one neighborhood size. Candidate indices are zero-based in the archive. The report displays one-based addresses. pm8/coincidence.py implements the screening statistics. The sparse reference uses preselected entries of the exhaustive matrix. The replay audit recomputes every seed and checks the leading scores by direct outer products. Elapsed times vary on regeneration. They are excluded from the equality check. Fresh runs replace the archived times, so use a separate project copy for replication.

## Experiment 011

From the repository root, with NumPy installed and PY set to the interpreter, run

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
seq 81100 81119 | xargs -P 3 -n1 "$PY" experiments/011/run.py
"$PY" experiments/011/score.py
"$PY" experiments/011/verify.py
"$PY" experiments/011/report.py
python3 build_index.py
```

Each seed produces a symbols and angles NPZ. The archives retain the generating seed, all sender maps, upper fits, first heads, block losses, diagnostic scores and 32 evenly spaced matched samples per block. Recreate every observation with world(seed, domain) in run.py. The 32 forecast samples in each scored block start at offset zero and advance by 128. The verification script replays every run, reconstructs all forecasts with the original consumers, checks lower feedback products and compares counterfactual labels and future observations. Exact numerical replay uses the same NumPy and linear algebra environment. Changes to singular vector orientation can affect the unaligned control.

## Experiment 012

Use the same environment as 011. From the root run

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
seq 81200 81219 | xargs -P 3 -n1 "$PY" experiments/012/run.py
"$PY" experiments/012/score.py
"$PY" experiments/012/verify.py
"$PY" experiments/012/report.py
python3 build_index.py
```

The runner imports experiment 011 unchanged. Each of the 40 NPZ archives contains the seed, original fits, slow and repair weights, complete test-period codes stored as integers 0–63, event masks, counts, subgroup errors and 24 matched examples per subset. Decode codes with v / 10.5 − 3. The four test blocks start at origin 53,254. Use world(seed, domain) and forecast(seed, domain, world_record) in run.py to reconstruct every sample. The order of methods and groups is in summary.json. Verification reconstructs the aligned cycle forecasts and listener losses and writes diagnostic.json with exploratory clear-input factor recovery in seed order. These diagnostic probes do not affect any fit or decision.

## Experiment 013

Use the same interpreter and single-threaded linear algebra settings as 012. From the project root run

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" experiments/012/verify.py
seq 81300 81319 | xargs -P 3 -n1 "$PY" experiments/013/run.py
"$PY" experiments/013/score.py
"$PY" experiments/013/verify.py
"$PY" experiments/013/report.py
python3 build_index.py
```

An optional probe_rng in experiments/012/run.py supplies an unfaded measurement with independent noise. Omit it to reproduce the original world exactly. Per-lifetime archives contain probe availability, action indices, observations, both consumers' full predicted and actual outcomes, local credit, policy fits and stopping boundaries. Codes primary, answer and slow decode as v / 10.5 − 3. Array indices start at zero and report labels at one. The last waiting value is negative infinity to force the final check. The first eight batches are random and have unused zero score fields. The verifier reconstructs paid decisions with unobserved outcomes hidden, compares baseline forecasts with unmodified 012 streams, and checks primary and windowed savings.

## Experiment 014

Run from the repository root using the interpreter and numerical environment above.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
seq 81400 81419 | xargs -P 3 -n1 "$PY" experiments/014/run.py
"$PY" experiments/014/score.py
"$PY" experiments/014/verify.py
"$PY" experiments/014/report.py
python3 build_index.py
```

Each seed produces four NPZ archives with paired immediate and delayed conditions in each world. Each contains all pre-block lower maps, deployed, trial and first readers, unaided predictors, per-block errors and 16 matched samples per block. Use world(seed, domain, mode) in run.py to regenerate inputs. A packed reader holds 14 means, a row-major 14 by 2 projection and a 3 by 2 ridge head. Zeros denote an absent correction. Timing indices are zero-based and missing sustained uses are marked −1. The first-reader diagnostic retains the unaided fit from the block of successful validation. All deployed policies use the rolling unaided predictor. The replay audit independently reconstructs forecasts and original readers, checks the alignment references, and changes future observations and schedule metadata.

## Experiment 015

From the project root, using the environment described above, run the following commands in order.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
seq 81500 81519 | xargs -P 3 -n1 "$PY" experiments/015/run.py
seq 81500 81519 | xargs -P 3 -n1 "$PY" experiments/015/audit.py
"$PY" experiments/015/score.py
seq 81500 81519 | xargs -P 3 -n1 "$PY" experiments/015/verify.py
"$PY" experiments/015/verify.py
"$PY" experiments/015/report.py
python3 build_index.py
```

Each run archive holds the 32 proposal versions, bank contents, packet selections, losses, event schedules, ten samples per complete return event and generating seed. In stored and selected, version IDs refer to the block in which the version predicted. A negative ID denotes an empty slot or the local baseline. The 464 entries of a route encode 390 lower-map values, 26 base coefficients and 48 upper-reader values. Experiment 015 uses pm8/repertoire.py. The checks directory stores independent reconstructions and the exploratory comparison of reversed tie order. Both verification invocations are required for a full re-audit. Re-running verify.py with a seed replays that lifetime on both worlds. Without a seed it checks the summary and perturbations across switch boundaries.

## Experiment 016

From the project root with the environment above, regenerate the paired histories and three possible futures, score them, audit each lifetime and rebuild the offline notebook.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
seq 81600 81619 | xargs -P 3 -n1 "$PY" experiments/016/run.py
"$PY" experiments/016/score.py
seq 81600 81619 | xargs -P 3 -n1 "$PY" experiments/016/verify.py
"$PY" experiments/016/verify.py
"$PY" experiments/016/report.py
python3 build_index.py
```

The 80 archives in experiments/016/runs contain each seed in both domains with history 0 (frequent A) or 1 (frequent B). They store live weights, retained versions, traces, packet decisions, losses, sampled replay indices, fixed-version scores and observations and forecasts for the inspection panel. A route ID denotes its originating block. Negative IDs denote empty slots or the unaided prediction. The memory policies in pm8/consolidation.py share the learner in pm8/repertoire.py. To audit the supplied archives skip run.py. With a seed, verify.py reconstructs both contexts and both histories, checks replay from absolute sample indices and independently recomputes predictions. Without a seed it checks the summary and causal perturbations.

## Experiment 017

Run from the project root with the Python and NumPy versions above. To audit the saved data without replacing the archives or diagnostic, start with the environment export and skip run.py, score.py and diagnose.py.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
seq 81700 81719 | xargs -P 3 -n1 "$PY" experiments/017/run.py
"$PY" experiments/017/score.py
"$PY" experiments/017/diagnose.py
seq 81700 81719 | xargs -P 3 -n1 "$PY" experiments/017/verify.py
"$PY" experiments/017/verify.py
"$PY" experiments/017/report.py
python3 build_index.py
```

The 80 archives in experiments/017/runs pair two speeds per world and seed. Each stores inputs, outcomes, codes, pulses and all predictions for blocks 8–12, plus thresholds and double-precision error sums for blocks 1–12. Blocks 1–2 initialize the hierarchy. Use original-listener results from block 6 onward. Clock and model order are in run.py. Row t of y is the outcome due one tick after origin t. The two exploratory checks in diagnose.py produce diagnostic.json separately from summary.json. With a seed, verify.py regenerates both worlds and speeds, checks held messages and original forecasts, and tests causality and boundary-label isolation. With no argument it audits the summaries across seeds. The reusable source, upper projection and listener are in pm8/events.py.

## Experiment 018

From the project root with the environment above, run the following commands. To audit the existing records without replacing them, omit run.py, score.py and diagnose.py.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
seq 81800 81819 | xargs -P 3 -n1 "$PY" experiments/018/run.py
"$PY" experiments/018/score.py
"$PY" experiments/018/diagnose.py
seq 81800 81819 | xargs -P 3 -n1 "$PY" experiments/018/verify.py
"$PY" experiments/018/verify.py
"$PY" experiments/018/report.py
python3 build_index.py
```

Each of the 40 archives in experiments/018/runs stores a shared physical stream and three listener continuations in the order repeat, brief fault and sustained fault. Pulse origins and probe columns (stretch start, intervention, first future, second future, end) are absolute ticks. Subtract CUT for indices into x, b, z, y, signals and state. The y entry belongs to the prediction made at that origin and becomes available one tick later. Arrays pred, down, age, chosen and evidence use the pulse index. Model order appears in run.py. The reusable alternative-history code is in pm8/revision.py. The seeded verification regenerates training and interventions, checks proposal timing and readouts and perturbs unseen outcomes. Run the unseeded verification to audit the aggregate scores and separate post hoc diagnostic.

## Experiment 019

Run from the project root in the environment above. For a read-only audit of saved runs and summary data skip run.py, score.py, diagnose.py, report.py and the index build.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
seq 81900 81919 | xargs -P 3 -n1 "$PY" experiments/019/run.py
"$PY" experiments/019/score.py
"$PY" experiments/019/diagnose.py
seq 81900 81919 | xargs -P 3 -n1 "$PY" experiments/019/verify.py
"$PY" experiments/019/verify.py
"$PY" experiments/019/report.py
python3 build_index.py
```

The 80 archives under experiments/019/runs contain two tempi for each of 20 seeds in two worlds. Each stores the noisy stream x, motif and offset design, physical event starts, detector times, training cutoff, issued predictions, error codes, five retrieved addresses per memory, all downward messages and forecasts and the final and original listener weights. Times are absolute tick positions. Addresses index detected arrivals. The rows array gives motif, offset, test group and repetition. Training group and repetition are −1. Test groups 0, 1 and 2 denote withheld, seen and novel. Model order and learning code are in pm8/recall.py. The projected control returns one axis on scalar data and two on two-dimensional data. The seeded verification independently sorts all four memory searches for the scored examples, refits listeners, checks paired inputs, replays both speeds and tests causal cuts. The unseeded verification checks aggregate results and the separate exploratory diagnostic.

## Experiment 020

Use the project root and environment above. For a read-only check run just the environment export and the two verify.py commands.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
seq 82000 82019 | xargs -P 3 -n1 "$PY" experiments/020/run.py
"$PY" experiments/020/score.py
"$PY" experiments/020/diagnose.py
seq 82000 82019 | xargs -P 3 -n1 "$PY" experiments/020/verify.py
"$PY" experiments/020/verify.py
"$PY" experiments/020/report.py
python3 build_index.py
```

The 80 archives in experiments/020/runs use seed, teaching stream and receiving stream in that order. The four settings share each seed and are paired. Test arrays cover 2,036 origins following 5,090 teaching events. The odd mask selects 1,018 held-out origins. The two edits arrays hold forecasts after changing the first contributing address or a matched unused one, in mask order. Lag indices are zero-based internally. Model order is in run.py. The weighted controller and comparisons are in pm8/relevance.py. Training stores squared errors for blocks 2–9 on the teaching stream. Regenerate the training trajectory with world and learn in run.py. The seeded verifier checks reconstruction, control fits, causal timing, listener isolation, a sample of memory searches and the effects of interventions. The aggregate verifier checks summary.json and the separate exploratory Tensor compression in diagnostic.json.

## Experiment 021

Use the project root and environment above. For a read-only check run just the environment export and the two verify.py commands.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
seq 82100 82119 | xargs -P 3 -n1 "$PY" experiments/021/run.py
"$PY" experiments/021/score.py
"$PY" experiments/021/diagnose.py
seq 82100 82119 | xargs -P 3 -n1 "$PY" experiments/021/verify.py
"$PY" experiments/021/verify.py
"$PY" experiments/021/report.py
python3 build_index.py
```

The 120 archives in experiments/021/runs cover seeds 82100–82119, three laws and two teaching streams. Each contains tests on both streams. For the 1,019 scored origins, test index i corresponds to group i+5 in the 1,024-row x and cue arrays. The edits array contains (group age, fast slot) for contributing, unused slot and unused group edits. Indices start at zero. Prediction order follows METHODS in run.py. The lows and highs arrays omit Baseline, whose 36 coefficients are stored separately as base. Training states have axes rule, block, level and parameter. The 99 doubles hold 27 means, a 27 × 2 projection and a 3 × 6 reader. Training messages, returns and routes are saved in single precision. Replay world and simulate in run.py for the exact training data and double-precision calculations. The repeated operation is in pm8/cascade.py.

The seeded checks regenerate the archives, reconstruct actual delayed returns, predictions and interventions, and perturb outcomes to check update timing. The aggregate check verifies all scores, decisions and diagnostic.json. The latter contains an exploratory scale adjustment performed after the registered result. The report embeds four illustrative examples per setting and seed, rounded to six decimals. Use the archives for full precision.

## Experiment 022

Use the project root and environment above. For a read-only check run just the environment export and the two verify.py commands.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
seq 82200 82219 | xargs -P 3 -n1 "$PY" experiments/022/run.py
"$PY" experiments/022/score.py
"$PY" experiments/022/diagnose.py
seq 82200 82219 | xargs -P 3 -n1 "$PY" experiments/022/verify.py
"$PY" experiments/022/verify.py
"$PY" experiments/022/report.py
python3 build_index.py
```

The 40 archives in experiments/022/runs contain five policies on each of 20 seeds and two training streams. Regenerate observations, cue histories, hidden choices, targets, the alternate sensor-only outcomes and both transfer streams with world(seed, teacher) in run.py. Each pred array has axes policy, training block, group, generation and content coordinate. Generation order is live, after 6, after 12 and after 20. Zero placeholders before a copy exists are masked. Transfer arrays use policy, amplitude, scored origin, generation and coordinate. The first scored origin has index 5 in the original block. The 99-parameter states follow experiment 021 and incorporate the most recent gain. Gain records the multiplier applied at that refit. Stats hold raw RMS, transmitted RMS and RMS weight length during the block. Messages and returns are unsigned six-bit codes decoded as code/10.5 − 3, with 255 marking missing returns for Freeze. Issued prediction records are single precision. Refits use double precision.

The registered scores are in summary.json and the separate diagnostic in diagnostic.json. Seed checks replay predictions and returns, reconstruct histories and frozen readers from local states and repeat the sensor-only intervention. Aggregate checks rebuild the tables, decisions and transfer errors. The interactive report rounds embedded values to six decimals. Its first and largest-loss windows are illustrative, while plotted trajectories retain every scored block.

## Experiment 023

Use the project root and environment above. For a read-only check run just the environment export and the two verify.py commands.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
seq 82300 82319 | xargs -P 3 -n1 "$PY" experiments/023/run.py
"$PY" experiments/023/score.py
"$PY" experiments/023/diagnose.py
seq 82300 82319 | xargs -P 3 -n1 "$PY" experiments/023/verify.py
"$PY" experiments/023/verify.py
"$PY" experiments/023/report.py
python3 build_index.py
```

The 40 archives under experiments/023/runs cover 20 seeds in each training direction. Use world(seed, training_domain) in run.py to reconstruct both fast streams, all cues, hidden slots, prehistory and outcomes. The test stream uses the other type of content. Current endpoints equal last minus phase. Lower slots count back from the endpoint. Upper ages count back in queries. Positive lag means an earlier endpoint.

For train and test the pred arrays contain query, method and coordinate in METHODS order. The old reader uses zero placeholders in the first 12 blocks, masked from scoring. Phase contains choices for the first four methods. Truth stores the true lag, target stores the observed outcome and proposal contains Search’s six provisional forecasts. Predictions are single precision, while computation uses double precision. The states, gain and ret arrays start with method and training block. State format follows 021. Returns are six-bit integers decoded as code/10.5 − 3. Coef contains Flat and Shared flat coefficients after refitting.

The common implementation is in pm8/alignment.py. Seed checks reconstruct histories, forecasts and decisions, then change outcomes to test causal order. Aggregate checks recompute all scores and the separate diagnostic. In summary.json each numeric phase row contains count, ten savings, four exact accuracies, four absolute tick errors and six Search lag frequencies. The report embeds rounded data from three 26-query transfer excerpts per seed and direction. Rebuilds use the saved forecasts and generated fast stream.

## Experiment 024

Use the project root and environment above. For a read-only check run just the environment export and the two verify.py commands.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
seq 82400 82419 | xargs -P 3 -n1 "$PY" experiments/024/run.py
"$PY" experiments/024/score.py
"$PY" experiments/024/diagnose.py
seq 82400 82419 | xargs -P 3 -n1 "$PY" experiments/024/verify.py
"$PY" experiments/024/verify.py
"$PY" experiments/024/audit_architecture.py --check
"$PY" experiments/024/report.py
python3 build_index.py
```

The 40 archives under experiments/024/runs cover 20 seeds in both directions. The generator and base learner import the preserved 023 implementation. Recreate both streams with prior.world(seed, training_domain) in run.py and the added observed pairs with context. The encoder and lag reader are in pm8/anticipation.py. States, gain and ret refer to the underlying Search learner, labels to the six-way delayed provisional winner indices, expect and instant to each context unit's aligned projection and reader, and direct and compass to the response regression coefficients.

Training predictions have axes query, method, coordinate. Test predictions add a leading condition axis. TESTS and METHODS list the order in run.py. The phase arrays use Guard, Search, Expect and Instant. Gates are true for context use in Guard, guarded Direct and guarded Compass. Cost is cumulative Expect minus Search error before choice. Age gives the true source age for each response. The block-12 reader's placeholders before it exists are masked. Observations and predictions are stored in single precision, fits in double. In summary.json each row gives the sample count, twelve savings, four exact lag accuracies and three context-use fractions. diagnostic.json is the separate exploratory analysis.

The runtime inventory architecture.json covers one complete replay in each direction on seed 82400 including control methods. To regenerate it omit --check. The cross-experiment review is in EVIDENCE.md and the Goal section of index.html.

## Experiment 025

From the project root use Python 3.13.12 with NumPy 2.5.5. For a read-only audit run the exports and both verify.py lines. The run.py command writes the 40 archives, so use a fresh copy for full replication.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p experiments/025/runs
seq 82500 82519 | xargs -P 3 -n1 "$PY" experiments/025/run.py
"$PY" experiments/025/score.py
"$PY" experiments/025/diagnose.py
seq 82500 82519 | xargs -P 3 -n1 "$PY" experiments/025/verify.py
"$PY" experiments/025/verify.py
"$PY" experiments/025/report.py
python3 build_index.py
```

The implementation is in pm8/stream.py. In each runs archive x holds the observations. The array pred[t, method] forecasts x[t+1] in METHODS order from run.py. The original reader becomes available after 2,048 outcomes. The arrays starts, durations, clean, alternate and odd describe the generator. The seven cf forecasts replay alternative beginnings at the sequence indices PROBE. They do not feed into later forecasts.

Detected events occur at times. The arrays due and positions map delivery ticks to event indices. Entries in slots address cells, and source gives the origin tick of the transition whose result was last stored. The following detected event is the write time. A negative source means no match. The arrays fast and down contain changes, and coeff contains the fitted gains in blocks of 128 ticks. Only Clock and Informed time use true boundaries. The summary.json rows follow the named methods and windows. The separate diagnostic.json holds the exploratory single-bank and earlier-endpoint comparisons. The report embeds seven paired replays and two high-error examples per seed and world.

## Experiment 026

Run in the project root with Python 3.13.12 and NumPy 2.5.5. Use a separate copy for regeneration. The read-only audit requires the exports and both verify.py commands. It regenerates the 40 lifetimes and their exploratory replays in memory.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p experiments/026/runs experiments/026/diagnostics
seq 82600 82619 | xargs -P 4 -n1 "$PY" experiments/026/run.py
"$PY" experiments/026/score.py
seq 82600 82619 | xargs -P 4 -n1 "$PY" experiments/026/diagnose.py
"$PY" experiments/026/diagnose.py
seq 82600 82619 | xargs -P 4 -n1 "$PY" experiments/026/verify.py
"$PY" experiments/026/verify.py
"$PY" experiments/026/report.py
python3 build_index.py
```

Each seed has two main archives and two diagnostic archives. The main files store x by tick and coordinate, levels and durations by waypoint, begins by sequence in waypoint indices, and combos, m, repeats, f and g for the generator. The model receives x and an initialization seed. pm8/trace.py uses the 025 associative rule in pm8/stream.py. The content array holds change predictions indexed by detected event, method in METHODS order and coordinate. Add the last observed sample to obtain the content forecast. The times array locates detected events. For actual forecasts add content[pos] times gains[due // 128] per method to x[due], and use Copy elsewhere. Old is defined after 12,000 resolved events. It shares the current Shared tick gain.

The arrays slots and source give cell and previous transition origin. Negative source means no match. The trace contains active earlier addresses with negative padding. The array z contains two message coordinates, reader the effective current matrices and frozen the saved matrices. The cost array counts keys inspected for the ordinary and long banks. The recency archives contain the alternative change forecast and gains, the address history, savings and membership flags for each opening. In summary.json and diagnostic.json the window order follows LABELS in score.py. The offline report uses the raw observations and saved forecasts for every novel pair plus the worst late B and familiar return per seed and world.

## Experiment 027

Run from the root with Python 3.13.12, NumPy 2.5.5 and a C++17 compiler. The snapshot omits machine-specific shared libraries. The compile script creates parts.so and whole.so next to the experiment scripts. For verification of existing records use the exports, compilation and both verify.py commands. Use a separate copy for regeneration.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sh experiments/027/compile.sh
mkdir -p experiments/027/runs experiments/027/diagnostics
seq 82700 82719 | xargs -P 4 -n1 "$PY" experiments/027/run.py
"$PY" experiments/027/score.py
seq 82700 82719 | xargs -P 4 -n1 "$PY" experiments/027/diagnose.py
"$PY" experiments/027/diagnose.py
seq 82700 82719 | xargs -P 4 -n1 "$PY" experiments/027/verify.py
"$PY" experiments/027/verify.py
"$PY" experiments/027/report.py
python3 build_index.py
```

The main archives contain seed, domain, case and order. Use run.world with those four values to regenerate the exact raw tick stream x and its annotations. The first 2,304 sequences form the continuous training stream. The last 32 are independent continuations of that stream, stored consecutively for convenience. The arrays times and bounds index detected readings and delimit the training events and the 32 separate probes. pm8/parts.cpp clones its state before resolving the last training transition. The observation resolving that transition is supplied separately in each branch. Only measured readings, seeded initial weights and lookup tables reach the learner. The current key and trace use detected events.

The content array stores changes by event, method and coordinate in single precision. The query array indexes each ending’s available forecast. Negative indices denote unavailable startup rows and should be masked. The forecast and state arrays retain double precision for endings, with the latter holding two message values and flattened effective reader weights. Meta columns give short and long search counts, short address, match flag and active row counts for Parts, Whole and Slots. The arrays due and pos link scheduled training ticks to events. Gains are per 128-tick block. Probe_gain includes the scheduling mask for each ending. Add the forecast change to the current reading for the content test, multiplying the change by the appropriate gain first for the actual tick test.

The diagnostic archives contain first and second rule predictions and timing gains for Whole and its four exploratory controls in diagnose.NAMES order, summary rows and paired direction counts. The summary.json and diagnostic.json window order follows score.LABELS. Scores and HTML rebuild from the saved records and deterministic generator. Replaying on other compilers or numerical backends can produce small floating point differences. The audit checks exact reruns on the originating backend.

## Experiment 028

From the project root use Python 3.13.12, NumPy 2.5.5 and a C++17 compiler. The snapshot contains source for the shared libraries. Build both since the audit checks the prior implementation. For a read-only measurement audit run the exports, compiles, both verify.py commands and replay_audit.py. Regenerate the archives in a separate copy.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sh experiments/027/compile.sh
sh experiments/028/compile.sh
mkdir -p experiments/028/runs experiments/028/diagnostics
seq 82800 82819 | xargs -P 4 -n1 "$PY" experiments/028/run.py
"$PY" experiments/028/score.py
seq 82800 82819 | xargs -P 4 -n1 "$PY" experiments/028/diagnose.py
"$PY" experiments/028/diagnose.py
seq 82800 82819 | xargs -P 4 -n1 "$PY" experiments/028/verify.py
"$PY" experiments/028/verify.py
"$PY" experiments/028/replay_audit.py
"$PY" experiments/028/report.py
python3 build_index.py
```

The 160 main records each include the seed, domain, case and order for exact regeneration with run.world, which imports the generator, detector and clock of 027. Use score.load to load both the record and the generated input. The first 2,304 sequences are continuous. The last 32 are isolated continuations. The times, bounds, query, content, forecast, due, pos, gains and probe_gain conventions follow 027 with the new METHODS order. The first six methods include privileged controls True route and Expert at indices 4 and 5. Only those two receive the labels array. Old shares Select’s timing gain. Negative query indices mark unavailable startup data. All reported content windows begin after calibration.

pm8/context.cpp includes the prior bank, trace and predictive update from pm8/parts.cpp. The array log stores every event’s decision variables in FIELDS order. The array state stores the ending rows at double precision. The alarm, route and gate are computed before resolving the forecast. The score is the mean normalized replay advantage. Split use is recorded in use. The field recognized gives the proposed context, zero for the first, one for the second, and negative before the proposal. Visits counts valid replay packets rescored. Compare against the independently reconstructed final-block decisions for seed 82800 using replay_audit.py.

Diagnostic files index rule, combination, method and coordinate for predictions. The first 16 combinations per rule are the original new probes, the next 48 are separate continuations reusing the last training round of that rule. The array target is a change. The alone columns subtract the Local change after fitting. Their scheduling is undefined. Summary windows in summary.json follow score.LABELS and diagnostic.json uses new, familiar and combined in order. Exact reruns were tested on the originating numerical backend.

## Experiment 029

Run from the root with C++17 and NumPy. The verified environment was Python 3.13.12 with NumPy 2.5.5. The 028 library is used only for audit comparisons. The numerical checks for exact reproducibility assume the same backend.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sh experiments/028/compile.sh
sh experiments/029/compile.sh
mkdir -p experiments/029/runs experiments/029/diagnostics
seq 82900 82919 | xargs -P 4 -n1 "$PY" experiments/029/run.py
"$PY" experiments/029/score.py
seq 82900 82919 | xargs -P 4 -n1 "$PY" experiments/029/diagnose.py
"$PY" experiments/029/diagnose.py
seq 82900 82919 | xargs -P 4 -n1 "$PY" experiments/029/verify.py
"$PY" experiments/029/verify.py
"$PY" experiments/029/report.py
python3 build_index.py
```

To rebuild from saved records run just the final two commands with the same environment. The report embeds the new probes and one familiar failure per run. The notebook and all numbered reports open directly from disk.

Use score.load(seed, domain, case, order) to combine a compressed record with the exact stream from run.world. Each run contains 2,304 training sequences and two groups of 64 continuations in training order. Within a group the 16 withheld pairs precede the final 48 training examples of that rule. Driven runs repeat the same 128 continuations with the input reversal. Match familiar examples across rules by pair identity. The two final rounds have independent shuffles. Count resampling units by seed.

The arrays times and bounds identify arrivals and cumulative branch ends. Each query indexes the arrival used for a forecast, with negative values during startup. Forecast and content give proposed changes in METHODS order at the scored endings and at every detection respectively. Log and state use FIELDS order for all detections and for endings. Only Best source at index 8 has outcome access. To reconstruct training tick forecasts add content[pos] times gains[due // 128] at due ticks and copy elsewhere. Probe multipliers in probe_gain already include schedule masking. The first 12,000 arrivals precede the Old snapshot, so its all-tick score is omitted. The diagnostic records give Refit changes in pred, paired weights in coeff and timing multipliers in probe. See score.LABELS for summary windows. The diagnostic was designed after the main scores were inspected.

## Experiment 030

Run from the root with a C++17 compiler and NumPy. Verified with Python 3.13.12 and NumPy 2.5.5. Exact replay checks assume the same numerical backend.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p experiments/030/runs
sh experiments/030/compile.sh
"$PY" experiments/030/run.py
"$PY" experiments/030/score.py
sh experiments/030/compile_factor.sh
"$PY" experiments/030/diagnose.py --replay
seq 83000 83019 | xargs -P 3 -n1 "$PY" experiments/030/verify.py
"$PY" experiments/030/verify.py
"$PY" experiments/030/report.py
python3 build_index.py
```

With saved records, run the final two commands using the same Python environment. To rebuild both summaries first run score.py and diagnose.py without --replay. The report works from disk with the data embedded. It includes 128 consecutive predictions at each of three windows for all seeds and streams.

Use run.load(seed, name) for seeds 83000–83019 and Waves, Store or Noise. Store is labeled Reservoir in the interface. In a main archive, pred[t] follows run.METHODS and predicts x[t+1] from readings through x[t]. The three stretches begin at forecast indices 0, 8192 and 16384. The first and second axes of weights select snapshot or final and Error or Reading. Release[t] identifies a discharge at the target, stored as the lower-case key release. The learner receives x alone. The clean array and parameters support auditing. The diagnostic files store pred in diagnose.EXTRA order. Separate reproduces Reading and shares its display row. Summary windows use score.SLICES plus release and ordinary masks. Each row of the exploratory summary stores Local followed by the five replay methods. Each column of the exploratory mean omits Local. Differences follow diagnose.PAIRS.

The update rule is implemented in pm8/continuous.cpp. The snapshot time is used only for recording and evaluating old readers. Forecasts are issued before their outcomes enter the learner. The secondary C++ replay in experiments/030/factor.cpp isolates credit assignment and normalization after inspecting the registered scores. The audit reconstructs the updates independently using prefix sums of resolved feature increments.

## Experiment 031

From the project root with C++17 and NumPy, use the following commands. The original environment used Python 3.13.12 and NumPy 2.5.5. Exact regeneration assumes the same numerical backend.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p experiments/031/runs
sh experiments/031/compile.sh
seq 83100 83119 | xargs -P 4 -n1 "$PY" experiments/031/run.py
"$PY" experiments/031/score.py
sh experiments/031/compile_diag.sh
"$PY" experiments/031/diagnose.py --replay
"$PY" experiments/031/verify.py
"$PY" experiments/031/report.py
python3 build_index.py
```

For the offline report from archived runs use the last two commands with the same environment. To rebuild summaries first run score.py and diagnose.py without --replay. The wave and reservoir processes are imported from 030/run.py. They need no compiled 030 library here. Open index.html directly.

Load each record with run.load(seed, world, gain) using seeds 83100–83119, Waves or Store, and ordinary or weak. Inputs x are integer sensor codes in units of .30. Schedule uses zero for AB and one for BC. The pair array given to the update function contains only the two active sensors. The full x is used by the evaluator. The array loss gives training squared error averaged over three coordinates for each tick, direction (forward then reverse) and method. Stale uses the previous probe code, which may have been absent in the training pair. It is a timing control only.

The probe array pred indexes run.TICKS, run.DIRS, run.METHODS and output coordinate in that order. Shared codes are integer units of .10 per source. Read a probe as pred[j,d,m] and its target as .30 times x[TICKS[j],DST[d]]. Probes never enter updates. States are stored at multiples of 1024 before learning and after the last tick. Each row contains Shared, Anchor, Free reader and Free sender in four blocks of 18 entries, followed by Relay, Wide forward and Wide backward in three blocks of 18 entries, then the six saved weights of the original A reader. Each block uses row-major order. Every observation following the first saved A matrix is read with live Shared weights for sending.

The secondary diagnostic records cover the last 2048 probes. In their pred arrays the third index selects unmodified Shared, rescaled Shared and Shared routed through a predicted B. Ratio stores h squared. In diagnostic.json, each row holds the mean factor, three weaker endpoint savings, three weakest trained-neighbor savings, three amplitude ratios and three fractions of coordinates at the output limit. See PROTOCOL.md for the exploratory decision. The interactive examples use eight evenly spaced ticks and four matched failures for each seed and process. The main audit reconstructs all lifetimes together with NumPy and checks the saved losses and state snapshots.

## Experiment 032

Run from the project root with a C++17 compiler and NumPy. Recorded with Python 3.13.12 and NumPy 2.5.5. For a full reproduction, use a fresh copy so the original records remain available for comparison.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p experiments/032/runs
sh experiments/032/compile.sh
seq 83200 83219 | xargs -P 4 -n1 "$PY" experiments/032/run.py
"$PY" experiments/032/score.py
"$PY" experiments/032/verify.py
"$PY" experiments/032/diagnose.py
"$PY" experiments/032/report.py
python3 build_index.py
```

For an offline rebuild from the saved summaries and runs, set the environment above and use the last two commands. Open index.html directly. The generator imports the processes from 030/run.py. The C++ implementation in pm8/routes.cpp includes the reciprocal rule from 031. The independent audit regenerates each run and reconstructs the updates in NumPy. The exploratory replay reads stored checkpoints and observations, writing per-seed 128-tick bins and recovery times to diagnostic.json. A null recovery time means the criterion was never sustained in the 2,048 ticks checked.

Use run.load(seed, world, case) from experiments/032 for Waves or Store and Connected, Independent or Permuted. Each NPZ file holds a lifetime. Schedule columns give source endpoint (0 for A, 1 for C), observed bridge and probe address (0–3). Multiply samples and target by .30. Samples contain the source and measured bridge. Target holds the unobserved simultaneous endpoint for evaluation only. Score next-reading forecasts against the next row's source only on a change of endpoint. Pred indexes tick, run.METHODS and coordinate, in physical units. The inspector includes twelve evenly spaced samples per window plus the tick of largest Check excess error over zero.

Choice holds Check, Echo, Link, Force and Locked addresses, with −1 for no route. Scores contain four entries each for Check, Echo and Link and one for Gate direct. Values below −100000 are unavailable. Probes contain outward and round-trip predictions. Edge_loss holds error and target power for the measured edge summed over both directions. State gives the 72 edge and 18 direct weights before each block of 1,024 and at the end. Known is reserved for the privileged reference. Ports, order and mix describe the generator. The protocol records the predeclared tests and the separate post hoc analysis.

## Experiment 033

Use a C++17 compiler and Python with NumPy. The recorded run used Python 3.13.12 and NumPy 2.5.5. Use a fresh copy for full reproduction so the archives remain available for comparison. From the project root run

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p experiments/033/runs
sh experiments/033/compile.sh
"$PY" experiments/033/run.py
"$PY" experiments/033/score.py
"$PY" experiments/033/verify.py
"$PY" experiments/033/diagnose.py
"$PY" experiments/033/report.py
python3 build_index.py
```

To rebuild just the report and notebook with the saved runs and summaries, set the environment and use the last two commands. Open index.html directly. The shared rule and comparisons are in pm8/modulation.cpp. The audit regenerates all data, replays every predictor independently in NumPy and checks the switch scores. Bitwise reproduction of the original simulator uses the recorded environment. The independent audit tolerates rounding of archived forecasts to single precision.

From experiments/033 use run.load(seed, name) with seeds 83300–83319, Common or Separate. Each NPZ contains x and y for all twelve sensors in A, B, C order, four per group. The generator records b, v, sign, noise and inverted outcomes. The ordinary learner receives no generator labels. Schedule and train give the active direction and the predictions on its four targets in run.METHODS order. Directions 0 through 3 are AB, BA, BC and CB. Train includes the Stale diagnostic using the previous tick even on inactive donors. It does not affect any updates.

Use early, final = run.probes(a) on the loaded dictionary. Early indexes ticks 3072–5119 with six paths in run.DIRS order. Final indexes 8192–12287 with the same six paths, then AC and CA with one donor inverted, then AC and CA with all four inverted. The last two axes are method and recipient. For final offset i and path d, targets are a['y'][8192+i].reshape(3,4)[run.DST[d]]. Use run.probes(a,'codes') for the pooled scalars in Shared, Stale, Fixed and Known order. State at each multiple of 1024 contains four blocks of 24 weights (baseline, reciprocal sensitivity, fast and fixed-reader), then four sets of 64 direct weights ordered by route, receiver, output and input. Old uses the A baseline and sensitivity at snapshot 4. The inspector includes 12 evenly spaced switch samples and the three maximum excess-error examples per direction. See PROTOCOL.md for the exploratory diagnostic.json definitions.

## Experiment 034

Run in a fresh project copy with NumPy and a C++17 compiler. The recorded environment had Python 3.13.12 and NumPy 2.5.5.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p experiments/034/runs
sh experiments/034/compile.sh
"$PY" experiments/034/run.py
"$PY" experiments/034/score.py
"$PY" experiments/034/verify.py
"$PY" experiments/034/diagnose.py
"$PY" experiments/034/report.py
python3 build_index.py
```

For an offline rebuild from saved summaries and runs, use the environment and last two commands. Open index.html directly. The main population is in pm8/affiliation.py. The generator imports experiments/033/run.py. The reference wrapper includes pm8/modulation.cpp. It needs no earlier binary. Verification uses an independent NumPy implementation and tests the masks, matched histories, paired scores and original readers.

From experiments/034 use run.load(seed, case) for 83400–83419 and World or Sensor. The paired branches are always adjacent in the simulator, World first. The archive records x, y, noise and coefficients b, v in A, B, C group order. Labels give zero-based signal membership, z gives both hidden signs. Schedule indexes AB, BA, BC, CB. Pred axes are tick, query (training, AC, CA), run.METHODS and recipient. For CA use pred[t,2,j,0] against y[t,0] for method j and A1. Only Grouped gets labels. Swap uses its twin's A1 sensitivity matrix in a read-only evaluation. Isolated contains the four A1-only forecasts of C at 8192. Code contains three donor group estimates before each update. Late uses the preceding estimate. State at multiples of 1,024 stores 24 baseline, 48 reciprocal, 24 supplied-group and 48 direct sketch coefficients. Reference stores 033 snapshots. Initial reciprocal weights have shape (12, 2, 2). Old keeps A's private and reciprocal weights at snapshot 4. See PROTOCOL.md for the exact windows and post hoc diagnostics. The paired inspector includes tick 8193, a middle disagreement per recovery bin excluding that first tick, tick 11263, and the two largest excess-error cases, one per branch.

## Experiment 035

Run these commands from the root of a fresh copy. The original run used Python 3.13.12, NumPy 2.5.5 and one BLAS thread. No compiler or earlier run files are required.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p experiments/035/runs
"$PY" experiments/035/run.py
"$PY" experiments/035/score.py
"$PY" experiments/035/verify.py
"$PY" experiments/035/diagnose.py
"$PY" experiments/035/report.py
python3 build_index.py
```

The last two commands with the environment above regenerate the offline pages from the saved runs and summaries. Open index.html directly. The shared implementation is in pm8/horizon.py and pm8/affiliation.py. The verifier independently reconstructs the updates and tests causal isolation. The exploratory diagnostics are separate from the registered decision.

From experiments/035 use run.load(seed, case) for 83500–83519 and Ordered or Scrambled. Each archive preserves the generator inputs, the two signs z, permutation order, sensor assignments labels, coefficients b and v, noise, initial weights init, inputs x and outcomes y. Schedule indexes AB, BA, BC, CB in that order. At tick t compare pred[t,g,m] to y[t,0:4] for g=0 (A) or y[t,8:12] for g=1 (C). Model m follows run.METHODS in order Shared, Joint, Frozen, Copy, Late, Direct, Old, Local, Live. The first five have corresponding two-coordinate forecasts packets[t,m] issued at 4*(t//4). Measured contains pre-update B estimates after seeing each tick’s outcomes. State snapshots at multiples of 1,024 including the end contain 24 baseline and 48 sensitivity weights, 256 each for Shared and Joint, 2,048 for Direct, 32 history values (newest first), and eight previous forecast values. Snapshot 4 supplies the frozen controls.

## Experiment 036

From the root of a fresh copy, use Python 3.13.12 with NumPy 2.5.5 to match the saved run. No compiler or previous raw data are needed.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p experiments/036/runs
"$PY" experiments/036/run.py
"$PY" experiments/036/score.py
"$PY" experiments/036/verify.py
"$PY" experiments/036/diagnose.py
"$PY" experiments/036/report.py
python3 build_index.py
```

With the stored records and summaries use the two exports and last two commands for just the pages. Open index.html directly. The simulator uses the 035 generator, pm8/horizon.py and pm8/affiliation.py. New inference and calibration are in pm8/center.py. The batch prefix calculation is equivalent to the block ring in verify.py. The verifier runs 035 again and separately checks the response maps, one-measurement solve, interventions, masks and scores.

From experiments/036 use run.load(seed,case) for 83600–83619, Ordered or Scrambled. For pred[t,g,m] the recipient groups are A and C with y[t,:4] and y[t,8:12] as targets. Model order is run.METHODS. Schedule indexes AB, BA, BC, CB. The early B measurement is y[t,4+pick[t]]. Early and residual contain its sensitivity and deviation from local prediction. P is the raw forecast issued at block start. Measured is the full B state at observation. Weights contains gain and blending coefficient. Codes stores Center, Current and History. The state rows at multiples of 1,024 contain 24 private, 48 sensitivity and 256 temporal weights followed by 32 history values. Snapshot 4 supplies Old.

For offset k in 0–1023 the actual tick is 7168+k. Compare tp[k] against twin[k,:4] and pred[7168+k,0] against y[7168+k,:4]. Only Ordered contributes to the paired decision. The display uses the natural Absent A coefficients in summary.json for Best on both versions, whereas each registered window fits its own retrospective reference. The time-bin diagnosis is exploratory.

## Experiment 037

Use a fresh copy and run from the project root. Python 3.13.12 and NumPy 2.5.5 match the saved runs. The generator and Dense comparison import the 035 and 036 simulation source files without reading any of their records.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p experiments/037/runs
"$PY" experiments/037/run.py
"$PY" experiments/037/score.py
"$PY" experiments/037/diagnose.py
"$PY" experiments/037/verify.py
"$PY" experiments/037/report.py
python3 build_index.py
```

Use the exports and final two commands for offline regeneration from the saved records and summaries. Open index.html. The sparse learner in pm8/partial.py keeps learning and read-only probes separate. The verification script checks the visibility diagnostic as well as the registered run, so generate diagnostic.json before verifying.

From experiments/037 load run.load(seed, case) for 83700–83719 and Ordered or Scrambled. At tick t, ref[t] is the zero-based B index observed before prediction and end[t] the sole later endpoint observation. Compare pred[t,g,m] against y[t,:4] for A (g=0) or y[t,8:] for C (g=1). Method order follows run.METHODS. Dense is a distinct population. Schedule codes follow AB, BA, BC, CB. The two inputs per sensor, all evaluator outcomes, signs, assignments, permutation, initial weights, noise and response parameters are retained. Only the evaluator interprets labels to define hidden targets.

For the first five methods raw[t,m] stores the packet estimate issued before the block starting at 4*(t//4). Multiply by gain[t//4,m] for its prior. Obs stores the two early sensitivities and residual. Each state row at multiples of 1,024 including the end stores 24 private weights, 48 sensitivity weights, five sets of 256 temporal weights, five histories of 32 values, eight previous Project priors and five rings of 64 pairs of gain statistics. Snapshot 4 supplies Old. Dense_state uses the layout of experiment 036. The inspector selects four visibility cases and the largest gain and loss of Recall relative to Project on hidden A during late absence, then return, both timing changes and the final packet.

## Experiment 038

From the root of a fresh copy run the following. The saved campaign used Python 3.13.12, NumPy 2.5.5 and one BLAS thread. The simulation imports earlier source files through 035 and needs no prior raw runs.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p experiments/038/runs
"$PY" experiments/038/run.py
"$PY" experiments/038/score.py
"$PY" experiments/038/diagnose.py
"$PY" experiments/038/verify.py
"$PY" experiments/038/report.py
python3 build_index.py
```

The environment and final two commands suffice to rebuild the offline pages from the archived results. Open index.html directly. The simulator uses pm8/choice.py and the Teach path in pm8/partial.py. The other 037 temporal comparisons are isolated from Teach. The verifier checks the separate exploratory return queries, so run diagnose.py before verify.py.

From experiments/038 use run.load(seed,case) for 83800–83819 and Intact or Fault. Pred[t,p] is the selected forecast of the active group in run.METHODS policy order. End[t] gives the zero-based later observed sensor. Compare with y[t,0:4] for end below 4 and y[t,8:12] otherwise, excluding the end index for the unrevealed score. Pick and fault index B from zero to three. Ref is an absolute index into y, from 4 to 7. Bids are pre-measurement. Credit stores squared surprise then measured downstream benefit, including for passive paths where these diagnostics do not affect learning. Reserve flags are independent of outcomes. All paths share the underlying x, y and training direction schedule.

States[t,p] contains chosen, common and blind two-coordinate estimates. Local holds A and C private forecasts. Writes contains the updated endpoint sensitivity matrix on B-to-endpoint ticks and zeros otherwise. run.readouts(a)[t,p,v,g] uses pre-update maps from these records. Views v are chosen, common, blind and old with common evidence, g indexes A and C. Before 4096 the old view follows common. Checkpoints at multiples of 1024 in state contain 24 private, 48 sensitivity and 256 temporal weights, 32 history values, 128 calibration statistics and 12 policy coefficients. Snapshot 4 supplies the original readers. Snapshot 8 supplies the four post hoc first-return alternatives. See PROTOCOL.md for thresholds and sample definitions.

## Experiment 039

Run from the project root with Python 3.13.12 and NumPy 2.5.5 for exact replay. Use a fresh copy to preserve archived runs. The setup and last two commands alone rebuild the report and index from saved results.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p experiments/039/runs
"$PY" experiments/039/run.py
"$PY" experiments/039/score.py
"$PY" experiments/039/diagnose.py
"$PY" experiments/039/verify.py
"$PY" experiments/039/report.py
python3 build_index.py
```

In experiments/039 load a record with a = run.load(seed, case), seeds 83900–83919 and cases Springs or Traffic. Set y = run.input_rows([a])[k] for k = 0 ordered or 1 shuffled. Each row is in sensor order given by perm. For Shuffle, order selects source rows within each quarter. The raw source uses physical order. np.unpackbits(a['cells'], axis=1) restores the traffic occupancy and site identifies the original bottleneck. Sensor indices in ref and end address y, with B in 4–7 and the active endpoint in 0–3 or 8–11. The schedule indexes AB, BA, BC and CB. Exclude end[t] for the primary three targets.

pred[k,t,g,m] gives the four forecasts for A or C (g = 0 or 1) in run.METHODS order. code[k,t] stores the two-coordinate Prior, Current and Revised estimates. state[k,s] stores a checkpoint every 1024 ticks, starting before learning. Snapshot 4 provides original readers. Fields in run.process.save are the 24 private and 48 sensitivity weights, 256 Teach coefficients, history (32), calibration (128), previous packet (8), last values, sums and counts (12 each), sparse and complete reference histories (64 each), then Direct, Long and Wide coefficients (256, 512, 512). See PROTOCOL.md for the registered decisions and separate exploratory decomposition. Open index.html directly for the offline report.

## Experiment 040

For the exact replay use Python 3.13.12 with NumPy 2.5.5 from the project root. Start with a fresh copy for new runs. The last two commands with the same environment suffice to rebuild the pages from saved measurements. No downloads are needed.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p experiments/040/runs
"$PY" experiments/040/run.py
"$PY" experiments/040/score.py
"$PY" experiments/040/diagnose.py
"$PY" experiments/040/verify.py
"$PY" experiments/040/report.py
python3 build_index.py
```

Open index.html directly. The simulator imports physical() from experiments/039/run.py and the learners use pm8/contact.py. In experiments/040 use run.load(seed, case) with seeds 84000–84019 and cases Springs or Traffic. Each archive contains raw physical observations, positions or packed traffic cells, order for Shuffle, perm for addresses, priority for ties and all forecast records. Use run.mapping(a,t) to recover each address’s physical position in block t. The two current physical neighbors are supplied only to Geometry.

Given record a, run.inputs(a)[k,t] returns 128 rows in receiver address order, with k = 0 for ordered or 1 for shuffled. At receiver i, a['pred'][k,i,t,m,q] uses rows q through q+3 and predicts row q+7 at i. Indices start at zero. There are 121 queries per block. Methods in run.METHODS order are Learn, Fixed, Geometry, Lock, Old, Dense, Local and Copy. a['links'][k,i,t] contains the first four contact triples. Old uses Lock’s addresses. a['score'][k,i,t] gives the twelve Learn scores before the block, including one unused self slot. a['coeff'][k,i,t] gives five private coefficients and three nine-coefficient corrections for Learn. The target is excluded from the four-value histories. Use diagnose.terms(a) for the reconstructed individual corrections. See PROTOCOL.md for the registered tests and the separately declared exploratory removal of one correction.

## Experiment 041

Run in a fresh copy from the root. The reference environment used Python 3.13.12 and NumPy 2.5.5. The same environment plus just the last two commands rebuilds the pages from the archived results. Open index.html directly.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p experiments/041/runs
"$PY" experiments/041/run.py
"$PY" experiments/041/score.py
"$PY" experiments/041/verify.py
"$PY" experiments/041/report.py
python3 build_index.py
```

run.py imports the physical simulator and mapping from 039 and 040. It uses pm8/contact.py unchanged and repeats local ridge fitting in pm8/evidence.py. From experiments/041 load a = run.load(seed,case) and b = run.load(seed,other_case), seeds 84100–84119 and cases Springs or Traffic. Each paired record stores raw readings and physical state, address permutation, shuffle order, priorities, all contact identities and every pre-update coefficient. k = 0 selects ordered, 1 shuffled.

run.components(a,k) returns target, Local, three corrections and Direct. Use run.forecasts(run.components(a,k),a['weights'][k],b['weights'][k],probe) to recover the twelve methods in run.METHODS order. Indices are receiver, block, window and method. A window q consumes local and peer rows q through q+3 in the block and predicts row q+7. Probe 0 is real. Evaluate probes 1 and 2 only on novel ordered sets marked by run.masks(a,0)[0]. Old and Across predictions are valid only from block 32 onward. Weights are the six Overlap and three Rank coefficients. Coeff and links use the Learn convention from 040. Direct stores its five private coefficients followed by four weights per address. No predictions on counterfactual inputs are used to fit the readers.

summary.json stores per-seed and pooled savings, paired contrasts, criteria and block trajectories. The descriptive vectors list mean, paired bootstrap lower and upper bounds, 25th percentile, median, 75th percentile and positive-seed count. Fractions are stored before multiplication by 100. A null denotes an ineligible or undefined score. The separate statistical interpretation supplements the registered adoption tests.

## Experiment 042

From the project root in a fresh copy, use Python 3.13.12 with NumPy 2.5.5 for the reference replay. The exports and last two commands alone rebuild the pages from saved summaries and examples. Open index.html offline.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p experiments/042/runs
"$PY" experiments/042/run.py
"$PY" experiments/042/score.py
"$PY" experiments/042/diagnose.py
"$PY" experiments/042/verify.py
"$PY" experiments/042/examples.py
"$PY" experiments/042/report.py
python3 build_index.py
```

In experiments/042, use a = run.load(seed,case) for 84200–84219 and Springs or Traffic. raw, extra = run.generate([seed],case) regenerates the full float32 readings including changed addresses, with shapes (1,448,128,12,12) and (1,448,128,11,12) for rings and extra views respectively. Check run.digest(raw[0]) and run.digest(extra[0]) against rawHash and extraHash. The saved raw array contains the focal ring. pm8/contact.py now accepts a variable slot count with the original default of twelve.

Keys start with f'{age}_{kind}_' for 32 or 384 blocks of practice and index 0–5 in run.KINDS. Leading indices are receiver u and block b. Absolute time is 384−age+b. Evaluation starts at b=age. Window q uses q to q+3 and predicts q+7. focal[u] gives the receiver’s address. A links value c selects sites[u,c%11] on ring c//11, or extra view c//11−1 for Views when c≥11. The first five lower coefficients use a constant and four private readings. The next three groups of nine apply to those same inputs plus four peer readings each. upper weights those three corrections. Old uses upper at b=age throughout evaluation. Its practice entries are Rank placeholders. loss sums 121 squared errors in run.METHODS order. See examples.extract for reconstruction.

visits counts prior blocks per selected address. coverage counts distinct immediate neighbors heard as a fraction of two. focalShare counts the fraction of contacts on the focal ring including copies. summary.json contains paired seed results and trajectories. Descriptive vectors give mean, lower and upper bootstrap limits, positive count, median, minimum and seed at the minimum. Values are fractions. diagnostic.json is the separate exploratory analysis.

## Experiment 043

Use Python 3.13.12 and NumPy 2.5.5 for the reference replay. Run from the root of a fresh copy. With archived data, use just the exports and last two commands to rebuild the offline pages.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p experiments/043/runs
"$PY" experiments/043/run.py
"$PY" experiments/043/score.py
"$PY" experiments/043/verify.py
"$PY" experiments/043/examples.py
"$PY" experiments/043/report.py
python3 build_index.py
```

run.py calls 042's physical generator before its regime changes. In experiments/043, run.load(seed,case) takes seed 84300–84319 and case Springs or Traffic. Keys begin with '12_' or '72_'. The first two axes are block (0–159) and receiving address. mapping gives physical site 12 × ring + position. raw stores 128 ticks in address order. private is the sum of 121 private squared errors and local is the private forecast for window 57. Other keys concatenate the prefix, a name in run.METHODS and one of links (three active addresses), accept (used a suggestion on this block), gain (three individual improvements in MSE), loss (sum of squared errors), sample (forecast for window 57). The target for inputs q through q+3 is q+7. run.settings regenerates matched draws, shuffles, membership and priority. The simulator precomputes random variates for reproducibility. pm8/referral.py uses only the current draw and at most two proposed addresses.

verify.py reconstructs routing with lists and independently refits forecasts from streams and links. examples.py stores nine matched cases per size, seed and domain, with extremes selected only within window 57. summary.json stores fractions. Vectors give mean, paired lower and upper percentile bounds, positive count, median, worst and corresponding seed. See score.PAIRS for contrast order and score.PHASES for half-open block ranges. The interaction uses the larger population minus the smaller on each paired contrast. The report embeds rounded copies for interactive display.

## Experiment 044

Run from the project root in a fresh copy. Python 3.13.12 and NumPy 2.5.5 were used for the reference run. The exports and final two commands rebuild the offline pages from saved measurements.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p experiments/044/runs
"$PY" experiments/044/run.py
"$PY" experiments/044/score.py
"$PY" experiments/044/verify.py
"$PY" experiments/044/diagnose.py
"$PY" experiments/044/examples.py
"$PY" experiments/044/report.py
python3 build_index.py
```

From experiments/044 call run.load(seed,case) with seeds 84400–84419 and cases Springs or Traffic. raw has axes block, address and tick. mapping gives the underlying physical site (ring times 12 plus position). run.setup regenerates starting peers, mappings and rank draws, and pm8.preview.sample converts the ranks into offers excluding the receiver and its retained pair. pm8.preview.describe uses the 32 readings before the trial. The full simulator comes from 042 and the lower fits and trial rule from pm8/contact.py, pm8/evidence.py and pm8/referral.py.

Keys have prefixes practice_ for blocks 0–95, or old_ and new_ for 96–159 with a method name and underscore appended for method-specific arrays. private and local are shared within a cohort. Per-block arrays include squared-error sums for 121 queries (private, loss), predictions at input window 57 for target tick 64 (local, sample), and individual mean reductions in squared error (gain). Trial arrays are links, choice (index among eight offers) and, for updating learners, weights before selection. Each covers two blocks per row. transfer and across hold frozen donor weights with a singleton first axis. Reconstruct any forecast from raw and links with the moment replay in verify.py.

score.PHASES and score.PAIRS give block ranges and contrast order for summary.json. Values are fractions except raw gains. Descriptive vectors hold mean, lower and upper limits, positive count, median, minimum and corresponding seed. diagnostic.json is exploratory. examples.json preserves all illustrated choices and predictions before rounding for offline display.

## Experiment 045

Reference environment Python 3.13.12 and NumPy 2.5.5. Run from the project root in a fresh copy. The exports and final two commands rebuild the offline notebook from saved measurements.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p experiments/045/runs
"$PY" experiments/045/run.py
"$PY" experiments/045/score.py
"$PY" experiments/045/verify.py
"$PY" experiments/045/check_scores.py
"$PY" experiments/045/diagnose.py
"$PY" experiments/045/examples.py
"$PY" experiments/045/report.py
python3 build_index.py
```

From experiments/045 use run.load(seed,case), seeds 84500–84519, cases Springs and Traffic. Both run.py and verify.py can take one case as an optional argument. setup(seed) regenerates the hidden layout, initial pair, random rank draws and shuffled message donors. raw is the unchanged simulation in address order, indexed by block, site and tick. world contains its dynamic alternative from block 96 onward. For Sensor or Both multiply the respective stream by truth[...,None]. In all other conditions the correct multiplier is one.

The shared warm-up keys begin with pre_ (blocks 0–79). Subsequent keys use method_ (80–95), then condition_method_ (96–127). See run.CONDITIONS and run.METHODS. links gives three peer addresses. sign is the multiplier after each decision. Prior sign comes from the previous block except Informed, which knows the current sign at the start. personal and incoming store pairs of squared-error sums for the first 25 outcomes under the current and candidate interpretations. Shuffle takes incoming from the address selected by donor. loss stores error sums for q=0–28, 29–120, and the full private prediction. sample stores forecasts for q=17 and 57 followed by the corresponding private predictions. Four readings starting at q predict q+7. pm8/convention.py contains the decision rule. verify.py refits and checks the predictions and the global ambiguity example independently.

summary.json groups results by case, condition (including Stable), address subset and period. See score.PHASES. Vectors list seed mean, paired confidence limits, positive count, median, minimum and its seed. Values are fractions. differences subtract each method’s saving from Shared’s, using Direct as the common denominator. The listener and sign diagnosis in diagnostic.json is exploratory. examples.json holds all illustrated forecasts before display rounding.

## Experiment 046

The reference run used Python 3.13.12 and NumPy 2.5.5. From the project root in a fresh copy, run the following. To use the archived runs, skip run.py. For a quick rebuild from the saved summary and examples use the exports and final two commands.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p experiments/046/runs
"$PY" experiments/046/run.py
"$PY" experiments/046/score.py
"$PY" experiments/046/verify.py
"$PY" experiments/046/check_scores.py
"$PY" experiments/046/examples.py
"$PY" experiments/046/report.py
python3 build_index.py
```

From experiments/046, run.load(seed,case) reads seeds 84600–84619 with case Springs or Traffic. Both run.py and verify.py accept a single case as an optional argument. config(seed) reconstructs site assignments, designated addresses, mixing matrices, starting peers, trial draws and shuffle permutations. raw has axes block, sensor address, channel and tick (128 × 12 × 3 × 128). world replaces the last 32 blocks for World and Both. Multiply each triple by the transpose of score.orientation to generate measurements. See pm8/calibration.py for local feedback and prediction.

Keys pre_Direct_ cover blocks 0–78, last_Direct_ covers 79, then method_ covers 80–95 and condition_method_ covers 96–127. Vector uses Direct links throughout. Locked and Repair share Direct history through 95. Per block and address, links records three peers for each of three rows. loss sums squared errors across all channels for forecasts q=0–28 and 29–120 separately. sample holds each channel at q=17 and 57 for targets q+7. For methods in score.LEARN, matrix holds the accepted map at block end and evidence holds the current and proposed costs per row. Recover the prior map from the previous block or identity at initialization.

summary.json groups by domain, change and sensor subset. See score.PHASES for periods and run.METHODS for order. Summary vectors hold mean, lower and upper paired percentile limits, positive count, median, minimum and its seed. Values are fractions of Direct error saved. diff compares Shared to each method in those units. repair uses Locked as denominator. examples.json preserves the replay selections and measurements before display rounding.

## Experiment 047

Use Python 3.13.12 with NumPy 2.5.5 to match the reference. From the project root in a fresh copy, run the following. Skip run.py to audit existing archives. diagnose.py repeats the independent replay with a callback for the exploratory decomposition. Use only the exports and the last two commands to regenerate the report and index from the saved analysis.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p experiments/047/runs
"$PY" experiments/047/run.py
"$PY" experiments/047/verify.py
"$PY" experiments/047/score.py
"$PY" experiments/047/diagnose.py
"$PY" experiments/047/check_scores.py
"$PY" experiments/047/examples.py
"$PY" experiments/047/report.py
python3 build_index.py
```

From experiments/047 call run.load(seed,case), seeds 84700–84719 and cases Springs and Traffic. run.py, verify.py and diagnose.py each accept one case as an optional argument. run.config(seed) regenerates address layout, trial draws, the hidden matching, rotation partners and coefficients, and the two schedules (keys "12" and "36", indexed by block minus 80, address and slot). raw has axes block, address and tick. To reconstruct measurements in blocks 96–111, use pm8.pairing.interpret on each block as float64 with the tuple of partner, c and s. The other blocks use raw unchanged.

Pre_ covers shared blocks 0–79. Live_method_ covers 80–127 and Frozen_method_ covers 96–127, with names in run.METHODS. links gives the three forecasting contacts for each block and address. loss stores squared error sums for q=0–28 and 29–120, sample gives measured forecasts at q=17 and 57 predicting q+7. Except for Direct, pair and cs give end-of-block partner (self if unmatched) and rotation weights. gain gives fractional projected savings per candidate in float32 including vetoes, with previous partner last except for Known. Decisions use full precision. Frozen starts from identity. Reconstruct any earlier map from the preceding block, using identity at initialization.

summary.json groups by domain and reader type. See score.PHASES, SPLITS and PAIRS. Summary and contrast vectors give mean, paired percentile limits, positive count, median, worst and seed, expressed as fractions of matched Direct error. gapChange is late minus early for Shared12 minus Shared36. offers, true and false exclude Direct and follow method order. Springs.json and Traffic.json separate the change in squared mean error and the change in squared deviations around that mean by seed, reader type and method. examples.json contains the replay frames before offline rounding.

## Experiment 048

Use Python 3.13.12 and NumPy 2.5.5 as in the reference run. From the project root in a fresh copy, run the following. Skip run.py to audit the archived simulations. The exports and last two commands rebuild the notebook from saved analyses.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p experiments/048/runs
"$PY" experiments/048/run.py
"$PY" experiments/048/verify.py
"$PY" experiments/048/score.py
"$PY" experiments/048/check_scores.py
"$PY" experiments/048/diagnose.py
"$PY" experiments/048/examples.py
"$PY" experiments/048/report.py
python3 build_index.py
```

From experiments/048 call run.load(seed) for 84800–84819. run.py and verify.py optionally take one batch start index among 0, 4, 8, 12 and 16. Each archive holds the scored system A and independent control system B. raw has axes block, system, domain (Springs then Traffic), sensor address and tick. driver has one value per block and system. layout maps addresses to physical sites. run.config gives the peer initialization and trial draws. pm8/modulation.py implements the slow fit and routing.

The 48-channel records flatten system, domain and sensor in that order. links holds three contacts in local address order. fast gives the fast forecasts at q=4 and 32. effect and rawfit store four local slopes after each block and intercept is mean signed residual. For A alone the 24-channel arrays follow domain then address. examples and sums use run.METHODS order. examples gives q=4 and 32, sums gives signed and squared error sums for q=0–7 then q=8–56. Signed error is observed minus predicted. beta holds the four predicted slopes for methods starting with Mean. offset gives the current common bias and the frozen bias. Fast uses zero bias. Ignore Old before block 128, including its placeholder curve. To reconstruct any query, verify.replay accepts a callback receiving the block, all issued predictions, input contexts including constants and previous input means.

summary.json contains per-domain, period and metric results. See score.PHASES and PAIRS. The vectors are mean, paired limits, positive count, median, minimum and its seed. Savings are fractions of corresponding Fast error. The offset component uses total Fast error as denominator. change is the late minus developing advantage of Across over One. diagnostic.json is exploratory. It separates the contribution to total savings of bias, alignment and squared shift in that order. examples.json is reconstructed from raw data, with full sample and error checks before display rounding.

## Experiment 049

Reference environment Python 3.13.12 and NumPy 2.5.5. From the project root in a fresh copy run these commands. Skip run.py to audit archived data. examples.py repeats the explicit regression audit to reconstruct illustrated frames. For just the HTML and notebook use the exports and final two commands.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p experiments/049/runs
"$PY" experiments/049/run.py
"$PY" experiments/049/verify.py
"$PY" experiments/049/score.py
"$PY" experiments/049/check_scores.py
"$PY" experiments/049/examples.py
"$PY" experiments/049/report.py
python3 build_index.py
```

From experiments/049 call run.load(seed) for 84900–84919. run.py and verify.py accept one batch start index among 0, 4, 8, 12 and 16. The simulator and initial configuration are imported from 048. raw has axes block, system (scored A and independent B), domain (Springs and Traffic), address and tick. driver and layout give forcing and site assignment. links, fast, effect and rawfit flatten system, domain and sensor into 48 channels. The contacts are local to each ring. Fast samples use windows q=4 and 32. effect and rawfit describe the completed block. At the end of blocks 159–254 the remote signal uses B. See pm8/outcome.py.

For system A only, examples, offset, beta, sums and trust have 24 channels. examples and sums follow run.METHODS. The two example forecasts use q=4 and 32 for q+7. sums stores signed error and squared error totals in q=0–7 and q=8–56 in that order. beta gives the four applied slopes for all methods except Fast, offset gives the shared bias and frozen bias and trust gives Scalar's multiplier. Old is undefined before block 160. verify.replay accepts a callback with block, all issued forecasts, slow input vectors and past input means.

summary.json uses score.PHASES and PAIRS. Each estimate gives mean, paired limits, positive count, median, minimum and its seed. Values are fractions of Fast error in that metric except offset, which is the contribution from squared block means divided by total Fast error. The two curves group sixteen consecutive blocks per estimate. Ignore Old placeholders before block 160. examples.json contains the replay data before rounding.

## Experiment 050

Tested with Python 3.13.12 and NumPy 2.5.5. Run from the root. For archived data skip run.py. examples.py also calls the independent verifier. The last two commands rebuild the report and notebook from exports.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p experiments/050/runs
"$PY" experiments/050/run.py
"$PY" experiments/050/verify.py
"$PY" experiments/050/score.py
"$PY" experiments/050/check_scores.py
"$PY" experiments/050/examples.py
"$PY" experiments/050/report.py
python3 build_index.py
```

The 20 runs use seeds 85000–85019. run.py and verify.py also accept one batch start index from 0, 4, 8, 12 and 16. run.load(seed) reads one archive. The 048 world generator is reused with the second pair of systems seeded at +10000 and the driver replaced as described in PROTOCOL.md. pm8/shared.py provides group updates and choices. pm8/outcome.py provides the 049 cost fit.

Raw arrays use block, ring A/B/C/D, domain Springs/Traffic, sensor and tick. links, fast and effect flatten the 96 sensors in that order. message holds the slow input including the constant. membership gives the Learned choices of the 24 teachers by domain. bank holds paired slopes per domain in BANK order. choice gives test choices for BANK then Told and Fixed. Index 0–11 refers to C, 12–23 to D. offset is shared by all corrections, beta uses METHODS excluding Fast. examples and sums use METHODS. Samples are forecasts at windows 4 and 32. The four totals are signed and squared errors on the first eight windows and then the remaining 49. All D predictions before 96 are placeholders and excluded. verify.replay reconstructs every window for the report.

summary.json gives per-seed savings as fractions of Fast error, including offset contributions relative to total error. Summary and difference vectors contain mean, paired limits, positive count, median, worst result and seed. See score.PHASES for periods and score.PAIRS for contrasts. Curve values are averages over seeds of savings per 16 blocks. Agreement is mean fraction of teacher labels matching underlying ring up to permutation within each block. examples.json includes the unrounded replay records.

## Experiment 051

Tested with Python 3.13.12 and NumPy 2.5.5. Run from the root. Skip run.py with archived records. examples.py also runs the independent verifier. Only the final two commands are needed to rebuild the report and notebook from exports.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p experiments/051/runs
"$PY" experiments/051/run.py
"$PY" experiments/051/verify.py
"$PY" experiments/051/score.py
"$PY" experiments/051/check_scores.py
"$PY" experiments/051/examples.py
"$PY" experiments/051/report.py
python3 build_index.py
```

run.load(seed) reads the 20 paired runs from 85100 to 85119. Both run.py and verify.py accept a batch start index of 0, 4, 8, 12 or 16. The 048 simulation and fast fits run with identical noise on both paths. See pm8/shared.py for moment updates. Raw axes are block, path (Return, Delay), ring (A, B), domain (Springs, Traffic), address and tick. The 48 sensors are flattened in that order after path for links, fast and effect.

Slow records use block, path and domain. message contains a constant and two past messages. bank gives two sets of four slopes per method in BANK order. Within each domain sensor indices 0–11 are A and 12–23 are B. choice follows Random, Live, Support, Frozen, ProbeLive, ProbeSupport and ProbeFrozen. beta includes METHODS except Fast. offset applies to all active corrections. examples uses windows 4 and 32 for every method. sums holds signed then squared error totals for the first eight windows followed by those for the remaining 49. The last three methods are diagnostics only from block 256. Predictions before then are placeholders excluded from analysis.

summary.json indexes PATHS then CASES. See score.PHASES and score.PAIRS. Savings are fractions of baseline squared error. Vectors are mean, paired interval limits, positive count, median, minimum and seed. The curve contains mean savings per sixteen blocks. use and B show blockwise use of the earlier B majority map in the whole population and in B only, averaged over seeds for Live, Support and Frozen. examples.json is unrounded and derived from verify.replay.

## Experiment 052

Tested with Python 3.13.12 and NumPy 2.5.5. From the project root run these commands. To audit the archived runs omit run.py. To rebuild the offline report and notebook from the exports use the last two commands.

```sh
export PY=python3 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p experiments/052/runs experiments/052/examples
"$PY" experiments/052/run.py
"$PY" experiments/052/verify.py
"$PY" experiments/052/score.py
"$PY" experiments/052/check_scores.py
"$PY" experiments/052/report.py
python3 build_index.py
```

From experiments/052, run.load(seed,world,n) reads a record. Use 85200–85219, Motion or Bursts, and n = 12 or 36. Generation uses adjacent seed pairs. verify.py accepts a single seed as an optional argument. pm8/multirate.py runs pm8.referral.Trials and pm8.evidence.Ridge at either scale. Rectangular arrays pad ragged local histories after the last issue. Use the final events count per sensor as its valid length. Padded values and partial updates never feed a scored prediction. Use the original batch pairs if comparing every stored array including padding.

raw and signal use address and tick. order gives unshuffled identity (divide by four for the diagnostic group). fastlinks, upper, fixed and regular list three contact addresses per local batch of 32 origins. events gives cumulative packet count at each fast origin. means, unit and fixedpred are the completed packet means and issued upper forecasts. regpred gives the regular forecasts through the last origin. obs and clean store sums of squared errors by address, batch and method in run.METHODS order. sample contains the first prediction per batch and address, first the complete trajectories at address zero. Independent replay rebuilds the matched interactive examples from the saved inputs and checks their full batch losses. examples/*.json contains each seed's seven illustrated batches per condition.

summary.json uses world and size keys. See score.PHASES and PAIRS. Results give fractional savings relative to Fast (signal uses the noiseless outcome for all methods). Summary vectors give mean, paired limits, count positive, median, minimum and seed. Contacts use local arrival counts as weights after 64 origins, in Fast, Repeat, Regular, Fixed order. Counts are per-seed mean, minimum and maximum packet counts. Curves summarize 256 consecutive origins at a time.

## Experiment 053

Run from the project root with Python 3.13.12 and NumPy 2.5.5 for the recorded environment. The run imports the generators from experiments/052/run.py. The full commands regenerate the saved records in place. Start with score.py to rebuild from existing runs without simulating or replacing examples.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/053/runs experiments/053/examples
"$PY" experiments/053/run.py
"$PY" experiments/053/verify.py
"$PY" experiments/053/score.py
"$PY" experiments/053/check_scores.py
"$PY" experiments/053/report.py
python3 build_index.py
```

From experiments/053 use run.load(seed,world) for 85300–85319 and Store or Queue. Regenerate with all 20 seeds together. verify.py can take one seed to audit both worlds and produce its replay examples. pm8/intervention.py queries the 052 contact learner with a candidate motor value. Only the executed input and outcome enter learning.

The first two dimensions of trace, choice, pred and outcomes are decision and policy in run.METHODS order. trace ends in eight ticks. choice indexes run.A (idle, four positive, four negative). pred and outcomes end in nine alternatives. Random and Idle have unused zero predictions. Immediate predicts one tick, all other predictors forecast the next mean. outcomes always gives the simulated eight-tick mean at the same starting state and noise. line is zero-based. polarity, goal, reserve, order, noise and external preserve the environment and shared draws. fastlinks and slowlinks give three peer addresses at each decision origin per policy.

On the Slow path fast and upper contain the whole population's links by address and local batch. feedback contains eight sensory forecasts per decision. cost sums squared losses across eight ticks by sensor, decision and method (Alone, Fast, Corrected). sample gives the first forecast of each interval. examples/*.json contains the reconstructed decisions, matched alternative paths, forecasts and tie audit. summary.json uses score.PHASES, fractional savings against Random for skill, paired Slow minus other savings for diff, and fractional savings against Fast for internal and external. Summary vectors contain mean, lower and upper paired limits, number positive, median, minimum and seed at minimum. Curves show savings in 64-decision blocks.

## Experiment 054

Run in the project root. Recorded with Python 3.13.12 and NumPy 2.5.5. The four jobs are Store 4, Store 16, Queue 4 and Queue 16 in that order. The first loop replaces the raw records. The second reconstructs the physical paths and controls and produces the fast feedback measurements. Begin with score.py when using the saved records.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/054/runs
for i in 0 1 2 3; do "$PY" experiments/054/run.py "$i" || exit 1; done
for i in 0 1 2 3; do "$PY" experiments/054/verify.py "$i" || exit 1; done
"$PY" experiments/054/score.py
"$PY" experiments/054/check_scores.py
"$PY" experiments/054/report.py
python3 build_index.py
```

pm8/requests.py adds one reverse pass over the current slopes of pm8.referral.Trials. From experiments/054 use run.load(seed,world,n) with seeds 85400–85419, world Store or Queue and n = 4 or 16. W maps motor columns to sensory rows. goal contains signs before multiplication by 0.7 and mask selects the requested levels. explore and random preserve the exploration choices. run.noise and run.draw reconstruct disturbances and contact proposals exactly from independent generator streams. verify.actual rebuilds the entire factual tick series from W, noise and act[:, -1].

Arrays act, pred and mean have decision, method and address axes. See run.METHODS for the order. Alternatives are interventions on a single path, with the actual outcome last. Use prefixes joint_, before_ or after_ for matched probes instead of decisions. probes stores the first joint sign vectors in row order. Solo probe order is all positive addresses then all negative. The raw branch predictions and means are float32 for storage, with float64 learning and internal dynamics. link and slope give three slots per level per 32-decision block, sensory addresses first then motors offset by n. direct stores all coefficients of the dense comparison in each block.

score.feedback reads the companion file. loss contains per-decision next-tick error sums for Fast and Corrected. sample, first and states contain the first forecasts, first ticks and preceding levels at decisions 3071, 3072, 3583 and 3584. summary.json has a key per world and size. Each period records per-seed costs, summaries for cost, advantage (comparison cost minus Combine) and number of active motors. Summary vectors give mean, paired 95% limits, positive count, median, minimum and seed at minimum. Feedback savings are fractions and curves use non-overlapping 128-decision blocks.

## Experiment 055

Run from the project root with Python 3.13.12 and NumPy 2.5.5 to match the recorded environment. The four jobs are Store Stable, Store Changed, Queue Stable and Queue Changed. The first loop replaces the run records. The second verifies the causal replay and writes the companion fast forecast measurements. The isolation check perturbs withheld outcomes in memory only. Start at score.py to rebuild from the saved runs.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/055/runs
for i in 0 1 2 3; do "$PY" experiments/055/run.py "$i" || exit 1; done
for i in 0 1 2 3; do "$PY" experiments/055/verify.py "$i" || exit 1; done
for i in 0 1; do "$PY" experiments/055/isolation.py "$i" || exit 1; done
"$PY" experiments/055/score.py
"$PY" experiments/055/check_scores.py
"$PY" experiments/055/report.py
python3 build_index.py
```

pm8/route.py passes local requests through two instances of the predictive contact rule. From experiments/055 use run.load(seed,world,regime) with 85500–85519, Store or Queue and Stable or Changed. W and V are the motor maps before and after decision 2048. H maps level means to outcomes. goal stores target signs, random the exploration commands, explore the override flags. run.noise, run.upper_noise and run.draw regenerate the independent draws. Physical truth is retained for the evaluator even during the panel outage.

act, pred and out use decision, method and address axes, with methods in run.METHODS order. factual gives each of the first six models' predictions for the executed command. local, levelPred and level use run.LOCAL order for the original tasks. chosen is the executed lower prediction in float64. Costs use float32 stored outcomes and all online computations use float64. jointAct and jointOut store the first 256 outcome branches with a singleton boundary axis. soloAct and soloOut contain 256 level branches at 4096 and 4864. run.SIGNS orders branch goals. lower, open and relay record contacts per block of 32 decisions, with corresponding J suffix for the learned current slopes. Addresses 0–7 are peers at the same stage. The next eight are inputs from the previous stage, with Open also accessing motors at 16–23. dense, factor and direct store regression weights by block.

score.feedback reads the fast companion record. loss gives per-decision sums for Fast and Corrected. sample, first, mean and the main run's states use run.TIMES for selected moments. summary.json contains costRaw and localRaw by seed within each period. Differences subtract the second named model from the first. The Interaction records subtract the stable Direct minus Open contrast from the changed contrast. Summary vectors contain mean, lower and upper paired limits, count positive, median, minimum and seed at minimum. Curves average 128 decisions. Feedback savings are fractions.

## Experiment 056

Use the project root with Python 3.13.12 and NumPy 2.5.5 to match the recorded environment. The four jobs are Store Same, Store Cross, Queue Same and Queue Cross. The first loop replaces the simulation records. The second verifies those files and creates the companion audits, including the fast forecast replay. The isolation test perturbs hidden outcomes in memory. To regenerate reports from the archive without rerunning the models, start at score.py.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/056/runs
for i in 0 1 2 3; do "$PY" experiments/056/run.py "$i" || exit 1; done
for i in 0 1 2 3; do "$PY" experiments/056/verify.py "$i" || exit 1; done
for i in 0 1 2 3; do "$PY" experiments/056/isolation.py "$i" || exit 1; done
"$PY" experiments/056/score.py
"$PY" experiments/056/check_scores.py
"$PY" experiments/056/report.py
python3 build_index.py
```

pm8/succession.py prepares the overlapping banks using pm8.message.Projection. From experiments/056 call run.load(seed,world,regime) with 85600–85619, Store or Queue, and Same or Cross. W and V map motor commands to level inputs before and after 1536. H is the persistent panel map. views and basis store all six banks' observation matrices and starting projections. noise and sensor_noise reconstruct all draws. verify.physical rebuilds the true means, panel readings and complete sensor stream from a record and its executed commands.

Arrays act, pred and out are indexed by decision, method in run.METHODS order and address. goal holds target signs. random and explore preserve the alternative commands and override flags. states contains starting hidden levels at run.TIMES only. maps is indexed by 256-decision block, Bridge / Copy / RandomCode, older / incoming bank, input and output. Last row is the intercept. code contains the three emitted messages and chosen the Bridge forecast for the executed motor vector. probeAct and probeOut store a singleton boundary dimension, then 64 targets in run.SIGNS order, method and address. The final probe column always repeats Bridge. An exploratory factual choice can differ. Learning uses float64, the stored per-method predictions, emissions and outcomes use float32. Audit reconstruction of forecasts on the actual command uses float64.

score.audit reads the companion record. mse gives factual panel error by decision and fit. loss gives Fast and Corrected mean squared errors per decision. sample, observed, last and level give first-tick predictions, first-tick readings, previous sender means and true level means at run.TIMES. summary.json uses score.PHASES and 128-decision curves. raw gives costs per seed in method order. A difference subtracts the second named cost from the first. Interaction measures Cross minus Same for Idle minus Bridge. Feedback savings are fractions. Summary vectors give mean, lower and upper paired limits, positive count, median, minimum and seed at minimum.

## Experiment 057

Run from the project root using Python with NumPy (recorded with Python 3.13.12 and NumPy 2.5.5). Each integer selects Store 4, Store 16, Queue 4 or Queue 16, including both Stable and Swap. No input files from other experiments are required for the numerical work.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/057/runs
for i in 0 1 2 3; do "$PY" experiments/057/run.py "$i" || exit 1; done
for i in 0 1 2 3; do "$PY" experiments/057/verify.py "$i" || exit 1; done
"$PY" experiments/057/score.py
"$PY" experiments/057/check_scores.py
"$PY" experiments/057/report.py
python3 build_index.py
```

The shared local fit lives in pm8/motor.py. From experiments/057 call run.load(seed,process,n,condition) with seeds 85700–85719. W and H are the motor and panel maps. banks has two 4n by 6n matrices with the first n rows for levels. cmd is factual, goal stores signs before multiplying by .7, panel contains the factual outcomes, act has proposed actions for all decisions in run.NAMES order. forecast and cost are per-decision, per-method losses averaged across addresses. twinForecast and twinCost apply to Swap from decision 2048, excluding the privileged Clean path. They represent opposite outcomes on the original branches. The verifier physically replays reflected states and checks observable equality.

At run.TIMES, previous holds the prior bank readings, history has four motor vectors newest first, prevLevel is the prior true mean for Clean, messages holds Echo, Wrong, Fixed and Passive. pred is the factual prediction, alt is the forecast on the proposed command and out is that branch's observed panel. Use run.inputs and exposure to reconstruct every disturbance and factual state. Re-running run.run returns all saved arrays. verify.py checks the maps, actions, dynamics and teaching isolation, check_scores.py repeats the paired calculations with direct seed indexing. In summary.json each raw row is a seed in order, columns follow the corresponding mean keys. The diff vectors give mean, 95% limits, count positive, median, minimum and seed at minimum. Positive favors Echo except in penalty which is Swap minus Stable. Open index.html directly to browse offline.

## Experiment 058

Run from the root with Python and NumPy (recorded with Python 3.13.12 and NumPy 2.5.5). Indices 0–3 select four motors Related, four Independent, sixteen Related, sixteen Independent. Every file contains both directions. No other experiment's data is needed.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/058/runs
for i in 0 1 2 3; do "$PY" experiments/058/run.py "$i" || exit 1; done
for i in 0 1 2 3; do "$PY" experiments/058/verify.py "$i" || exit 1; done
"$PY" experiments/058/score.py
"$PY" experiments/058/check_scores.py
"$PY" experiments/058/report.py
python3 build_index.py
```

pm8/effects.py applies the 057 BlockFit to baselines, signed residuals and peer messages. From experiments/058 use run.load(seed,n,regime) with 85800–85819, n 4 or 16, and Related or Independent. order gives the shuffled common 16, Store-only eight and Queue-only eight lights. vectors and axes are the simulator's unit vectors per cue and motor. The first dimension of the experience arrays is Store, Queue. cmd is the practiced motor command. goal holds signs before multiplying by .7. y contains the measured outcome and base the baseline. ids adds a second index Familiar, Unfamiliar. act, forecast and cost use those same two indices, followed by decision, method in run.NAMES order and, for act, motor. The losses are squared errors averaged over motors. slope, pred, alt and out have the same indices as act at run.TIMES. pred is the random-command forecast, alt and out are the forecast and result for each method’s proposed command. The Random column of out supplies both factual and alternative random-command targets. previous and state give the prior measured level and physical starting point at those times.

run.inputs regenerates every disturbance and practice schedule. verify.py reconstructs both physical processes, fits and decisions and runs the shifted-query control. score.py computes paired whole-seed statistics and 128-decision curves. Keys in summary.json group by width then receiver, cue set and metric. Each raw matrix is in ascending seed order with methods in mean key order. Difference keys give subtraction order. The seven entries are mean, two percentile limits, number positive, median, minimum and seed at minimum. Interactions are savings over Local in Related minus savings in Independent. check_scores.py verifies every summary independently by seed indexing. report.py recreates the peer messages as they were available before each example. Open index.html directly to use all controls offline.

## Experiment 059

Run from the project root with Python and NumPy (recorded with Python 3.13.12 and NumPy 2.5.5). The four jobs select six motors with Store sending, six with Queue sending, eighteen with Store sending and eighteen with Queue sending. Each job runs both temporal laws for 20 matched seeds. No earlier data are required.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/059/runs
for i in 0 1 2 3; do "$PY" experiments/059/run.py "$i" || exit 1; done
for i in 0 1 2 3; do "$PY" experiments/059/verify.py "$i" || exit 1; done
"$PY" experiments/059/score.py
"$PY" experiments/059/check_scores.py
"$PY" experiments/059/report.py
python3 build_index.py
```

From experiments/059 use run.load(seed,d,c,r) with seed 85900–85919, d 3 or 9, c Store or Queue (the sender) and r Same or Change. run.inputs regenerates the paired noise, random commands and requests. axes lists the motor maps in physical order Store, Queue. event and mix are the simulated causes and sender sensor map. mask marks readings available before choosing. x, expected and z are the actual readings, predicted readings and complete motor message at run.TIMES. pm8/expectations.py implements the sensory correction using pm8/motor.py.

The first index of cmd, goal, y, act, forecast, cost, base, previous, slope, pred, alt and out is Sender then Receiver. cmd is the factual command and goal the sign of the requested level before scaling by .7. y records the factual measurement. act, forecast and cost add decision and method in run.NAMES order. act has a final motor index. The two losses average over motors. The remaining arrays use run.TIMES for the decision index. base and previous record the baseline and available prior observation. slope, pred, alt and out give the predicted effect, prediction for the factual command, prediction for the proposed command and actual result of that proposal by method and motor.

verify.py checks the trajectories, fits, choices and causal availability. score.py and check_scores.py compute and independently check summary.json. Select sender name plus d, then role plus metric, regime and phase. raw uses rows in ascending seed order and columns in mean key order. diff gives alternative minus Correct, summarized as mean, two 95% interval endpoints, positive count, median, minimum and seed at minimum. Phase keys directly under each role and metric give the Change minus Same contrast for the gain over Old. Curves average 128 decisions per point. Open index.html directly to inspect the offline report.

## Experiment 060

Use the project root and Python with NumPy (recorded with Python 3.13.12 and NumPy 2.5.5). The four jobs cover 6 motors with Store teaching, 6 with Queue teaching, 18 with Store teaching and 18 with Queue teaching. The world generator is imported from 059. No earlier run data are needed.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/060/runs
for i in 0 1 2 3; do "$PY" experiments/060/run.py "$i" || exit 1; done
for i in 0 1 2 3; do "$PY" experiments/060/verify.py "$i" || exit 1; done
"$PY" experiments/060/score.py
"$PY" experiments/060/check_scores.py
"$PY" experiments/060/matched.py
"$PY" experiments/060/report.py
python3 build_index.py
```

pm8/acting.py defines the linked fits. From experiments/060 call run.load(seed,d,c) with seeds 86000–86015, d 3 or 9 and teacher c Store or Queue. run.inputs regenerates paired stimuli and disturbances. The axes of act, greedy and y are role (Sender, Receiver), decision, method in run.NAMES order and motor. goal omits method. cost, forecast, both and effect average squared errors over motors for the request, factual prediction, both signed predictions and half their difference. Silent shares Signed’s teacher. Shadow reuses Probe actions and levels. Its cost belongs to Probe.

At run.TIMES the arrays start, previous, base, slope, plus and minus retain physical state, available prior observation, baseline prediction, effect estimate and the two branch outcomes. x and mask hold complete teacher readings and early addresses. expected holds sensory forecasts by fit, indexed by run.MODEL for each method. verify.py independently reconstructs the fits, dynamics, decisions and losses. score.py writes summary.json and check_scores.py checks the seed-level values and paired resampling. Keys give teacher plus d, role plus metric, then phase or curve (128 decisions per point). raw uses ascending seeds and run.NAMES columns. Differences give left minus right, summarized as mean, two 95% bounds, wins, median, minimum and seed at minimum. matched.py adds the exploratory matched.json using independent reader intercepts. Its columns are midpoint error, effect error, effect error after muting and muted minus actual effect error. Open index.html directly to use the offline notebook.

## Experiment 061

Run at the root with Python and NumPy (recorded with Python 3.13.12 and NumPy 2.5.5). The four jobs select four candidates with Store teaching, four with Queue teaching, 32 with Store teaching and 32 with Queue teaching. The code imports 059's physical update. No earlier data are needed.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/061/runs
for i in 0 1 2 3; do "$PY" experiments/061/run.py "$i" || exit 1; done
for i in 0 1 2 3; do "$PY" experiments/061/verify.py "$i" || exit 1; done
for i in 0 1 2 3; do "$PY" experiments/061/isolation.py "$i" || exit 1; done
"$PY" experiments/061/score.py
"$PY" experiments/061/check_scores.py
"$PY" experiments/061/report.py
python3 build_index.py
```

pm8/substitute.py batches private BlockFit updates and learns the address-specific translations. From experiments/061 call run.load(seed,N,c) with seeds 86100–86115, N 4 or 32 and c Store or Queue. run.inputs regenerates the stimuli and disturbances. Indices in the files are zero-based. The report numbers candidates starting at one. true, foil and draw give the matching, distraction-sharing and random addresses. contacts gives the address visited at each decision from 1024 through 3071. loss gives the scores for Find, Raw and Project by address. pick gives their selections. source gives the candidate per method or −1 without a candidate.

teachers records actual commands by actor (original teacher first, then candidates), decision and motor. From decision 3072 the original continues only for Stay. goal gives decision by motor. Reader action and y add a method axis before motor in run.NAMES order. cost, effect and both average the corresponding losses over motors. msg, base, slope, plus, minus and state use the same reader order at run.TIMES. early, previous, raw, past and mask use actor then example time, followed by motor or sensor. These are the current and previous early predictions, the current and previous full readings and the current early mask. projection is the random matrix used in Project.

verify.py independently reconstructs the learning stream, choices, dynamics and scores. isolation.py perturbs both unavailable channels. score.py writes summary.json and check_scores.py verifies paired summaries. Keys give teacher plus candidate count, metric, window or curve (64 decisions per point). raw uses ascending seed and run.NAMES order. Every difference lists mean, two percentile bounds, wins, median, minimum and seed at minimum. Find, Raw and Project keys give selection counts and the same summaries for accuracy above chance. Open index.html directly for the offline reports.

## Experiment 062

Run at the root with Python and NumPy (recorded with Python 3.13.12 and NumPy 2.5.5). Jobs 0 through 3 give three Store sources, three Queue sources, twelve Store sources and twelve Queue sources. Each reader lives in the other world. Keep the code for 059 and 061 in place. Their data are unnecessary.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/062/runs experiments/062/extra
for i in 0 1 2 3; do "$PY" experiments/062/run.py "$i" || exit 1; done
for i in 0 1 2 3; do "$PY" experiments/062/verify.py "$i" || exit 1; done
for i in 0 1 2 3; do "$PY" experiments/062/isolation.py "$i" || exit 1; done
"$PY" experiments/062/score.py
for i in 0 1 2 3; do "$PY" experiments/062/release.py "$i" || exit 1; done
"$PY" experiments/062/release.py
for i in 0 1 2 3; do "$PY" experiments/062/verify.py "$i" release || exit 1; done
"$PY" experiments/062/check_scores.py
"$PY" experiments/062/report.py
python3 build_index.py
```

pm8/convention.py learns each source's map to the others' messages. From experiments/062 call run.load(seed,N,c) with seed 86200–86215, N 3 or 12 and c Store or Queue. run.inputs regenerates stimuli and disturbances. change holds each source's switch time. axes contains the motor mixing rows by version, actor (reader last), motor and sign. teachers gives actual commands by source, decision and motor. sourceCost averages over motors. goal gives requests by decision and motor. action and y add a method axis before motor in run.NAMES order. cost, effect, both and power respectively average squared goal error, effect error, prediction error across both signed branches and complete message magnitude over motors.

At the zero-based decisions run.TIMES, msg and full give the early and complete group messages. base, slope, plus, minus and state give the baseline, predicted effect, signed alternatives and starting state. early and complete hold private estimates by source then example time and motor. coeff gives the intercept and six rows of each translation by block, first five methods and actor. Release is exploratory. extra contains only its own arrays without a method axis. It replaces Free in a separate replay, leaving the registered data in runs intact.

verify.py checks the learning stream, alignments, decisions, dynamics and scores. isolation.py changes unavailable measurements. score.py writes summary.json. release.py without arguments writes release.json. check_scores.py independently checks both. Keys give source world plus actor count, metric and window or curve (128 decisions per point). raw uses ascending seeds and registered method order, or just Release. Each difference gives mean, two percentile bounds, positive count, median, minimum and seed at minimum. Release differences subtract Align. Open index.html directly for the offline reports.

## Experiment 063

From the project root with Python 3.13.12 and NumPy 2.5.5, or a compatible installation. This experiment needs the local packages but no earlier data. Each command runs all seeds unless given a split below.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/063/runs
"$PY" experiments/063/run.py
"$PY" experiments/063/score.py
for i in 0 1; do "$PY" experiments/063/verify.py "$i" || exit 1; done
for i in 0 1; do "$PY" experiments/063/isolation.py "$i" || exit 1; done
"$PY" experiments/063/check_scores.py
"$PY" experiments/063/local.py
"$PY" experiments/063/report.py
python3 build_index.py
```

pm8/hold.py contains the recurrent unit and the separate LocalReturn implementation of the exploratory communication check. In experiments/063 use run.generate(seed,k) for Pitch (k=0) or Motion (k=1) and run.load(seed) for saved arrays. Seeds 86300–86315 are paired across conditions. A single unsigned fast address runs through the stream. The inclusive end of each slow query is end, count is the number of new readings, v is observed content, xf and xs are fast and slow cues including bias and zf and zs are true writes. y is the noisy response. age counts questions since a slow write. last records the final fast write flag of each query.

pred uses axes observed stream, own learning or copied partner weights, zero-based question, method in run.NAMES, coordinate. Ignore the padded second pitch coordinate, Repeat on copied streams and Wrong on teaching streams. gate has the same first three axes then level (fast last arrival, slow) and the first six methods. w holds the issuing teacher weights by stream, question, level, first four policies and five cue terms including bias. The opposite stream's weights apply on copy. The archived reader Old copies Carry before question 4096. Copying uses no recipient answers.

verify.py splits seeds into two groups and independently replays updates. isolation.py removes Pitch or Motion answers in turn. score.py writes summary.json, checked by check_scores.py. Top keys refer to the evaluated stream and Learn or Copy. For example PitchCopy means Motion teaches Pitch. Life covers every question. Sparse and Return cover the last 1,024 in their stretches. Shift and Back are the first 512 after changes. Long excludes questions before the first write. For each window raw gives seed scores, diff gives paired left minus right differences, saving gives fractions of Zero error removed. Summary vectors give mean, lower and upper percentile bounds, strict wins, median, minimum and seed at minimum. Window suffix last or zs denotes conditional fast or slow write fractions. Curves average each consecutive 256 questions. local.py writes equivalence.json separately. Open index.html for the full offline notebook.

## Experiment 064

Run from the project root. Recorded with Python 3.13.12 and NumPy 2.5.5. Keep single-threaded numerical libraries and the batch order for exact replay. Earlier data are unnecessary.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/064/runs experiments/064/extra
for n in 8 32; do "$PY" experiments/064/run.py "$n" || exit 1; done
"$PY" experiments/064/score.py
for n in 8 32; do "$PY" experiments/064/separate.py "$n" || exit 1; done
"$PY" experiments/064/separate.py
for n in 8 32; do "$PY" experiments/064/verify.py "$n" || exit 1; done
for n in 8 32; do "$PY" experiments/064/verify_extra.py "$n" || exit 1; done
"$PY" experiments/064/check_scores.py
"$PY" experiments/064/report.py
python3 build_index.py
```

pm8/mixed_hold.py uses the private traces from pm8/hold.py. From experiments/064 use run.load(seed,k,n) or regenerate inputs with run.world(seed,k,n). Seeds 86400–86415 share processes across widths n of 8 and 32. k=0 starts and ends with Pitch and k=1 with Motion. x starts with a bias. f and s are true first and second writes for scoring only. y is the two-coordinate response. The specialist uses content and cue, independent noisy views. Each pred has axes tick, model in run.NAMES and coordinate. Forecasts, gate fractions and example states are archived as float32 after double precision inference and parameter updates use unrounded values. g contains the first five lower gates followed by six upper gates. memory is the first Stack state. lo and hi are issuing weights every 512 ticks by snapshot, policy and flat coefficient. The n+1 gate terms precede the two rows of n+3 proposal terms.

verify.py checks each transition from its actual prior state, saved trajectories, causal interventions and linear control. separate.py is the post-inspection comparison. Its separate.dest(seed,k,n) points to extra records containing pred in separate.EXTRA order and the two Values fractions in g. verify_extra.py checks the specialist and exploratory trajectories and records arithmetic8.json and arithmetic32.json. Those files pair alternative arithmetic with original double precision losses, ordered by seed and k. Minor floating-point differences can yield different individual predictions after thousands of updates. check_scores.py verifies summary.json and extra.json against archived forecasts. Keys give initial domain plus width, window or curve (512 ticks per point), then statistic. Raw rows are ascending seeds and columns follow run.NAMES or separate.EXTRA plus Stack and Repeat. Difference keys give left minus right. Summary vectors give mean, two descriptive percentile bounds, strict positive count, median, minimum and seed at minimum. Open index.html directly for interactive replays.

## Experiment 065

Run from the project root with Python 3.13 and NumPy (tested on 3.13.12 and 2.5.5). The run commands regenerate the compressed histories. Start at verify.py to check the saved histories in place.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/065/runs
for i in 0 1 2 3; do "$PY" experiments/065/run.py "$i" || exit 1; done
for i in 0 1 2 3; do "$PY" experiments/065/verify.py "$i" || exit 1; done
for i in 0 1 2 3; do "$PY" experiments/065/isolation.py "$i" || exit 1; done
"$PY" experiments/065/score.py
"$PY" experiments/065/check_scores.py
"$PY" experiments/065/report.py
python3 build_index.py
```

Jobs 0–3 are Drift and Oscillation at 6, then 24 motors. In experiments/065 use run.load(seed,d,c) with integer seed 86500–86515, width d and case c. Regenerate each environment with run.world(seed,d,c). run.batch(d,c) yields 16 histories in seed order, computed four at a time. pm8/probe.py holds the active units. All indices are zero based. For every tick cmd stores the terminal actions and loss stores panel error and goal cost in run.NAMES order. pick covers the first seven policies, with −2 for all and −1 for none. Use event to mask sensor and pair. y and goal are unforced panel and request.

times indexes stored examples, including every hidden shock. x is the shared passive reading. pre and code contain projections before and after intervening. prior covers only the first three policies and pred covers all nine. fork indexes paired shocks. target, branches and act use Sensor then World. Mirror uses the World output with the Sensor target. verify.py checks trajectories and decisions, isolation.py reruns without hidden labels and check_scores.py validates summary.json. Summary keys use case plus width. Raw matrices follow seed then policy. Statistics give mean, lower and upper descriptive bounds, strict positive count, median, minimum and seed at minimum. Differences use left minus right. curve has axes metric (panel error, goal cost), policy and 128-tick bin. Open index.html offline to inspect the report.

## Experiment 066

Use Python 3.13 with NumPy (tested with 3.13.12 and 2.5.5) from the project root. Omit the run.py loop to keep the existing compressed records in place.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/066/runs
for i in 0 1 2 3; do "$PY" experiments/066/run.py "$i" || exit 1; done
for i in 0 1 2 3; do "$PY" experiments/066/verify.py "$i" || exit 1; done
for i in 0 1 2 3; do "$PY" experiments/066/replay.py "$i" || exit 1; done
"$PY" experiments/066/score.py
"$PY" experiments/066/check_scores.py
"$PY" experiments/066/report.py
python3 build_index.py
```

Jobs 0–3 pair Drift and Ring first with 4 motors and then 16. In experiments/066 use run.load(seed,d,c) for the record, run.draw(seed,d) for the common external inputs and run.batch(d,c) to regenerate the 16 histories for that job. Seeds 86600–86615. pm8/movement.py contains the two-level architecture, using Bank from pm8/substitute.py. Each cmd and loss has axes tick, model in run.MODELS order and component or metric in run.METRICS order. The final reader coefficients include an intercept first. Stored examples follow run.TICKS in zero-based time. test and target are the shared sensor input and noiseless panel. common has the corresponding nine estimates. x, y and pred are the actual sensor, panel and prediction per method. effect contains the estimated motor rows for each method.

verify.py checks the reconstructed worlds, commands, all four metrics, projections, examples and learned reader. replay.py masks control-period training panels and compares all records. check_scores.py recalculates statistics in summary.json. Look up process plus width, then window plus metric. Raw rows are seeds, columns are methods. Stats and left-minus-right differences contain mean, descriptive lower and upper 95% bounds, positive count, median, minimum and seed at minimum. curve has shape metric by method by 64-tick window, including practice. Practice costs are excluded from control comparisons. Open index.html offline for the report and example browser.

## Experiment 067

From the project root with Python 3.13 and NumPy (tested on 3.13.12 and 2.5.5). Omit run.py and extra.py to check the existing records without replacing them.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/067/runs experiments/067/extra
for i in 0 1 2 3; do "$PY" experiments/067/run.py "$i" || exit 1; done
"$PY" experiments/067/score.py
for i in 0 1 2 3; do "$PY" experiments/067/extra.py "$i" || exit 1; done
"$PY" experiments/067/contrast.py
for i in 0 1 2 3; do "$PY" experiments/067/verify.py "$i" || exit 1; done
for i in 0 1 2 3; do "$PY" experiments/067/replay.py "$i" || exit 1; done
"$PY" experiments/067/check_scores.py
"$PY" experiments/067/report.py
python3 build_index.py
```

Jobs 0–3 use Drift first then Ring first at widths 4 then 16. In experiments/067 the functions run.load(seed,d,c) and extra.get(seed,d,c) open records for the nine primary and two exploratory methods. Each seed from 86700 through 86715 has external inputs regenerated by run.draw(seed,d). The model order in pm8/complete.py is followed by Half and Shift in the report. extra.py replaces slots 0 and 2 only in an independent replay. It checks all seven unaffected trajectories. All tick numbers are zero based. cmd and loss axes are tick, method, then coordinate or metric (cost, own panel MSE, common full-input MSE). Each mask marks visible channels for the sparse methods. The reader includes its bias as the first row. ticks indexes example arrays x, y, pred, effect, code and prior for actual input, panel, estimate, lower weights, issued motor representation and motor prediction. The Sensor forecast is stored separately in local. During exploratory replay Half ignores its unused forecast and Shift uses the displaced one.

verify.py reconstructs trajectories and refits all methods with Cholesky solves. replay.py inserts NaNs at the sparse observation boundary and in the unavailable panel feedback stream. check_scores.py independently checks summary.json and extra.json. Use process plus width, window plus optional Gap or Clear and metric. Raw matrices use ascending seeds then method. Stats and left-minus-right differences give mean, descriptive 95% bounds, strict positive count, median, minimum and seed at minimum. The curve axes are metric, model and 64-tick window. See index.html offline to inspect specific actions and independent common test examples.

## Experiment 068

Run from the project root with Python 3.13.12 and NumPy 2.5.5. The project stores complete action records. The portable snapshot retains all losses, fitted bases, reader weights, example actions, verification digests and replay code. To restore every command from that snapshot on the same numerical stack, run the restore.py loop below. It checks every other stored array and the digest of each reconstructed command array before writing. It skips full records. The report and summary rebuild without restoration. To generate new full records from scratch, omit restore.py and run both generation loops. To audit existing records, omit run.py and counter.py.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
for i in 0 1 2 3; do "$PY" experiments/068/restore.py "$i" || exit 1; done
mkdir -p experiments/068/runs experiments/068/fixed
for i in 0 1 2 3; do "$PY" experiments/068/run.py "$i" || exit 1; done
"$PY" experiments/068/score.py
for i in 0 1 2 3; do "$PY" experiments/068/counter.py "$i" || exit 1; done
"$PY" experiments/068/contrast.py
for i in 0 1 2 3; do "$PY" experiments/068/verify.py "$i" || exit 1; done
for i in 0 1 2 3; do "$PY" experiments/068/replay.py "$i" || exit 1; done
"$PY" experiments/068/check_scores.py
"$PY" experiments/068/report.py
python3 build_index.py
```

In experiments/068 jobs 0–3 use Drift first and Ring first for widths 12 then 32. run.draw(seed,p) reproduces maps and outside inputs for 86800–86815. run.load(seed,p,c) opens the primary record and counter.get(seed,p,c) opens the exploratory fixed-sensor replay. Model order follows pm8/synergy.py. The arrays cmd and loss start at tick 1536. Their axes are time, model, then motor or run.METRICS entry. A and B are per-panel costs, Joint charges energy once, ReadA and ReadB are matched full-input errors, Energy is the penalty. ticks uses absolute zero-based time for x, y, pred, code, forecast and common examples. basis has retained motor directions in columns followed by zero padding. gain and benefit are the validation improvements for Effects and First. A reader has its intercept in row zero.

verify.py independently reconstructs full trajectories, discovery, temporal predictions and choices. replay.py masks missing data and compares arrays exactly. check_scores.py checks summary.json and contrast.json from measured losses. Keys use first law plus width, then time window and metric. JointJoint is the joint cost in 2080–4607. GapJoint covers only gaps in that interval. Raw arrays are seed by method. Statistics and left-minus-right differences contain mean, two descriptive 95% bounds, positive count, median, minimum and seed of minimum. Curve axes are metric, method and 64-tick bin. contrast.json gives the fixed-sensor replay and the change in Random minus Effects savings. Reproduction of individual coefficients can depend on singular-vector conventions across platforms. Open index.html offline to inspect results.

## Experiment 069

Run from the project root with Python 3.13.12 and NumPy 2.5.5. Use a fresh copy to regenerate all histories. To audit the supplied primary records, omit the run.py loop. The verification loop also writes the exploratory diagnostic records. The report builds directly from the primary records and both JSON summaries.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/069/runs experiments/069/diagnostic
for i in 0 1 2 3; do "$PY" experiments/069/run.py "$i" || exit 1; done
"$PY" experiments/069/score.py
for i in 0 1 2 3; do "$PY" experiments/069/verify.py "$i" || exit 1; done
for i in 0 1 2 3; do "$PY" experiments/069/replay.py "$i" || exit 1; done
"$PY" experiments/069/diagnose.py
"$PY" experiments/069/check_scores.py
"$PY" experiments/069/report.py
python3 build_index.py
```

Jobs 0–3 use Shared then Separate at 12 motors, then the same order at 32. In experiments/069, run.load(seed,p,c) opens one history. run.draw(seed,p,i) recreates outside inputs for seeds 86900–86915 and bodies Drift (0) and Ring (1). Shared copies the first body's sign sequence to the second. Physical and observation noise are held fixed across methods. Full numeric replication may depend on singular-vector conventions and platform.

The first axes of cmd, context and loss are body, tick from 4608, then method in pm8/handoff.py order. Loss ends with cost and panel forecast MSE. Fork is the alternate decision's cost on Peer's state. The example arrays x, y, code, prior, local, pred and altcmd use run.TICKS. Prior stores projected forecasts for zero movement. Local contains the most recent enabled action and position scores. Slow contains both scores for the 192 practice packets. Basis columns have zero padding. The diagnostic files located by verify.diagnostic_file contain 63 packet measurements per body, orientation and 504 pairs of one-step costs for the random replay and sign replacement.

In summary.json each setting and width has keys combining body, window and metric. Raw rows are seeds. Differences are left minus right. Stats contain mean, descriptive 95% bounds, strict positive count, median, minimum and seed of minimum. Fork raw values give alternate costs and stats use alternate minus Peer. Curve gives mean cost and forecast MSE by tick within handoff and method. In extra.json savings are Peer minus replacement costs. The plots and offline example controls are generated in report.py and report.html.in. Open index.html directly.

## Experiment 070

Run from the project root with Python 3.13.12 and NumPy 2.5.5. Regenerate in a fresh copy. To audit existing histories, omit run.py. To rebuild only the report, use the last two commands.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/070/runs experiments/070/diagnostic
for i in 0 1 2 3; do "$PY" experiments/070/run.py "$i" || exit 1; done
"$PY" experiments/070/score.py
for i in 0 1 2 3; do "$PY" experiments/070/verify.py "$i" || exit 1; done
for i in 0 1 2 3; do "$PY" experiments/070/replay.py "$i" || exit 1; done
"$PY" experiments/070/diagnose.py
"$PY" experiments/070/check_scores.py
"$PY" experiments/070/report.py
python3 build_index.py
```

Jobs 0–3 use Shared, Separate at 12 motors, then Shared, Separate at 32. In experiments/070 use run.load(seed,p,c) to open the NPZ and run.draw(seed,p,i) to recreate sensory and physical inputs, practice, requests and signs. Seeds 87000–87015, body i = 0 Drift or 1 Ring. Shared copies the first sign sequence to the second body. Method order in pm8/revision.py. Singular-vector orientation and detailed trajectories may depend on the numerical stack.

In runs, cmd, context, fork and loss start at tick 4608 with body then time as first axes. Fork costs are local-only alternatives on Revised's states. Loss ends with method then cost and next-panel MSE. Beliefs are posteriors for the first six methods starting at tick 3072. The first reader, projections, private split sign and axis, variance, fitted links r and Pair map are preserved. Example inputs, predicted and actual panels and code forecasts use run.TICKS. Verify independently reconstructs fits with Cholesky solves, commands, outcomes and forecasts. It produces the exploratory records in diagnostic with trace axes handoff (1–63), step (0–7), branch (Revised, forced, +.9, −.9), then prior, squared movement, separation, posterior and cost. Replay masks the unavailable panel labels.

Summary keys combine setting and width, then body, window and metric. Raw rows are seeds. Active pools enabled ticks and Late is the final 256. Differences are left minus right. Fork raw gives alternate costs and stats use alternate minus Revised. Tolerance measures 1.02 × Own minus Revised at handoffs. Stats give mean, paired 95% limits, number positive, median, minimum and seed of minimum. Curve holds handoff means by step, method and loss channel. In extra.json profile averages the exploratory traces over seeds and handoffs. Coin averages the two arbitrary choices before resampling seeds. Open index.html offline.

## Experiment 071

Run in the project root with Python 3.13.12 and NumPy 2.5.5. The portable snapshot preserves every cost, admission, slot choice, candidate, fit, example and a digest for the full command log in each record. Score, diagnosis and report work without restoring commands. To audit a snapshot, run restore.py then omit the run.py loop. Restoration verifies every retained array and the digest before writing full records, skipping those already complete. For new runs from scratch omit restore.py. Use a fresh copy.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
for i in 0 1 2 3; do "$PY" experiments/071/restore.py "$i" || exit 1; done
mkdir -p experiments/071/runs
for i in 0 1 2 3; do "$PY" experiments/071/run.py "$i" || exit 1; done
"$PY" experiments/071/score.py
"$PY" experiments/071/diagnose.py
for i in 0 1 2 3; do "$PY" experiments/071/verify.py "$i" || exit 1; done
for i in 0 1 2 3; do "$PY" experiments/071/replay.py "$i" || exit 1; done
"$PY" experiments/071/check_scores.py
"$PY" experiments/071/report.py
python3 build_index.py
```

Jobs 0–3 run Drift and Ring at 12 then 36 motors. In experiments/071 run.draw(seed,p) recreates all exogenous draws for 87100–87115. run.load(seed,p,c) opens a lifetime. Method order follows pm8/recruit.py. Time starts at zero after practice. In runs, cmd and loss are step by method then motor or metric. The three metrics are control cost, prediction MSE and squared movement divided by panel width. Fork holds Earn's cost with the current candidate used once instead. Limits bound the 12 periods. Candidate gives each block's pre-existing proposal for the first five methods. Admitted is the destination slot after each block for the three memory methods, −1 for no insertion. Selected gives the chosen slot per step. Slots are zero based internally and one based on screen. P selects commands. B projects readings. Reader, action-free f, initial response and variance var are fixed after practice. Arrays x, y, pred, prob, alt and altcmd use the sample steps in ticks. Exact numeric reproduction can depend on the numerical stack and singular-vector conventions.

In summary.json keys group law, width, time window and metric. New means first visits to B, C and D. Back includes all returns. A and Other separate the original and subsequent settings on return. Early covers 32 steps and Late the final 128. Raw rows represent seeds, differences use left minus right and fork reports candidate minus selected cost. Tolerance measures 1.05 times First minus Earn on late A returns. Usage measures fraction of early Other selections inserted more than 128 steps before that visit, fraction still from practice, and total insertions. Stats contain mean, paired percentile limits, positive count, median, minimum and seed of minimum. In extra.json the exploratory curve axes are new or returning B C D, eight-step bin, method and metric (cost and forecast MSE). Matches records early reuse of a fit wholly from the same prior setting, by seed and visit. The report uses the embedded examples offline. Open index.html directly.

## Experiment 072

Run from the project root with Python 3.13.12 and NumPy 2.5.5. The offline snapshot includes complete probe trajectories and live costs, predictions at sampled times, memory records, sampled live commands and a digest for each dense live command log. Rebuilding the report does not depend on restoring those commands. To audit, use a fresh copy. Choose the restore loop for the snapshot or the run loop for new simulations. The fully expanded project can skip both loops. Restoration checks all retained arrays and each digest before writing any expanded record. Exact agreement can depend on the numerical stack.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/072/runs experiments/072/diagnostic
# From the portable snapshot
for i in 0 1 2 3; do "$PY" experiments/072/restore.py "$i" || exit 1; done
# Alternatively, uncomment to simulate from scratch instead of restoring
# for i in 0 1 2 3; do "$PY" experiments/072/run.py "$i" || exit 1; done
"$PY" experiments/072/score.py
for i in 0 1 2 3; do "$PY" experiments/072/verify.py "$i" || exit 1; done
for i in 0 1 2 3; do "$PY" experiments/072/replay.py "$i" || exit 1; done
"$PY" experiments/072/diagnose.py
"$PY" experiments/072/check_scores.py
"$PY" experiments/072/report.py
python3 build_index.py
```

Jobs 0–3 are Drift and Ring at 18 motors, then Drift and Ring at 36. In experiments/072, run.draw(seed,p) supplies exogenous draws for 87200–87215 and run.load(seed,p,c) loads one history. Method order follows NAMES and PROBES in pm8/compose.py. In runs, cmd and loss use step, method and motor or metric. Metrics are cost, panel MSE and squared command length divided by panel width. Live steps start at zero after practice. Limits mark the 14 periods. Candidate precedes each 32-step validation block. Admitted names the destination slot after it or −1. Selected gives the single-response selector's choice. Slots start at zero internally. P and B project movements and readings. Reader, initial, f and var retain the results of practice. Ticks index sampled x, pred, y and prob. Weights give signed and constrained contributions. Probe arrays begin with kind (joint or unrelated), pair (BC, BD, CD, BCD), step (0–31, displayed as 1–32) then model and feature. Probe weights give six values each for Compose, Convex and Parts. Probe probabilities are Whole's.

In summary.json raw rows represent seeds. Diff gives each comparator minus Compose. Stats contain mean, paired 95% limits, positive count, median, minimum and seed of minimum. Specific subtracts the unrelated saving from the joint saving. Tolerance measures 1.05 times First minus Compose on settled A. Live Start, Early and Late cover the first 32, first 128 and last 128 steps of each visit. Test First, Next and Late use steps 1, 2–8 and 9–32. Verify reconstructs lifetimes and branches and writes the exploratory diagnostic arrays by step, factual history (Compose or Whole), and alternative cost or alternative MSE for the factual command. Replay withholds evaluation labels. In extra.json the named method supplies the factual history for each Whole minus Compose comparison. Open index.html directly to inspect the results.

## Experiment 073

Use a fresh copy at the project root with Python 3.13.12 and NumPy 2.5.5. The snapshot includes all 128 primary histories and 64 withdrawal records. Skip the first loop to keep the saved runs. Regenerating the exploratory records is optional when they are present.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/073/runs experiments/073/withdraw
for i in $(seq 0 31); do "$PY" experiments/073/run.py "$i" || exit 1; done
"$PY" experiments/073/score.py
"$PY" experiments/073/withdraw.py
for i in $(seq 0 31); do "$PY" experiments/073/audit.py "$i" || exit 1; done
"$PY" experiments/073/check.py
"$PY" experiments/073/report.py
python3 build_index.py
```

Open index.html directly. Each job uses seed 87300 plus the remainder of the job number divided by 16. The first 16 jobs have 16 arrivals and the others 64. Each job generates both content streams and both orders. In experiments/073, run.draw(seed,n,d) and run.reorder(data,b) reproduce all inputs from the file name seed-n-d-b. Motion and Tone use d = 0 and 1. Ordered and shuffled use b = 0 and 1. Scans and slots start at zero internally. The report numbers items within a scan from one.

Read a record with score.read(seed,n,d,b) to expand keep bits. In keep the policies are Value, Count, Local, Recent, Late, Random, Given and Across. In win and gain, Full precedes Across. A winner of −1 gives no match and its gain is ignored. The old array stores Old gains for Value retrieval from scan 2048. Earlier entries are zero placeholders. Exclude Old from any window including earlier scans. Forecast stores the two context coordinates. Each block of 64 uses cw for that forecast, pw for the first five storage policies, rw for the first eight readers up to Full, and dw for Dense. The opposite stream supplies Across weights. The audit reconstructs block coefficients by Cholesky solves, checks every storage decision by threshold, and multiplies the dense summary before applying requests. It separately verifies intervention records. The script check.py recomputes interval limits and decision conditions. For a strict tie count it uses saved percentages after checking ratios, since subtracting equivalent floating point quantities in a different order can create tiny spurious wins.

In summary.json the raw mse and saving arrays follow run.NAMES. Kept follows keep order and hit and false follow win. Life includes every scan. Useful and Independent are evaluator-only subsets. Start, Swap and Return each have 2048 scans. Early is the first 256 and Late the final 1024 of a third. Stats give mean, paired percentile limits, number positive, median, minimum and seed of minimum. Vs gives Value minus a comparator in points of Zero error saved. Transfer gives Across minus Random. Continuity subtracts the shuffled advantage over Random from the ordered one. Curve stores mean MSE in consecutive bins of 256 scans, used for the pooled trajectory plot. In withdraw, win and gain columns freeze retention, reading or both from the donor. In withdraw.json the three additional columns are live Across, Random and Zero. Drop measures live minus frozen. The report embeds all examples needed for offline replay.

## Experiment 074

Reproduce in a fresh copy from the project root. Tested with Python 3.13.12 and NumPy 2.5.5. Skip the run.py and numbered geometry.py loops when using the supplied records. To use an alternative interpreter set PY to its path. Open index.html directly for offline inspection.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/074/runs experiments/074/geometry
for i in $(seq 0 63); do "$PY" experiments/074/run.py "$i" || exit 1; done
"$PY" experiments/074/score.py
for i in $(seq 0 63); do "$PY" experiments/074/geometry.py "$i" || exit 1; done
"$PY" experiments/074/geometry.py
for i in $(seq 0 63); do "$PY" experiments/074/audit.py "$i" || exit 1; done
"$PY" experiments/074/check.py
"$PY" experiments/074/report.py
python3 build_index.py
```

Each job has seed s = 87400 + i % 16, n = 16 for jobs 0–31 and 64 otherwise, and d = (i // 16) % 2 for Motion (0) or Tone (1). In experiments/074 use run.read(s,n,d) to load runs/s-n-d.npz with keep bits expanded. Generate context, contents, requests, options and hidden targets with run.draw(s,n,d). Use run.contacts(s,n,d,b,requested) for block b of 64 requests with its slice of requested indices. All indices start at zero internally. The report counts actions, probes and object positions from one.

The choice, pred and reward columns follow run.NAMES and refer to the selected command. Old's entries before scan 1024 are placeholders. Ignore Old in any window containing those scans. Keep and win use the first 11 methods. A winner of −1 means no match. Sim stores single precision cosines against every arrival in order Round, Forward, Gram, Raw, Commands, Late and Broken. Digest covers the original double precision values per block. Forecast and effort give the two slow predictions and sum of squared probe lengths per scan. Each block starts with context, priority, reading and Fresh coefficients cw, pw, rw and fw. Full and Random ignore priority scores. The geometry files store winner, choice, selected prediction and reward by changed scan, method (Round, Gram, Project) and geometry (original, rotated) on the live Round history.

The raw rows in summary.json follow ascending seed. Savings measure percent of First's regret avoided, hit, kept and false are percentages of each window and vs subtracts the named method from Round. Life includes all 3,072 decisions. Start, Change and Return each span 1,024 scans. Early takes the first 128 and Late the last 512 of a third. Useful and Independent partition Change by the hidden payoff source. Curve gives mean regret by 128 scans and method. In extra.json raw arrays give savings and useful hit percentages, then method and geometry as above. Each stats entry gives the mean, 95% bootstrap endpoints, number positive, median, minimum and seed of minimum. The audit reconstructs probe pairs, fits, storage, matches, choices and factual teaching independently and checks windows and both substitutions. The check script recomputes paired intervals and protocol decisions.

## Experiment 075

Use a fresh copy at the project root with Python 3.13.12 and NumPy 2.5.5. Keep experiments/074/run.py available for the generator utilities. Skip the first loop when using the 64 supplied records. Open index.html directly.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/075/runs
for i in $(seq 0 63); do "$PY" experiments/075/run.py "$i" || exit 1; done
"$PY" experiments/075/score.py
for i in $(seq 0 63); do "$PY" experiments/075/audit.py "$i" || exit 1; done
"$PY" experiments/075/check.py
"$PY" experiments/075/report.py
python3 build_index.py
```

Job i maps to seed s = 87500 + i % 16, n = 16 for jobs 0–31 and 64 otherwise, d = (i // 16) % 2 with Motion first for 0 and Tone first for 1. From experiments/075 load runs/s-n-d.npz with run.read(s,n,d) to expand keep bits. Generate inputs with a = run.draw(s,n,d), q = run.block(s,n,d,b,a) for zero-based block b of 64 scans. For j from zero through three, run.contact(q,r['ww'][b,j],run.NAMES[j],a['W']) regenerates movements, measured work, readings, similarities and Spare's alternate request. Digest records a per-block SHA-256 checksum of the float64 movements, work outputs, readings and alternate readings in that order for each worker. Sim contains float32 similarities to all arrivals for Work, Spare, Noise, Switch and Foreign. The actual decisions use double precision. Within a scan the report starts numbering movements, objects and commands at one.

Work and energy use the first four methods in run.NAMES. ROUTE maps each method to its worker. Keep and win use the first seven methods. The winner −1 means a miss. Old reuses Switch's retention and matches. Choice, pred and reward store the issued action index, predicted payoff and actual payoff for each method. Old uses placeholders before 1024, so ignore its raw and mean columns for any window including that time. The first block uses common charged random commands. The per-block coefficients ww, cw, pw and rw predict work, context, storage priority and final value. Forecast records context predictions. Random ignores its priority fit. The audit rebuilds the worker and memory decisions including coefficients from past chosen outcomes. The separate check script verifies windows, paired intervals and each decision condition.

In summary.json the first word names the initial content and the number gives arrivals. Each raw array lists ascending seeds. Life covers all scans. Thirds are Start, Change and Return, with the first 128 after each transition also scored. Repeated and Varying omit the first 64 scans. Their Change subsets cover the middle third only. Count and useful give all requests and informative requests, respectively. Hit and wrong refer to the latter in percent. Regret, loss, priced and mse use all requests. Work and energy are sums per scan. Pair keys concatenate a metric and two method names, with positive values favoring the first. Price ratios divide a method's unpriced advantage over Work by its added energy per seed. Each comparison lists mean, descriptive bootstrap limits, number positive, median, minimum and seed of minimum. The slider reprices the same recorded actions without changing training.

## Experiment 076

Reproduce from the project root in a fresh copy with Python 3.13.12 and NumPy 2.5.5. Keep experiments/074/run.py and experiments/075/run.py for the shared generator utilities. The snapshot contains all 48 records. Skip the first loop to use those records unchanged.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/076/runs
for i in $(seq 0 47); do "$PY" experiments/076/run.py "$i" || exit 1; done
"$PY" experiments/076/score.py
for i in $(seq 0 47); do "$PY" experiments/076/audit.py "$i" || exit 1; done
"$PY" experiments/076/check.py
"$PY" experiments/076/report.py
python3 build_index.py
```

Open index.html directly. Each job uses seed s = 87600 + i % 12, n = 16 for the first 24 jobs and 64 otherwise, order d = (i // 12) % 2 with Motion first for 0 and Tone first for 1. In experiments/076, load runs/s-n-d.npz using r = run.read(s,n,d). Recreate the life with a = run.draw(s,n), q = run.block(s,n,d,b,a) for block b of 64 scans and run.move(q,r['ww'][b],a['W']). The protocol's job vector is normalized in six coordinates, on the unit sphere in that space. All stored indices and scan numbers are zero based. The report counts movement steps, slots and actions from one.

Each scan spans 20n storage ticks and a marked request of 20 more. The two mask planes store Effect and Sight cuts packed in big bit order, starting at tick 12 and then every fourth tick through 20n − 12. Ignore padding. Earlier copies the preceding Effect mask, starting with a cut every 20. The first seven run.NAMES columns index candidate counts, retained left and right endpoints (right exclusive), cosine similarities and winning slot (−1 on a miss). Slot order follows selection rank. Similarities are recorded in float32 after matching in float64. True request endpoints and informativeness are truth and useful. Choice, pred and reward follow all nine methods. Pay has all eight evaluator outcomes. Old uses live Effect memories, with placeholders before scan 512. Ignore Old in Life and Start. Work and energy give sums per scan, shared across all policies. Forecast is the issued slow context. Per-block ww, cw, pw and rw are the issued work, context, storage and reader coefficients. Digest covers full-precision movements, work observations, storage and query readings, payload, both gain traces and retained similarities.

In summary.json the condition key gives the first content and load. Each window stores ascending seed values, means, regret statistics and paired savings (second named method's regret minus first's). Statistics list mean, bootstrap limits, positive count, median, minimum and seed of minimum. Life includes all scans. Thirds are Start, Change and Return, early windows the first 128 after each switch. Useful and Independent split Change. Count and useful are request totals. Best and got are mean shared duration divided by union duration for the best kept interval and retrieved interval on informative requests, empty on Independent. The audit uses explicit sliding-window residuals, direct interval fits and Cholesky solutions from factual teaching. The check script verifies the masks for scoring, overlaps, aggregates, paired statistics and decision criteria.

## Experiment 077

Use a fresh copy of the project root with Python 3.13.12 and NumPy 2.5.5 for the recorded environment. Keep experiments 074–076 and the shared pm8 and reports modules available. The simulation overwrites its own run files. To check existing records only, skip the run.py loop.

```sh
set -e
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/077/runs
for i in 0 1 2 3; do "$PY" experiments/077/run.py "$i"; done
"$PY" experiments/077/score.py
"$PY" experiments/077/diagnose.py
for i in 0 1 2 3; do "$PY" experiments/077/audit.py "$i"; done
"$PY" experiments/077/check.py
"$PY" experiments/077/report.py
python3 build_index.py
```

Open index.html directly. Jobs 0–3 cover Motion first and Tone first with eight slots, then the same orders with 32. Each runs seeds 87700–87711 together so Foreign can use the preceding seed’s query with wraparound. From experiments/077 use r = run.read(s,k,d) for runs/s-k-d.npz with seed s, capacity k and order d = 0 or 1. Regenerate inputs with run.draw(s,k,d) and run.experience. The digest covers work movements, work results, sensor and payload streams, requests and the three interval tables in order. Decision j uses movements through tick 12(j+1) exclusive. Change begins at decision 2048 and Return at 4096.

cur and prev index the current and immediately preceding encounters, with −1 for no predecessor. ids maps encounters to objects. visit counts from one. ends and cuts are exclusive tick endpoints. arrivals gives one-based interval numbers becoming eligible in Effect, Clock and Given, zero for none. slots contains one-based interval numbers, zero for an empty position, with planes Live, Recent, Clock and Given. Nonempty records remain in chronological order. win indexes physical slots from zero, −1 on a miss. conf is similarity on a hit, one on a Given hit and zero on a miss. Both use the first eight columns of run.NAMES. Foreign, Flag, Trust and Old use Live storage. Old uses Live retrieval. pay stores the eight evaluator payoffs. choice, pred and reward cover all ten methods in run.NAMES order. Ignore Old placeholders before 2048, including in Life. ww, cw, pw and rw store work, context, retention and reader coefficients issued every 64 decisions. forecast is the issued context prediction. work and energy sum costs over the 12 shared movements.

summary.json keys give the first content type and capacity. Each window lists raw seed results in ascending order and their means. Life includes startup. Early windows span the first 128 choices after each switch. Repeat, New, Distant and Updated are within Change. Regret pairs give second method minus first. Statistics are mean, lower and upper descriptive 95% paired bootstrap bounds, positive count, median, minimum and its seed. diagnosis.json stores the exploratory overlap and version checks in Live then Recent order. audit.py rebuilds timing, memory competition, readings, factual learning and choices. check.py checks windows, costs, paired statistics, diagnostics and the decision rules.

## Experiment 078

Run from a fresh copy of the notebook root with Python 3.13.12 and NumPy 2.5.5 for the recorded environment. Keep experiments 074–077, pm8 and reports available. The simulation overwrites its own run files. Skip its first loop to check existing records.

```sh
set -e
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/078/runs
for i in $(seq 0 47); do "$PY" experiments/078/run.py "$i"; done
"$PY" experiments/078/score.py
"$PY" experiments/078/diagnose.py
for i in $(seq 0 47); do "$PY" experiments/078/audit.py "$i"; done
"$PY" experiments/078/check.py
"$PY" experiments/078/examples.py
"$PY" experiments/078/report.py
python3 build_index.py
```

Open index.html directly. Job i runs seed s = 87800 + i % 12, capacity k = 8 for the first 24 jobs and 32 for the rest, order d = (i // 12) % 2 with Motion first for zero. Each file runs/s-k-d.npz contains both Shared and Private in that order. From experiments/078 use r = run.read(s,k,d) and a,q,log = run.prepare(s,k,d) for exogenous inputs, movement queries and common records. Reconstruct work movements and readings with run.base.experience(a). The digest covers work movements and outcomes, sensors, noisy payload, interval table, queries, cue, options and both target arrays. The simulator exports only one chosen payoff per active learner to the fitting code. The full payoff table remains available for evaluation.

All indices start at zero except visit and win. A time endpoint is exclusive. Decision t follows 12(t+1) movements. cur indexes encounters, obj indexes individuals, family labels are for evaluation and Given. ends are true endpoints and cuts are inferred endpoints. win counts inferred records from one, zero on a miss. sim and mem store the accepted match and content. labels gives center assignments for Centers, Fixed, Given and COnly. ww and cw are the issued work and context maps inherited from 077. work and energy are sums per decision. pay gives both worlds’ eight possible outcomes. Each world's fast and slow use the first eight and first six run.NAMES methods respectively, with maps issued every 64 decisions. choice, pred and reward follow all 12 methods. Ignore DOld and COld before 2048. They use block 32 coefficients. DDelay and CDelay use a 64-decision lag with zero upper input at startup.

summary.json stores seed rows and means by order, capacity and window. First, Short, Long, New, Repeat and Updated are within Change. First and AllFirst count only the first decision for each identity. For each pair the value is the second method's regret minus the first's. Difference subtracts that paired value in Private from Shared. Statistics list mean, percentile bounds, positive count, median, minimum and its seed. diagnosis.json gives the additional one-choice interventions, world then removed contribution (episode, upper). Positive indicates a benefit from including the term. examples.json preserves the chosen examples at full precision before offline embedding. audit.py recomputes input timing, visits, local fits, center assignments, dense normal equations for all six upper fits, scores and factual feedback. check.py separately verifies masks, summaries, interventions and bootstrap statistics.

## Experiment 079

From a fresh copy of the project root use Python 3.13.12 and NumPy 2.5.5 for the recorded environment. Keep experiments 074–078 including 078/audit.py and the pm8 and reports modules. The run.py loop overwrites its own histories. Skip it to verify saved runs.

```sh
set -e
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/079/runs
for i in $(seq 0 47); do "$PY" experiments/079/run.py "$i"; done
"$PY" experiments/079/score.py
"$PY" experiments/079/diagnose.py
for i in $(seq 0 47); do "$PY" experiments/079/audit.py "$i"; done
"$PY" experiments/079/check.py
"$PY" experiments/079/examples.py
"$PY" experiments/079/report.py
python3 build_index.py
```

Open index.html directly. Job i runs seed s = 87900 + i % 12, capacity k = 8 for the first 24 jobs and 32 thereafter, order d = (i // 12) % 2 with Motion first for 0. Each runs/s-k-d.npz records the inherited 078 source and a matched pair of new tasks. From experiments/079 load r = run.read(s,k,d). The old record names, digest and time conventions are as in 078. The source policies use the src_ prefix. src_fast and src_slow contain the two Direct readers in Shared and Private order. For all source maps regenerate a,q,log = run.prior.prepare(s,k,d) and run.source(a,q,log), with full array digests hash_fast and hash_slow. The chosen arms and received payoffs for every policy are stored. New-task choice t follows source choice index t+2048 on the same evidence, before either payoff. Time in the replay starts at zero on the new task. Actions, family and group indices display from one.

The new query is the final 4,096 movement codes. message contains normalized Reuse, Frozen, Private and Random vectors. options and feedback are shared. table, target, group and outcomes supply evaluator truth. All two-world arrays are Linked then Unrelated. Each world has choice, prediction and reward in run.NAMES order, including evaluation-only payoffs. Only positions marked feedback teach. Matched trains on Reuse's choice and reward. Old uses Reuse's coefficients from block 24, and its placeholders before new choice 1,536 are excluded from scores. coeff stacks 64 rows of flattened maps in policy order excluding Old. Each map has four columns. Row counts are 9, 9, 9, 9, 37, 37, 1 and 1 + family count. Row zero is the action baseline.

summary.json lists per-seed records and means. First windows use each individual's very first decision in the entire source life. Pair names give the second policy's regret minus the first's. Difference subtracts Unrelated from Linked. Statistics contain mean, bootstrap limits, positive count, median, minimum and worst seed. diagnosis.json has separate evaluator-only linear probes. Rows begin with test count, then follow diagnose.MODELS. examples.json stores selected inputs, forecasts, actions and payoffs before rounding for offline display. audit.py reuses the 078 independent source checks, reconstructs both group assignments, feedback schedule and projections, and verifies every issued fit and choice. check.py independently verifies masks, bootstraps, source and consumer aggregates and diagnostic fits with augmented least squares.

## Experiment 080

Use Python with NumPy (tested with 3.13.12 and 2.5.5). From the project root in a clean working copy run the following. Skip the run.py loop to audit the saved records. Use the original numerical environment for byte comparisons of fitted weights.

```sh
set -e
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/080/runs
for i in $(seq 0 47); do "$PY" experiments/080/run.py "$i"; done
for i in $(seq 0 47); do "$PY" experiments/080/score.py "$i"; done
"$PY" experiments/080/score.py
"$PY" experiments/080/diagnose.py
for i in $(seq 0 47); do "$PY" experiments/080/audit.py "$i"; "$PY" experiments/080/examples.py "$i"; done
"$PY" experiments/080/check.py
"$PY" experiments/080/report.py
python3 build_index.py
```

Open index.html directly. Job i uses seed s = 88000 + i % 12, n = 12 for the first 24 jobs and 48 thereafter, and d = (i // 12) % 2 for Springs or Traffic first. In experiments/080 load r = run.read(s,n,d) from runs/s-n-d.npz. sites contains two physical worlds in Springs, Traffic order with 8,192 post-warmup ticks and n sites. noise has n/2 pairs. run.inputs(r,d) returns the mixed life's signed gap and cue followed by the isolated reference gap and cue. run.play(r,d) regenerates all forecasts, context predictions, isolated forecasts and two digest arrays. Each SHA-256 row covers the context weights, learned local maps in method order and learned future maps issued for that block.

Use np.unpackbits with axis=-1 and default big bit order on bits, isolated and context. One means first endpoint. The axes of bits are current or next, pm8.interpret.METHODS, pair, tick. isolated omits method and context omits horizon and method. Ignore Old placeholders before tick 4,096. Match returning tick t ≥ 8,192 to isolated tick t−4,096. Index ticks from zero. Both scores omit the final tick.

scores/ stores per-job results. summary.json gives the counts, raw scores in seed order and means. Now and Next report second method's regret minus first method's, with mean, paired bootstrap limits, positive count, median, minimum and worst seed. diagnosis.json contains exploratory 64-tick return blocks in Loop, Lean, Add, Given, Old, Isolated order and a separate lifetime Add comparison. examples/ contains the matched records before display rounding. audit.py reconstructs the physics, causal fits and decisions independently. check.py verifies score windows, regret calculations, resamples and diagnostics.

## Experiment 081

Use Python with NumPy (tested with 3.13.12 and 2.5.5). In a fresh working copy run the following from the project root. Skip the run.py loop to verify the saved fits. To check byte-level forecast digests use the same numerical environment.

```sh
set -e
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/081/{runs,scores,traces,paths}
for i in $(seq 0 95); do "$PY" experiments/081/run.py "$i"; done
for i in $(seq 0 95); do "$PY" experiments/081/score.py "$i"; done
"$PY" experiments/081/score.py
for i in $(seq 0 95); do
    "$PY" experiments/081/diagnose.py "$i"
    "$PY" experiments/081/pathcheck.py "$i"
done
"$PY" experiments/081/diagnose.py
"$PY" experiments/081/pathcheck.py
for i in $(seq 0 95); do "$PY" experiments/081/audit.py "$i"; done
"$PY" experiments/081/check.py
"$PY" experiments/081/report.py
python3 build_index.py
```

Open index.html directly. Job j has seed s = 88100 + j % 12. Its group (n,d,a) follows run.CASES in groups of 12, with size 16 then 96, domain Flow then Votes and Together then Apart varying fastest. In experiments/081 use r = run.read(s,n,d,a) for runs/s-n-d-a.npz. Times, sites and block numbers start at zero. init and noise hold the matched innovations, perm maps modes to influences, edges and modes specify the hidden environment, and x contains 2,177 readings per site. Each bank row is a fit on 64 one-step origins. pick indexes the chosen block by refresh, selector (Local, Shared, Nearby), site, with −1 for fallback. recent and fast store current fits. direct, dpick and fallback are the two-step analogues for Direct. Full logs are for replay. The learner accesses only the latest 24 eligible maps.

Forecasts are stored in factored form. run.play(r,d) reconstructs the full tensor without refitting, axes one or two steps, pm8.mosaic.NAMES, origin, site. digest checks the resulting double precision tensor. Direct's one-step slot copies Local for layout only. Cut's incoming predictions are Recent from both neighbors and Local at the center. scores/ holds the per-seed scores and examples before offline rounding. summary.json reports raw and mean squared errors, counts and paired two-step savings in stats. Each statistic gives the mean, bootstrap endpoints, positive count, median, minimum and worst seed. A method key gives its error minus Local's. KnownZero gives Zero minus Known. diagnosis.json and traces/ group exploratory four-tick means by seed, window and policy, with two appended fractions for distinct block IDs and all three pure mode matches. paths.json and paths/ are the exploratory restricted-pair analysis. audit.py checks dynamics, ridge equations, eligibility and minimization, issued forecasts, windows, examples and traces. check.py independently verifies counts, resampling, schedule pairing and the restricted paths.

## Experiment 082

Use the project root and Python with NumPy (tested with 3.13.12 and 2.5.5). Use the same numerical environment for exact forecast digests. For a full replay in a fresh working copy run the following.

```sh
set -e
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/082/{runs,scores,timing}
for i in $(seq 0 23); do "$PY" experiments/082/run.py "$i"; done
for i in $(seq 0 23); do "$PY" experiments/082/score.py "$i"; done
"$PY" experiments/082/score.py
for i in $(seq 0 23); do "$PY" experiments/082/diagnose.py "$i"; done
"$PY" experiments/082/diagnose.py
for i in $(seq 0 23); do "$PY" experiments/082/audit.py "$i"; done
"$PY" experiments/082/check.py
"$PY" experiments/082/report.py
python3 build_index.py
```

To audit existing raw files skip the run.py loop. The 082 snapshot stores compact copies in portable/. To reconstruct and verify the full runs against these in a fresh snapshot use this loop in place of run.py after setting the environment above.

```sh
for i in $(seq 0 23); do "$PY" experiments/082/portable.py restore "$i"; done
```

The portable copies store full readings, all fast maps, choices and contact histories. Only the simulator random draws in noise and the slow coefficients in slow are regenerated. portable.py checks both arrays against saved SHA-256 values, replays decisions and checks every fast forecast through its digest. Use portable.py pack with each job number on a full set of runs to recreate and test the compact copies.

Job i uses seed s = 88200 + i % 12, n = 16 for i < 12 and 64 otherwise. In experiments/082 load r = run.read(s,n) from runs/s-n.npz. x is indexed by time, domain (Flow, Votes), site. drive includes 16 preceding ticks, perm maps modes to local influences, group and lag describe original affiliations and delays, and onset gives private deviations. run.world(r) returns group, undisturbed mode, private mask and realized influence. Flattened addresses 0 to n−1 belong to Flow and n through 2n−1 to Votes. Trials and contacts change every 128 ticks. contacts contains Echo, Raw and Error in that order. chosen gives absolute block numbers per method, issue and flattened address for the first nine methods. −1 means Recent. Each issue lasts eight ticks. slow is in Echo, Raw, Error, Shift, Plain and Told order, then issue, address and coefficient. The 64-transition bank, Recent and Fast logs hold three coefficients per site. run.play(r) regenerates forecasts without refitting, indexed by horizon, pm8.echo.METHODS, origin, domain and local site. Times and addresses start at zero.

scores/ contains unrounded examples and per-job measurements. summary.json groups mean squared errors and contacts by setting and window. Contact axes give matching driver, leading role, both, then selector. One and Two give comparison error minus Echo's, except ToldLocal which is Local minus Told. Statistics list the mean, paired bootstrap limits, positive count, median, minimum and worst seed. timing/ and diagnosis.json concern the exploratory substitution. They list Echo, delayed, Local and Recent losses and savings over the last three. audit.py independently checks trajectories, ridge equations, evidence, eligibility, selector optimality, actions of each forecast map, examples and windows. It uses the issued floating-point order to resolve tied scores and checks each delayed maximum independently. check.py verifies all aggregates and intervals.

## Experiment 083

Private memory intervals, asynchronous refresh phases and learned translation between sensors. Run from the project root with NumPy (tested with Python 3.13.12 and NumPy 2.5.5). Reuse the 082 simulator and the pm8 package in this tree. Skip the run.py loop to verify the archived runs.

```sh
set -e
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/083/{runs,scores,bridge,examples}
for i in $(seq 0 23); do "$PY" experiments/083/run.py "$i"; done
for i in $(seq 0 23); do "$PY" experiments/083/score.py "$i"; done
"$PY" experiments/083/score.py
for i in $(seq 0 23); do "$PY" experiments/083/diagnose.py "$i"; done
"$PY" experiments/083/diagnose.py
for i in $(seq 0 23); do "$PY" experiments/083/audit.py "$i"; done
"$PY" experiments/083/check.py
"$PY" experiments/083/report.py
python3 build_index.py
```

Job i uses s = 88300 + i % 12 and n = 16 for the first 12 jobs, then 64. In experiments/083 import run, load r = run.read(s,n) from runs/s-n.npz and compute a = run.features(r), p = run.play(r,a). Forecast axes are horizon, pm8.translate.METHODS, origin, domain (Flow then Votes), site. x, group, lag, drive, onset, perm and trials follow 082. Regenerate noise with run.prior.setup(s,n) and compare its digest with noise_sha. phase sets the first issue per site. length and evict specify archive duration and replacement slot by interval and flattened site. contacts gives trial, selector (Translate, Slopes, Readings, Age), flattened site. chosen holds private serials for the first nine policies by issue and flattened site, with −1 for the recent fit. Sites 0 through n−1 are Flow, then Votes. Time and serials start at zero.

Reconstruct the fits with log,(a,b,z,q) = run.train(r,run.told(r),True). Compare the digests of a['bank'], log['slow'], q and p with map_sha, slow_sha, link_sha and digest. The slow coefficients cover the first eight policies. q contains the translated vectors for Translate, Slopes, Readings and Told. scores/ and summary.json hold measurements by job and by setting. One and Two give comparison error minus Translate error, except ToldLocal which gives Local minus Told. Each vector lists mean, lower and upper bounds, positive count, median, minimum and worst seed. bridge/ and diagnosis.json hold the exploratory replay with partners fixed. Positive savings favor the first named method there. audit.py checks physical records, fits, trajectories, issued choices and windows, and writes examples/. check.py verifies aggregate statistics and bootstrap bounds.

## Experiment 084

The 078 actor now controls access to one of four instruments. This tree includes the original 078 generator and audit and their earlier dependencies. Run from the root with Python and NumPy (tested on 3.13.12 and 2.5.5). Skip the run.py loop to replay saved actions. diagnose.py is an exploratory probe added after scoring. Each numbered job runs independently within a given loop.

```sh
set -e
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/084/{runs,examples,probes,scores}
for i in $(seq 0 47); do "$PY" experiments/084/run.py "$i"; done
"$PY" experiments/084/score.py
for i in $(seq 0 47); do "$PY" experiments/084/audit.py "$i"; done
for i in $(seq 0 47); do "$PY" experiments/084/diagnose.py "$i"; done
"$PY" experiments/084/diagnose.py
for i in $(seq 0 47); do "$PY" experiments/084/check.py "$i"; done
"$PY" experiments/084/check.py
"$PY" experiments/084/report.py
python3 build_index.py
```

For a job i in experiments/084 import run and use s,k,d = run.job(i), r = run.read(s,k,d). s is 88400 + i % 12. k is 8 for jobs 0–23 and 32 thereafter. d cycles every 12 jobs from Motion first (0) to Tone first (1). Both orders use the same visit sequence. Obtain a,q,l = run.old.prepare(s,k,d) to reconstruct the original worker, options, movement queries, cue and episodic inputs. Call truth,x,y,e,j = run.sensing(s,k,a,l) for the two port mappings, potential measurements, payoffs, exploration mask and uniform draws. The pay field stores the original 078 targets projected on actions before the fresh component. The reward field contains the new payoffs of every possible action for evaluation.

Runs have Linked then Private as axis zero for port, choice, pred and truth. For the first three, the next axes are method and decision. port has Dual, Random, Reward, Bare (−1), Forget, Told, Flat and Delay. choice and pred give each selected option and its forecast, adding Reverse, Silence, then Force 1 through Force 4. Only the first seven update. For world h regenerate all weights with run.simulate(q,a['cue'],l['mem'],l['sim'],a['opts'],y,x[h],truth[h],e,j). Each block's packed coefficients are six sets of 6 fast and 288 slow parameters, five banks of four 36-input maps (Dual, Random, Reward, Forget and Reward's separate selector), then Flat's 436. audit.py verifies the fit digest, reconstructs the entire upstream history using 078's independent audit and checks all choices and fitted normal equations. examples/ records matched action scores, observations and targets. The report rounds embedded values to six decimals.

summary.json gives unrounded seed values, means and paired statistics. The last four forced actions become Uniform in the summary through averaging, followed by Silence. Hit fractions cover the eight port rows only. Bare's zero is a placeholder. A named contrast gives Dual's payoff minus that alternative except explicit pairs such as ToldBare, which give the first minus the second. Difference subtracts the Private contrast from Linked. Vectors give mean, lower and upper bounds, positives, median, minimum and worst seed. probes/ holds actual queries, factual sensor projections and residuals and signed predictions for Dual, family, full labels and constant. diagnosis.json records their useful-port hits, signed hits and weight error. check.py verifies these fits independently and uses scores/ to check the counts, aggregates and bootstrap limits. With jsdom available to Node, run the optional offline control checks from the root.

```sh
node experiments/084/verify.cjs
for i in 0 1 2 3; do node experiments/084/verify.cjs "$i"; done
```

## Experiment 085

Slow teaching from completed encounters on the 084 actor. Run from the project root with Python and NumPy (tested on 3.13.12 and 2.5.5). Keep the preceding source tree including experiments 075–078 and 084. Each job is independent within its loop. Skip run.py to replay saved records.

```sh
set -e
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/085/{runs,examples,scores,diagnostic}
for i in $(seq 0 47); do "$PY" experiments/085/run.py "$i"; done
"$PY" experiments/085/score.py
for i in $(seq 0 47); do "$PY" experiments/085/audit.py "$i"; done
for i in $(seq 0 47); do "$PY" experiments/085/diagnose.py "$i"; done
"$PY" experiments/085/diagnose.py
for i in $(seq 0 47); do "$PY" experiments/085/check.py "$i"; done
"$PY" experiments/085/check.py
"$PY" experiments/085/report.py
python3 build_index.py
```

The portable snapshot retains every planned run, all exploratory actions, port choices, predictions, weights and checksums. Use the following loop instead of the numbered diagnose.py loop to restore and verify omitted arrays from portable/. It reconstructs the centered movement description and the three exploratory teaching codes, checking their digest. Use pack instead of restore on complete runs to recreate and test the compact records.

```sh
for i in $(seq 0 47); do "$PY" experiments/085/portable.py restore "$i"; done
```

In experiments/085 import run and load s,k,d = run.job(i) then r = run.read(s,k,d). Seeds are 88500 + i % 12. Jobs 0–23 have eight retained visits and six families, jobs 24–47 have 32 and 24. Orders alternate every twelve jobs. Call a,q,l,comp,desc = run.prepare(s,k,d) then truth,x,y,e,j = run.sensing(s,k,a,l) as in 084. comp lists maps by inferred interval. desc gives issued and teaching codes, zero-based interval index of the reply (−1 if absent), winners updating Part and Whole and the two banks by block. best, revised and overlap refer to Part, Whole and Fixed. Last pending codes can be inspected but never train.

For condition h (0 Linked, 1 Private) reconstruct logs,weights,detail = run.simulate(desc,a['cue'],l['mem'],l['sim'],a['opts'],y,x[h],e,j,True). detail gives every action score and sensor weight. Each row of weights by block and method packs six fast, 288 slow payoff and 144 port coefficients. In runs/ port, choice and pred have axes condition, method, decision. The first ten methods follow pm8.reconsider.NAMES and teach from factual outcomes. Mute and Shift follow as evaluations. Force 1–4 appear as the last four choice and pred rows and become Uniform in summary.json by averaging. Positive contrasts favor the first policy. Difference subtracts Private from Linked. Vectors give mean, paired percentile limits, positives, median, minimum and worst seed.

audit.py independently checks the worker, event detection, banks, replies, sparse updates and choices, compares Dual with 084, and writes the matched examples. diagnose.py is exploratory. Its three saved policies are centered Part, centered Whole and Whole trained without revision. diagnosis.json gives payoff in order Part, Whole, Now, then those three. check.py reconstructs the diagnostic fits, checks every window and uses scores/ to verify the aggregates and bootstrap intervals. Node with jsdom can check the controls from the project root.

```sh
node experiments/085/verify.cjs
for i in 0 1 2 3; do node experiments/085/verify.cjs "$i"; done
```

## Experiment 086

Run from the project root in bash or zsh. Tested on Python 3.13.12 and NumPy 2.5.5 with single-threaded linear algebra. Matching the numeric environment matters for exact digests. This experiment imports published code from earlier folders. The offline snapshot has both sets of run records. Skip the numbered run.py and diagnose.py loops when using those records.

```sh
set -e
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/086/{runs,examples,scores,zero}
for i in $(seq 0 47); do "$PY" experiments/086/run.py "$i"; done
"$PY" experiments/086/score.py
for i in $(seq 0 47); do "$PY" experiments/086/examples.py "$i"; done
for i in $(seq 0 47); do "$PY" experiments/086/diagnose.py "$i"; done
"$PY" experiments/086/diagnose.py
for i in $(seq 0 47); do "$PY" experiments/086/check.py "$i"; done
"$PY" experiments/086/check.py
"$PY" experiments/086/report.py
python3 build_index.py
```

From experiments/086 import run, audit and score. Load r = run.read(*run.job(i)) or reconstruct r,a,x,logs,receipt,beta,features,weights = audit.audit(*run.job(i)). Seeds are 88600 + i % 12. Jobs 0–23 retain eight inferred visits, the rest retain 32. Starting domain changes every 12 jobs. Names follow pm8.commitment.NAMES. Method, decision and option index the full forecast arrays in logs. Saved pred and future retain the chosen and next numbered option at the selected horizon for future, alongside full digests. The level includes the last observation after decision 6143. Reward stores evaluation outcomes for all jobs. Only the chosen one teaches. Weights holds fast and delayed block fits. The last policy uses physical equations instead of a learned delayed fit. examples.py invokes the full planned audit before generating eight matched records per seed.

score.measures reconstructs the measured interventions. summary.json gives planned means and seed arrays, with positive paired contrasts favoring the first policy. The deviation contrast is squared error saved. Paired statistics are mean, 95% limits, positives, median, minimum and lowest seed by effect. zero/ holds the separate exploratory actor with all requests set to zero. diagnosis.json compares Return and this actor on the original requests in that order, with metrics utility, payoff, squared deviation and signed level. check.py verifies the exploratory trajectories, interventions and aggregates against independent calculations in scores/. For the latest card and replay checks use Node with jsdom available from the project root.

```sh
node experiments/086/verify.cjs
for i in 0 1 2 3; do node experiments/086/verify.cjs "$i"; done
```

## Experiment 087

From the project root, bash or zsh, Python 3.13.12 with NumPy 2.5.5 and single-threaded linear algebra. The original worker imports code from 078–085. For exact checksums use the same math environment. The snapshot includes all current records. Skip the numbered run.py loop to audit them directly.

```sh
set -e
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/087/{runs,examples,scores,sign}
for i in $(seq 0 47); do "$PY" experiments/087/run.py "$i"; done
"$PY" experiments/087/score.py
for i in $(seq 0 47); do "$PY" experiments/087/examples.py "$i"; done
"$PY" experiments/087/check.py
"$PY" experiments/087/report.py
python3 build_index.py
```

From experiments/087 import run, audit and score. Load r = run.read(*run.job(i)). Seeds 88700–88711 repeat across domain orders (12 per order) and panel widths (24 per width). All retain 32 visits. Methods follow pm8.relevance.NAMES. job 40 is the no-change sign replay example. r['state'] gives the first three physical variables for each actor, with remaining shared processes in extra. Multiply their concatenation by mix to reproduce the measured panel. The actual scalar is indexed by need. The learner only gets timestamped cost eight choices later. r['projection'] and r['w'] give the deployed and fitted weights per 64-decision block. r['future'] and r['pred'] store chosen forecasts with full digests. Call r,logs,a,x,flip,mass = audit.verify(*run.job(i)) for the full panel, option predictions, fast and delayed fits, input data, exploratory sign decisions and scheduled arrivals. The audit also checks the common worker and reconstructs the linear solves, histories and actions independently.

examples.py runs the full audit, builds matched examples and saves independent lifetime statistics to scores/ and exploratory actions to sign/. check.py independently verifies the latter's sign choices and fixed-receipt effects, checks summary.json against the reconstructed scores and regenerates diagnosis.json. Stats give mean, paired 95% limits, positives, median, minimum and worst seed. Positive deviation differences mean error saved. The exploratory width table uses paired Recode seed differences in summary.json.

The archived superseded/ files contain only the original Carry rows, old digests and summary from before the boundary-order correction. Other trajectories were identical. For historical comparison only, in a separate copy remove the assignment to issued[1,t] inside learn in pm8/relevance.py, rerun the numbered simulation and pass that copy's absolute runs directory as the second argument to compare.py after the job number in the corrected project. The normal reproduction above uses the corrected version throughout.

Optional report checks with Node and jsdom from the project root while 087 is the newest card.

```sh
node experiments/087/verify.cjs
for i in 0 1 2 3; do node experiments/087/verify.cjs "$i"; done
```

## Experiment 088

Run from the repository root with Python 3.13.12 and NumPy 2.5.5, as used here. In the snapshot, skip the run.py loop to audit the saved records. For a fresh simulation use a separate copy so the original records remain available.

```sh
set -e
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/088/{runs,scores,examples}
for i in $(seq 0 47); do "$PY" experiments/088/run.py "$i"; done
"$PY" experiments/088/score.py
for i in $(seq 0 47); do "$PY" experiments/088/examples.py "$i"; done
"$PY" experiments/088/check.py
"$PY" experiments/088/report.py
python3 build_index.py
```

From experiments/088 import run, score and audit. Use r = run.read(*run.job(i)) with i from 0 through 47. Twelve whole seeds 88800–88811 repeat across Motion first and Tone first, then both repeat at width 32. Each file pairs Coupled and Blocked. Decision arrays use condition, policy (pm8.inquiry.NAMES), time. pred and future store selected forecasts. cmd and diag cover the first five policies at the 640 opportunities in times. They record signed movements, then predicted separation, actual change, map error and effort. score.trajectories(r) reconstructs resting states, delayed receipts and payoffs.

examples.py calls r, a, x, logs, due, paid = audit.verify(*run.job(i)). It replays both conditions, compares all digests, checks the nonmoving controls against 087 and reconstructs the fits, measurements, timing and choices. logs[0] and logs[1] include all options and intermediate weights. The audit writes matched examples and independent window scores via examples.py. check.py checks summary.json against those scores, independently verifies paired intervals and writes exploratory diagnosis.json. Contrast vectors give mean, 95% limits, number positive, median, minimum and worst seed. Comparisons cover Coupled, Blocked and their difference where applicable. Positive savings mean less error. The free comparison removes movement cost and substitutes resting discomfort on the executed histories.

Optional offline checks with Node and jsdom from the root while 088 is the newest card. The four partitions check the model display and a slider position per selection, 12,288 states in total.

```sh
node experiments/088/verify.cjs
for i in 0 1 2 3; do node experiments/088/verify.cjs "$i"; done
```

## Experiment 089

Run from the project root with Python 3.13.12 and NumPy 2.5.5. Work in a separate copy to preserve the originals. To build `source.npz`, place `618/corpus.txt` and `581/digits.txt` under `../pattern-machine-7/experiments/`. These files supply technical text and quantized handwriting images. The script saves the exact bytes, shuffled pixel sequences, and hashes of the originals. The separate cross-check of experiment 088 requires its job 47 records.

```sh
set -e
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
test -f experiments/089/source.npz || "$PY" experiments/089/source.py
mkdir -p experiments/089/runs
for i in $(seq 0 7); do
  if [ -d experiments/089/records ]; then
    "$PY" experiments/089/archive.py --expand "$i"
  else
    "$PY" experiments/089/run.py "$i"
  fi
done
"$PY" experiments/088/audit.py 47
for i in $(seq 0 7); do
  "$PY" experiments/089/replay.py "$i"
  "$PY" experiments/089/audit.py "$i"
done
"$PY" experiments/089/score.py
"$PY" experiments/089/check.py
"$PY" experiments/089/report.py
python3 build_index.py
```

Use run.py directly for fresh simulations. The snapshot's records/ holds every actual choice, forecast and block digest. archive.py --expand reconstructs the large intermediate bid and gain arrays by replay and verifies their digests and all outputs before writing the full runs. It checks existing files instead of replacing them. Use archive.py --pack DESTINATION from experiments/089 to make those compact records from full runs. Keep the original NumPy and linear algebra environment for bitwise digests. The independent Cholesky audit tolerates rounding of recorded forecasts. The previous worker check uses the included 088 job 47 only.

Jobs 0 and 1 start with text and handwriting, 2 and 3 are isolated text and handwriting. Add 4 for long visits. Each contains 12 slices. From experiments/089 import run, then y,s = run.stream(*run.job(i)) gives the full values and schedule. s columns give first reading, hidden channel, six eligible channels in tie order and random exposure flag. r = run.read(i) includes choice and forecast indexed by slice, tick and policy. The eight forecast rows follow pm8.glimpse.NAMES. Direct follows Random, Replay and Before follow Joint. Before stops before receiving the chosen reading. Bid covers five active policies and gain contains Joint's full signed map. The last tick has no next target. The last block has no further consumer and no additional fit.

replay.py replaces all held-out values before checking identity. audit.py reconstructs all fitted predictions from observations, verifies selections and makes the exploratory two-bank forecasts in tagged*.npy. score.py writes raw.json (both orders, each slice) and summary.json. Metrics use comparison error less Joint error except Cost, which is percent excess relative to Isolated. Vectors give mean, 95% limits, wins above zero, median, minimum and its zero-based slice. check.py independently checks windows, counterfactuals, diagnostic contrasts and resampling, then writes the matched examples, scale contrasts and diagnosis. Node with jsdom is optional for checking the newest report's links and all 9,216 interactive states.

```sh
node experiments/089/verify.cjs
for i in 0 1 2 3; do node experiments/089/verify.cjs "$i"; done
```

## Experiment 090

Use Python 3.13.12 and NumPy 2.5.5 from the project root. In the saved snapshot omit the run.py loop to audit recorded arrays directly. Use a separate copy for a fresh simulation. The input archive is experiments/089/source.npz, the technical text bytes and quantized MNIST pixels documented under 089. No external downloads are needed.

```sh
set -e
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/090/runs
for i in 0 1 2 3; do "$PY" experiments/090/run.py "$i"; done
"$PY" experiments/089/replay.py 0
for i in 0 1 2 3; do
  "$PY" experiments/090/replay.py "$i"
  "$PY" experiments/090/audit.py "$i"
done
"$PY" experiments/090/score.py
"$PY" experiments/090/check.py
"$PY" experiments/090/report.py
python3 build_index.py
```

Jobs 0 and 1 are Linked and Independent at four sites, 2 and 3 the same at twelve. Each job has twelve concurrent schedules, seeds 89000–89011. From experiments/090 import run and use r = run.world(i), z = run.read(i). In r the axes are schedule, block, site, tick and channel. y includes six inputs and two targets. label is the index that could teach and its complement stays hidden. teach contains the four times per block when that answer is revealed. meta records slice, starting tick and channel permutation. Even zero-based sites see text, odd sites see handwriting. In z the recorded decisions, predictions and evidence have axes block, schedule, policy, site then tick and target where applicable. Names follow pm8.assignment.NAMES. Raw arrays retain all choices, predicted values, evidence, assignments, schedules, input and state digests. The earlier 089 replay is a separate regression check and the necessary 089 job 0 is included.

replay.py replaces every unobserved outcome. audit.py independently rebuilds the regressions, issued maps, decisions and updates. It computes exploratory effects*.npy (schedule, block, site, then advice saving, previous write saving, hindsight saving, change of read, change of write) and examples*.json. Event records take the middle qualifying block and site within each schedule and domain, ordered by time then site. score.py writes raw.json and summary.json. check.py independently rebuilds windows, counts, schedules' means, short interventions' aggregates and resampling, writing diagnosis.json. Contrast vectors are mean, lower and upper descriptive 95% limits, positive schedule count, median, minimum and its seed. Planned contrasts contain Linked, Independent and their paired difference. Positive means lower error for Joint, except explicitly named pairs which favor the first named learner. The checks use exact replay on this numerical environment, plus independent reconstruction with rounding tolerance for stored floats.

Optional Node checks with jsdom, from the root while 090 is newest. Each partition checks the displayed state and full 16-tick traces for 1,056 combinations of schedule, source, event and model.

```sh
node experiments/090/verify.cjs
for i in 0 1 2 3; do node experiments/090/verify.cjs "$i"; done
```

## Experiment 091

From the project root with Python 3.13.12 and NumPy 2.5.5. Single-threaded numerical libraries were used. The archive contains runs and derived evidence. To verify existing runs skip only the first loop. Regenerating files replaces them, so use a working copy for independent reproduction.

```sh
set -e
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/091/runs experiments/091/evidence
for i in $(seq 0 31); do "$PY" experiments/091/run.py "$i"; done
for i in $(seq 0 31); do
  "$PY" experiments/091/record.py "$i"
  "$PY" experiments/091/audit.py "$i"
done
"$PY" experiments/091/score.py
for i in 4 5 6 7 12 13 14 15 20 21 22 23 28 29 30 31; do
  "$PY" experiments/091/repair.py "$i"
done
"$PY" experiments/091/check.py
"$PY" experiments/091/report.py
python3 build_index.py
"$PY" experiments/091/verify.py
```

Each job i contains four consecutive seeds beginning at 89100 + 4 × (i mod 4). Bit 4 selects 3 or 12 actors, bit 3 selects Store or Queue as the source, bit 2 selects Stagger or Together. The reader has the opposite dynamics. run.py saves actions, teacher choices, change times, projections and digests of inputs, fits and trajectories under runs/NN.npz. Reconstruct with env = world(i), p = population(env), r = controller(env,p['msg'],p['full'],True) from experiments.091.run via importlib. The last argument hides all post-freeze reader outcomes from subsequent decisions. Digests expect the same numerical environment.

record.py checks the blind replay and 062 reference, then writes evidence/NN.npz. Scores use seed, block of 128 decisions, method. The old and fresh diagnostic series start at 1536. Examples use seed, saved time, optional method, motor or message coordinate. NAMES gives method order. audit.py reconstructs learning and decisions independently. score.py produces summary.json with per-seed values, means and lines. Windows are half open. Before spans 1024–1536, All 1536–4096, Changed 2816–4096, Early 2816–2944 and Late 3456–4096. A_B denotes B's loss minus A's. Contrast arrays contain mean, paired 95% limits, win count, median, minimum and its seed. The schedule contrast subtracts Together savings from Stagger savings.

repair.py is exploratory. For Together it stores the privileged fit, transformations, actions, costs, forecasts and outcomes in evidence. Condition order is Repair, Shift and Identity. check.py independently audits windows, comparisons and resampling and writes diagnosis.json. verify.py compares rounded offline payloads with the arrays. Optional Node checks with jsdom while 091 is newest exercise the notebook links and all 1,280 examples, checking all method rows with rotating motor, metric and highlighted method.

```sh
node experiments/091/verify.cjs
for i in 0 1 2 3 4 5 6 7; do node experiments/091/verify.cjs "$i"; done
```

## Experiment 092

From the project root in a working copy with Python 3.13.12 and NumPy 2.5.5. The loops invoking run.py regenerate the compressed simulation records and can be skipped when present. The second loop uses the independent physical integrator and Cholesky regression checks from 091 and writes the evidence files. Use the same numerical environment for exact digests.

```sh
set -e
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/092/runs experiments/092/evidence
for i in $(seq 0 47); do "$PY" experiments/092/run.py "$i"; done
for i in $(seq 0 47); do "$PY" experiments/092/verify_run.py "$i"; done
"$PY" experiments/092/score.py
"$PY" experiments/092/check.py
mkdir -p experiments/092/repeat/runs experiments/092/repeat/evidence
for i in $(seq 0 47); do "$PY" experiments/092/run.py "$i" --repeat; done
for i in $(seq 0 47); do "$PY" experiments/092/verify_run.py "$i" --repeat; done
"$PY" experiments/092/score.py --repeat
"$PY" experiments/092/check.py --repeat
"$PY" experiments/092/startup.py
"$PY" experiments/092/report.py
python3 build_index.py
"$PY" experiments/092/verify.py
```

Each job has four seeds starting at 89200 + 4 × (i mod 4). The setting is i // 12 in Store 3, Queue 3, Store 12, Queue 12 order. The helper uses its actors' dynamics. The beneficiary uses the opposite dynamics. (i // 4) mod 3 selects Together, Stagger, Local. See PROTOCOL.md for the changes and controls.

runs/NN.npz holds actor commands and digests, helper actions and returned sums, the two helpers' total and reverse fits at issue, the shadow fit after the freeze, beneficiary actions and digests for exact replay. From experiments.092.run via importlib, reconstruct with env,h,p,f,r = simulate(i,True). True hides post-freeze beneficiary outcomes. f contains the helpers' inputs to the beneficiary and their factual levels and predictions. r contains corresponding beneficiary trajectories and matched counterfactuals. Beneficiary method order is Return, Private, Hold, Shift, Sense, Idle. The helper trajectories are Effect, Sense, and idling from the beginning. Its weight arrays use block, paired seed and helper, feature with intercept first, then output. Shadow has one set per seed per frozen block.

evidence/NN.npz gives per-seed 128-step means for cost, effect, helperCost, totalLoss and zero. The last two scores compare forecasts of the sum from the issued fit and from predicting zero. Examples are indexed by seed, saved time, optional method, then channel. summary.json contains raw per-seed means within each window, averages, 32-point trajectories and cumulative action savings over idling after 2816. A_B denotes B loss minus A loss. Each contrast gives mean, lower and upper paired percentile limits, wins, median, worst saving and seed. check.py independently reconstructs windows and resampling. verify.py checks all offline samples against the arrays.

The --repeat option selects only the additional exploratory commands at 32–63 and the separate repeat/ directory. startup.py checks the zero weights, onset of activity, and Private and Idle invariance, then writes startup.json. The controls in the exploratory condition are paired with the main runs on the same seeds.

With Node and jsdom while 092 is newest, check the notebook links, 3,840 examples, all six method rows at each decision and both plotted traces with rotating selected method, motor and metric.

```sh
node experiments/092/verify.cjs
for i in $(seq 0 23); do node experiments/092/verify.cjs "$i"; done
```

## Experiment 093

From the project root with Python 3.13.12 and NumPy 2.5.5. Regeneration replaces files, so work in a copy. Skip the first loop if using the recorded runs. The superseded/ directory retains the original implementation and its runs plus the intermediate blank-update check on job 0. They are excluded from scoring. Keep them for the invariance checks. To recreate them, run the corresponding superseded/run.py script on jobs 0–15. The intermediate superseded/blank/run.py writes into a runs subfolder if re-executed, so use a separate copy with a runs subfolder for that optional reconstruction.

```sh
set -e
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python3
mkdir -p experiments/093/runs
for i in $(seq 0 15); do "$PY" experiments/093/run.py "$i"; done
for i in $(seq 0 15); do "$PY" experiments/093/audit.py "$i"; done
"$PY" experiments/093/score.py
"$PY" experiments/093/check.py
"$PY" experiments/093/diagnose.py
"$PY" experiments/093/report.py
python3 build_index.py
"$PY" experiments/093/verify.py
```

Job i covers four seeds starting with 89300 + 4 × (i mod 4). Settings in i // 4 order are Store 8, Queue 8, Store 32, Queue 32. The recipient uses the other process. world(i) recreates exogenous inputs with RNG [93, seed, count]. simulate(i) reconstructs the full saved record. Use importlib.import_module('experiments.093.run') from the root. NPZ axes start with seed. actor stores all commands by batch, decision, participant and motor, with the recipient last and placeholder zeros during withdrawal. actions gives the actual post-withdrawal recipient commands by local batch, decision, method, motor. Method order is NAMES in run.py. fast and raw are indexed by originating batch. persistent uses the issuance batch. Unavailable values are zero. maps holds the 128 issued maps by method, flattened cue then motor. weights includes the intercept first. times indexes saved decisions from withdrawal. Summary curves average over seeds and 32 decisions. hc is helper cost then idling by batch. Positive A_B contrasts favor A. They contain mean, lower and upper paired percentile limits, positive seed count, median, minimum and seed.

audit.py independently reconstructs physical outcomes, delayed local and slow fits, commands and counterfactuals. check.py verifies the cutoff correction and summaries. diagnose.py is exploratory and uses hidden axes for evaluation only. verify.py compares embedded data with the records. Optional Node checks with jsdom while 093 is newest inspect the notebook, selectors, individual method rows, helper weights and curve points across all examples with rotating motor, method and metric.

```sh
node experiments/093/verify.cjs
for i in 0 1 2 3; do node experiments/093/verify.cjs "$i"; done
```

## Experiment 094

From this directory use Python 3.13, NumPy 2.5.5 and clang++ with C++17. Raw runs are included. To regenerate them in a separate copy run the first section. The source file from 089 is included and checked by SHA-256. No downloads or sibling directories are needed.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/population.cpp -o experiments/094/population.so
# Optional regeneration of all inputs and results
python3 experiments/094/run.py $(seq 0 35)
# Build, exploratory replay, audit, and checks
for script in score replay audit report verify; do
  python3 experiments/094/"$script".py || exit 1
done
python3 build_index.py
# Optional with Node and jsdom while 094 is newest
node experiments/094/verify.cjs
```

Job j takes slice j // 3 and size [8,32,128][j % 3]. The stream generator and settings(k,n) regenerate the exact proposals and fixed contacts. In runs/KK-N.npz, edge and init describe the graph and initial unnormalized codes. Suffix 0/1 on loss, ex and log denotes text or ink first. loss has axes model in NAMES order, origin, individual or ensemble MSE. ex holds unit zero’s forecast and primary message, with a raw reading placeholder for Private. log holds Live’s public coefficients at block start and signed and absolute feedback sums at block end, by block and unit. solo0 and solo1 store the corresponding isolated losses by origin and metric for text and handwriting. Raw per-origin errors include switches. summary.json drops crossings in evaluation. In rotation.json the raw losses have axes slice, starting order, Live/original, Live/rotated, Fixed/original or Fixed/rotated as a four-element axis, then stream. replay.py compiles a temporary copy of the same code with recorded coefficients substituted. The audit needs population.so for the future-invariance check. The snapshot omits compiled binaries.

## Experiment 095

Python 3.13, NumPy 2.5.5 and clang++ with C++17. Run these commands from the root. The recorded runs are included. Regenerate them only in a separate copy.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/ring.cpp -o experiments/095/ring.so
# Optional fresh runs
python3 experiments/095/run.py $(seq 0 59)
# Reproduction, exploratory diagnostic, checks, report
for script in score diagnose audit check report verify; do
  python3 experiments/095/"$script".py || exit 1
done
python3 build_index.py
# Optional with Node and jsdom when 095 is the newest card
node experiments/095/verify.cjs
```

Job j corresponds to seed j // 3, distance [2,4,8][j % 3]. NPZ records in runs/KK-D.npz use suffix 0 for Copy first, 1 for Compose first, 2 for independent endpoints. Rebuild observations with world(k,d,o). The ring is circularly relabeled to put a logged endpoint at site 0. offset specifies the original address. select gives the four composition subsets, signs the polarities and tie the public table defaults. loss holds summed squared errors, code the four-bit output truth tables in low-to-high order (−,−), (−,+), (+,−), (+,+). Axes are method in NAMES order, block and site. Null runs store only Return and Private. t indexes origins, obs stores their readings, y is the next sign at site 0, ex holds its forecast, incoming sign and outgoing sign by method and sample. Ignore the +1 communication placeholders for Private and the outgoing placeholder for Direct. Initial message is +1. A preference is positive when +1 would save squared error. Prehistory is used only in the generator and Direct control. Scoring windows and controls are defined in PROTOCOL.md.

summary.json separates endpoint, nonendpoint and whole-ring MSE and savings. The five metrics on the curve axis are these three MSEs followed by mean absolute correlation and exact fraction. Curve points cover eight blocks. Direction of diff is Return advantage over each alternative. diagnosis.json holds the later factorization analysis. audit.py includes direct bit interventions and independent reconstruction. check.py recomputes statistics. verify.py checks the embedded records. The browser uses local scripts and the data in the HTML only.

## Experiment 096

From the project root, Python 3.13 with NumPy 2.5.5 and clang++ with C++17. The 48 recorded jobs are included. Use a separate working copy when regenerating. Node is optional for the algebra checks and Node with jsdom for offline interactions.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/scatter.cpp -o experiments/096/scatter.so
# Optional fresh runs
python3 experiments/096/run.py $(seq 0 47)
for script in score diagnose audit check report verify; do
  python3 experiments/096/"$script".py || exit 1
done
python3 build_index.py
node experiments/096/algebra.cjs
# When 096 is newest
node experiments/096/verify.cjs
```

Use run.py config(i) to decode runs/II.npz. Job i is slice i // 4, order i % 2 (0 text first) and width 2 or 8 according to (i // 2) % 2. world reconstructs the observations using the hash-checked 089/source.npz. Each loss is summed by method, 64-tick block and site, excluding the last origin of each visit. null holds Orth and Private only. stat logs gain squared, bias, an internal diagnostic and guard counts. eff gives block sums for the six message methods by selected, unused and short source interventions. Last axis covers changes squared at send, arrival, local exposure and forecast, then excess squared error and maximum conservation defect. See pm8/scatter.cpp. t indexes sampled origins, obs their observations, y the next readings and ref the inputs to Bypass. sel stores the controlled delay or a negative sentinel. examples has axes method in NAMES order, origin sample, site (0,6,5), then forecast and a diagnostic scalar. summary.json contains pooled results, paired comparisons and within-visit curves. swap.json holds the separate exploratory map intervention and examples. superseded/ preserves a faulty early exploratory control and should not be used for results. audit.py accepts individual job numbers for parallel replay.

## Experiment 097

Use Python 3.13, NumPy 2.5.5 and clang++ with C++17. Start at the root. Use a separate copy if regenerating the recorded jobs. Node with jsdom is optional.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/history.cpp -o experiments/097/history.so
# Optional regeneration
python3 experiments/097/run.py $(seq 0 23)
for script in score diagnose audit check report verify; do
  python3 experiments/097/"$script".py || exit 1
done
python3 build_index.py
# While 097 is newest
node experiments/097/verify.cjs
```

The history kernel includes the original scatter.cpp for mixing and the Cayley update. run.py reads the hash-checked experiments/089/source.npz. Job i in runs/II.npz uses world i // 2 and order i % 2 (0 text first, 1 handwriting first). VIS and CUT give visit types and zero-based block boundaries. Each block contains 64 origins. loss stores sums of squared prediction errors by method in NAMES order, block, site, excluding the last prediction of each visit. t, x, y, p hold sampled origins, current readings, next readings and method forecasts. Sites are 0, 6, 5. The last two samples per visit maximize and minimize Full minus Adapt squared error at site 0.

pick and stats cover the seven messaging methods. pick stores the reinstated snapshot date (−1 for no choice) and best nonnegative value by method, block, site. stats stores the following per block in order. Half total squared loss including crossings, benefit of the previous block’s choices against taking ordinary updates, best nonnegative whole-snapshot gain, sum of selected estimated gains, sum of isolated site replays, gain of simultaneous replay, number of sites changed and date of the best positive whole snapshot. Replay diagnostics are for Full. Joint also records the whole-network comparison. Every restoration affects only the following block onward. There is no final block restoration in these records.

summary.json holds registered statistics and attribution.json contains the subsequent one-block interventions in protocol order. audit.py accepts individual job numbers for parallel replay in temporary directories. check.py independently compares streams, selected valuation and gradient calculations, predicted and achieved interventions, and paired statistics. verify.py checks embedded records. verify.cjs checks the index and offline interaction states.

## Experiment 098

Python 3.13, NumPy 2.5.5, clang++ with C++17. Run from root. Keep fresh outputs in a separate working copy. Node and jsdom optional for offline interaction checks.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/history.cpp -o experiments/098/history.so
python3 experiments/098/algebra.py
# Optional regeneration of the 48 recorded live and diagnostic histories
python3 experiments/098/run.py $(seq 0 47)
python3 experiments/098/fork.py $(seq 0 47)
for script in score diagnose audit check report verify; do
  python3 experiments/098/"$script".py || exit 1
done
python3 build_index.py
# While 098 is newest
node experiments/098/verify.cjs
```

The same pm8/history.cpp and scatter.cpp as 097 run without modification. Job i maps to seed i // 2, order i % 2 (0 starts with 10, 1 with 01). runs/II.npz holds live losses by NAMES method, block and site with crossing origins excluded. pick, t, x, y, p follow 097. far stores all listener predictions for 11 including the unscored last origin. dates, bank and h are the snapshot blocks, operators (two 9 by 9 maps, gain and bias) and carried state at entry. Last bank item is the current operator. inp contains x, y, z, a, b in the generator. pol holds the two listener polarities. Reconstruct inputs with world(k,o).

forks/II.npz holds the fixed-weight branches. p has axes FORK method and 11 origin. NaNs mark unscored or undefined points, including the last origin and the first 512 for held-only diagnostics. whole stores historical population forecasts. rank is the retrospective least-squares design rank by held block. choice indexes bank by adaptation block, first five FORK methods and site. score stores candidate values by block, archive slot, method and site. pair indexes the supplied-site diagnostic and search holds all its adaptation errors in row-major order. summary.json gives registered estimates. mixture.json stores the later reader diagnostic. audit.py accepts job numbers and replays in temporary directories. check.py verifies selected independent rollouts, explicit costs, regressions, ratings and intervals. verify.py and verify.cjs check the offline record browser.

## Experiment 099

Python 3.13, NumPy 2.5.5 and clang++ with C++17. Run from the project root, preferably in an isolated copy for regeneration. Node with jsdom is optional.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/wait.cpp -o experiments/099/wait.so
python3 experiments/099/algebra.py
# Optional regeneration of 48 live histories and cue diagnostics
python3 experiments/099/run.py $(seq 0 47)
python3 experiments/099/diagnose.py $(seq 0 47)
for script in score diagnose audit check check_cue report verify; do
  python3 experiments/099/"$script".py || exit 1
done
python3 build_index.py
# While 099 is newest
node experiments/099/verify.cjs
```

Job i uses k=i//4, o=i%2 and d=[4,8][(i//2)%2]. world(k,o,d) reproduces the complete inputs, including the two 089 streams. audit.py with job numbers replays those live histories. In runs/II.npz, loss sums squared errors by NAMES method, block and site. wrong counts sign errors at sites 0 and 6. Both exclude crossing origins. flip stores means over eight offsets by FLIP method, block, selected/unused source, extra lag 0…9, and intervention metric (squared prediction change, added loss). Raw blocks have zero placeholders. pick stores chosen snapshot block (−1 if none) and best nonnegative score by SELECT method, block, site. stats stores estimated saving, actual same-block saving, prior choices’ effect in this block and switch count by SELECT method and block. Examples at ticks t show x, y, p at sites 0, 6 and 5, including extremes against Travel at site 0. inputs are Bank features.

cue/II.npy gives the exploratory comparison by method (Probe, Scalar, Adapt, Linear), controlled visit, intervention (reading, map) and metric (live and switched loss on actual, live and switched loss on alternative, interaction). Aggregates are in summary.json and cue.json. check.py and check_cue.py compare against independent calculations. verify.py and verify.cjs validate the embedded numbers and report states.

## Experiment 100

Python 3.13, NumPy 2.5.5 and clang++ with C++17. From the root, preferably in an isolated copy for regeneration. The kernel includes the earlier 096, 097 and 099 sources. The raw stream archive remains in 089. Node and jsdom are optional.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/fold.cpp -o experiments/100/fold.so
python3 experiments/100/algebra.py
# Optional regeneration
python3 experiments/100/run.py $(seq 0 47)
for script in score visits audit check report verify; do
  python3 experiments/100/"$script".py || exit 1
done
python3 build_index.py
# While 100 is newest
node experiments/100/verify.cjs
```

Jobs i have k=i//4, o=i%2 and d=[4,8][(i//2)%2]. Reconstruct full stream and polarities with world(k,o,d). audit.py accepts optional job numbers for replay in temporary directories. check.py independently calculates selected updates and full interventions using NumPy and compares against the 099 kernel. runs/II.npz stores block losses and sign errors as in 099 in the current NAMES order, plus the 40 examples t,x,y,p per run at sites 0,6,5. At the intervention origins u, source is the actual x,y,c triple, observed the next reading, local the current private reading and pol the two polarities. table axes are method, origin and x,y,c in lexicographic order with −1 first. ledger axes are origin, changed input x/y/c and normalized loss in folds, all exposure, remaining memory and final listener exposure (subset of all exposure). summary.json holds planned comparisons and visits.json the exploratory breakdown. The offline browser embeds every sixteenth set of eight interventions plus all 40 live examples per run.

## Experiment 101

Python 3.13, NumPy 2.5.5 and clang++ with C++17. Run from root, preferably on an isolated copy. Node with jsdom is optional.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/contact.cpp -o experiments/101/contact.so
python3 experiments/101/algebra.py
# Optional regeneration
python3 experiments/101/run.py $(seq 0 23)
for script in score flow audit check report verify; do
  python3 experiments/101/"$script".py || exit 1
done
python3 build_index.py
# While 101 is newest
node experiments/101/verify.cjs
```

Job i has world i//2 and n=[16,48][i%2]. world(i) reproduces the observations, matrices, candidate schedule, informed routes, comparison permutations and initial contacts. runs/II.npz stores loss and wrong (block sums in NAMES order, block, site) including crossings. Subtract cross and miss at the last origin per visit for performance scores. t,x,y,p record examples at sites 2,1,6. ports gives signed connections during each block for all models except Private. Entry r goes to site 2r+1 from 2(abs(entry)−1). action stores paired relative signs in schedule order for the first four models. Zero means no change. stats covers the first six methods by block with columns for full-block offers better than unchanged signs, how many fail against best incumbent signs, estimated saving over best signs for accepted pairs, accepted count, then realized whole-network squared error saving from the preceding block's choices (Exchange only). Locked logs only during search and Random logs counts. muted and prev are per-site sums for Exchange after muting replaceable inputs or restoring prior wiring for one block, including crossing targets. prev is zero when there was no change.

summary.json holds planned comparisons. flow.json contains the exploratory accounting of correct offers, accepted correct offers, other offers while incorrect, accepted others, correctly connected encounters, dropped correct connections, eligible new correct contacts and those lasting 32 blocks. audit.py accepts optional job numbers. check.py compares rollouts and learning against an independent NumPy calculation. verify.py and verify.cjs check the offline report.

## Experiment 102

Python 3.13, NumPy 2.5.5 and clang++ with C++17. Run from root, preferably on an isolated copy. Node with jsdom is optional.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/potential.cpp -o experiments/102/potential.so
python3 experiments/102/algebra.py
# Optional regeneration
python3 experiments/102/run.py $(seq 0 23)
for script in score audit check report verify; do
  python3 experiments/102/"$script".py || exit 1
done
python3 build_index.py
# While 102 is newest
node experiments/102/verify.cjs
```

Job i uses world i//2 and n=[16,48][i%2]. The 101 generator uses fresh controlled seeds starting at 93000 here. The same 089 text and ink slices recur. In runs/II.npz, loss and wrong are live block sums by NAMES, block and site with each crossing origin already removed. t,x,y,p give matched examples at sites 2,1,6. ports holds signed one-based incoming sources for the first eight methods as in 101. bids indexes the first three methods, block and paired offer in schedule order. Its five fields give two relative signs, immediate net saving, agreement bonus and magnitude bonus. counts gives the population sizes for neither, Now only, Agree only and both. cases gives sampled class, zero-based block and offer. pair holds recipient indices r at sites 2r+1. fork gives summed squared errors by case, branch (learning keep, learning trade, frozen keep, frozen trade), subsequent block and site. probe stores the current reading, next target and four forecasts immediately after the first relay at tick offsets 0,63,64,511,1536,2047.

summary.json contains world-level comparisons and uncertainty. audit.py replays jobs and accepts optional job numbers. check.py checks selected trajectories and formulas independently. verify.py and verify.cjs compare the display with stored data and exercise offline controls.

## Experiment 103

Python 3.13, NumPy 2.5.5 and clang++ with C++17. Run from root, preferably on an isolated copy. Node with jsdom is optional.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/timing.cpp -o experiments/103/timing.so
python3 experiments/103/algebra.py
python3 experiments/103/generator.py
# Optional regeneration
python3 experiments/103/run.py $(seq 0 35)
for script in score audit check arrest report verify; do
  python3 experiments/103/"$script".py || exit 1
done
python3 build_index.py
# While 103 is newest
node experiments/103/verify.cjs
```

Job i has world i//3 and n=[16,48,80][i%3]. Controlled seeds start at 94000, nested across ring sizes by 16-site section. The far endpoint is the next multiple of 16, modulo ring size. generator.py checks the signed targets against the corresponding actual positions and noise draws. The initial misplaced generator and 36 unscored outputs are retained outside the numbered experiments in experiments/103-unscored-generator. Do not include them in analysis. See the protocol correction. The 089 ink slice repeats as necessary to fill 4096 ticks of the larger populations.

runs/II.npz stores fire for six schedules (NAMES order excluding Private, time packed along axis 1, site), first deadlines and permuted schedule IDs. Unpack via np.unpackbits(record['fire'],axis=1). loss and wrong hold per-method block sums by site excluding each crossing origin. access records eligible path counts summed over 16-site groups per method and block for farthest source, second source, cue, all three and short task. The same first d+2 and last one origin exclusions apply to each controlled visit for access. t,x,y,p hold example origins, readings, targets and forecasts at 0,6,14. The examples include the greatest disadvantage and advantage against Permute at site 0.

summary.json holds paired summaries. audit.py can take individual job numbers. check.py tests an independent NumPy implementation, path recursion, Global vs the original Fold, and paired intervals. arrest.py records the exploratory phase analysis in arrest.json. verify.py checks the embedded numbers. verify.cjs checks the UI and accepts an optional existing directory for SVG export.

## Experiment 104

Python 3.13, NumPy 2.5.5 and clang++ with C++17. Run from root, preferably on an isolated copy. Node with jsdom is optional.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/lesson.cpp -o experiments/104/lesson.so
python3 experiments/104/algebra.py
python3 experiments/104/generator.py
# Optional regeneration
python3 experiments/104/run.py $(seq 0 35)
for script in score audit check diagnostic report verify; do
  python3 experiments/104/"$script".py || exit 1
done
python3 build_index.py
# While 104 is newest
node experiments/104/verify.cjs
```

Job i uses world i//3 and n=[16,48,80][i%3]. The 103 generator now starts at 95000. Group r's far target is at the next multiple of 16 on the ring. The 089 text and ink slices recur. The 48 and 80-site ink visits repeat pixels.

runs/II.npz stores loss and wrong as sums by method, block and site with crossing origins zeroed. t,x,y,p are matched examples at sites 0,6,14 including extremes of Span vs Late at site 0. first contains the initial deadlines and plane the fixed comparison normals. Unpack Pulse dates via np.unpackbits(record['fire'],axis=0). stats indexes the first six models and blocks of physical time. Columns are matched late pairs, their squared prediction error, squared zero error, number missing at update, number capped, packets arriving, all pairs received, releases, timely uses and one unused column. Late has zero substituted while waiting and applies the delayed gradient only locally. diag indexes unprojected, Span, RandomPlane, Input and Public, then the last 32 blocks of each controlled visit in order, projecting site and three squared norms (request, immediate gradients, previous-site gradients due to this site). Divide pooled projected residuals by the pooled unprojected norm within visit before averaging visits. The diagnostic uses ordinary least squares on Global. Actual live learners use regularized packet fits. summary.json holds statistics, full paired differences and intervals.

audit.py takes optional job numbers. check.py reconstructs packet delivery, delayed gradients and local predictions in NumPy. diagnostic.py independently verifies selected synchronous projections, Global and the primary intervals. verify.py and verify.cjs check the report. Pass an existing directory to verify.cjs for SVG export.

## Experiment 105

Python 3.13, NumPy 2.5.5, clang++ with C++17. Run at repository root on a copy. Node with jsdom is optional.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 experiments/105/build.py
python3 experiments/105/algebra.py
python3 experiments/105/generator.py
# Optional regeneration of corrected records
python3 experiments/105/run.py $(seq 0 23)
for script in score audit check report verify; do
  python3 experiments/105/"$script".py || exit 1
done
python3 build_index.py
# While 105 is newest
node experiments/105/verify.cjs
```

build.py instruments temporary copies of the earlier learner and compiles pm8/query.cpp. Job i runs seed 96000+i//2 at [16,80][i%2] sites. See PROTOCOL.md for the correction to snapshot timing. Invalid probes in experiments/105-before-guard are excluded from the results and snapshot. When available, check.py compares the original live trajectory summaries.

runs/II.npz records Input, Pulse, Mute, Global and Linear in order. fire holds local releases packed on axis 0, first the initial deadlines. loss and wrong sum by method, block and site, omitting crossing origins. t,x,y,p show live forecasts at 0,6,14 including extremes of Input vs Global at 0. origin indexes 480 dates. label gives x,y,c, actual outcome, short source, actual short outcome and two polarities by date and group. cases indexes method, date, group, scenario and field. Scenarios are recovery, recovery with sources swapped, selector control, selector with sources swapped, source control, source with cue reversed and short control. Fields give the masked forecast followed by slope and forecasts at +1 and −1 per candidate. Unused fields are zero. Short decisions use only the gradient. See summary.json for paired scores. audit.py accepts optional job numbers. verify.py checks the embedded records. verify.cjs takes an optional directory for SVG export.

## Experiment 106

At root on a copy with Python 3.13, NumPy 2.5.5 and clang++ with C++17. precheck.py uses the 105 library built from source. The last command uses Node and jsdom.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 experiments/105/build.py
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/duration.cpp -o experiments/106/duration.so
for script in algebra generator precheck; do
  python3 experiments/106/"$script".py || exit 1
done
# Optional regeneration
seq 0 23 | xargs -P 4 -n 1 python3 experiments/106/run.py
for script in score audit check decompose report verify; do
  python3 experiments/106/"$script".py || exit 1
done
python3 build_index.py
# While 106 is newest
node experiments/106/verify.cjs
```

jobs i=0…23 each run eight histories for seed 97000+i//2, at [32,64][i%2] sites. audit.py accepts optional job numbers. runs/II.npz holds fire, first, loss and wrong as in 105, and 45 live samples of t,x,y,p at sites 0,6,14,16. Method order is Learn, Frozen, Delay, Bank, Input, Joint, Global and Linear. spec rows contain forecast tick b, group r, source distance d, cue wait w and index into times for the pre-observation snapshot. label records x,y,c, realized target and polarity. cases indexes method and spec row, with eight forecasts for sign triples from −−− through +++ in binary order, then eight after restoring initial cells for Learn and Joint. The final two entries are action derivatives for simultaneous choices. Unused entries are zero. maps indexes Learn or Joint, 480 forecast ticks, group and site within section. The final 24 entries are twelve cosine/sine pairs at the section's snapshot.

summary.json keys use d/w or w and the window. In loss gain, positive means Learn saves error against the indexed alternative. I gain reverses this direction because positive I is desirable. The joint fields compare Joint with Global. drop gives the decrease in I on restoring initial angles. cue and rest store early impulse energy for initial, Learn and Joint, then changes from initial in that order for the two learners. diagnosis.json is the post-scoring decomposition from decompose.py. verify.cjs accepts an optional directory for SVG exports.

## Experiment 107

Run from the project root on a copy with Python 3.13, NumPy 2.5.5 and clang++ with C++17. The last line uses Node and jsdom.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 experiments/105/build.py
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/boundary.cpp -o experiments/107/boundary.so
python3 experiments/107/algebra.py
python3 experiments/107/precheck.py
# Optional regeneration
seq 0 23 | xargs -P 3 -n 1 python3 experiments/107/run.py
for script in score audit check decompose report verify; do
  python3 experiments/107/"$script".py || exit 1
done
python3 build_index.py
# While 107 is newest
node experiments/107/verify.cjs
```

Job i runs world pair i//2 at [16,80][i%2] sites. audit.py accepts optional job numbers. Run archives contain the two histories in L,D order. first records initial deadlines, fire is packed along time separately for each network. liveLoss and liveWrong sum per block and site with crossing origins excluded. live records matched time indices for livex, livey and livep at 0,6,14. snap records the three pre-observation checkpoints as in 105. F holds four rows by 40 response columns (depth then extra lag). rotation indexes visit, Private or Relay, site and the four singular values plus largest transformation error. repro gives maximum description discrepancy then forecast discrepancies ordered by Private or Relay, fitted or exact change of basis, Near or Far. mat and spec index visit and the four conversions Private, Relay, Scramble, Paired then sender, storing transformations and their cross-product spectra.

stream includes all frozen readings and the final target. pred indexes visit, layout, method, forecast tick, section index and site 0 or 6 within section. Note that source group r feeds listener (r+1) modulo group count. cuep samples site 14. loss and wrong are population sums by 64-tick block. slopes index visit, layout, method, decision time, source section, candidate. label records x,y,c, realized listener sign and polarity. See PROTOCOL.md for matched controls and timing. score.py saves summary.json. decompose.py records the post-scoring breakdown in diagnosis.json. verify.cjs takes an optional directory for SVG export.

## Experiment 108

Run from the project root on a copy with Python 3.13, NumPy 2.5.5 and clang++ with C++17. The last line uses Node and jsdom.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 experiments/105/build.py
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/tower.cpp -o experiments/108/tower.so
python3 experiments/108/algebra.py
python3 experiments/108/precheck.py
# Optional regeneration
seq 0 23 | xargs -P 3 -n 1 python3 experiments/108/run.py
for script in score audit check twins report verify; do
  python3 experiments/108/"$script".py || exit 1
done
python3 build_index.py
# While 108 is newest
node experiments/108/verify.cjs
```

Job i runs world pair i//2 at [16,80][i%2] sites. audit.py accepts optional job numbers. Each job saves each model's history in Use, Both, Own, Remove, Frozen, One, Delay, Flat order. loss and wrong sum the sensor errors by block and site excluding five crossing origins, including the final synthetic label among exclusions. stats holds count, incoming power sum, counterfactual power sum, change power sum, squared diagonal sum, gain times diagonal sum, actual and counterfactual error sums and sent power sum by block and upper level. altloss and altwrong sum errors in replay blocks named in cuts by intervention and group (far, short and all), after averaging over group members. Ignore cuts for absent levels. snap0 through snap7 capture state after the block counts in marks, ordered by level then site. The columns are two 9 by 9 maps, four gains, four biases and the two last emissions of nine values each. t indexes readings x, targets y and model predictions p at sites 0,6,14. cutp is the paired prediction for the final 20 selections in t for each mute location.

score.py writes summary.json and check.py includes a second primary estimator. audit.py replays all histories. twins.py recomputes the exploratory diagnosis.json and saves two-copy trajectories (world, middle tick, copy, first four methods, middle site, port). verify.py checks the embedded arrays and exploratory measures. Pass a directory to verify.cjs for optional SVG export.

## Experiment 109

Run from the project root on a copy with Python 3.13, NumPy 2.5.5 and clang++ with C++17. The last line uses Node and jsdom.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/tower.cpp -o experiments/108/tower.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/grow.cpp -o experiments/109/grow.so
python3 experiments/109/algebra.py
python3 experiments/109/precheck.py
# Optional regeneration
seq 0 23 | xargs -P 3 -n 1 python3 experiments/109/run.py
for script in score audit check report verify; do
  python3 experiments/109/"$script".py || exit 1
done
python3 build_index.py
# While 109 is newest
node experiments/109/verify.cjs
```

Job i runs world pair i//2 at [16,80][i%2] sites. audit.py accepts optional job numbers. Each run records the 960 common blocks in prefixloss and prefixwrong, then seven continuations in Joint, Shuffled, Local, Random, Neutral, Delay, Dense order. loss and wrong are post-insertion sums per block and site excluding crossing origins. altloss and altwrong correspond to the replay blocks in cuts, with Delay repeated as a placeholder for the absent intervention. energy gives mean squared spare outputs. seedstate stores Delay before proposal learning and before insertion. snap0 through snap6 index post-insertion block counts in marks and use 108's state format. A records candidate directions before each proposal block and at insertion. parts contains the local score contributions by block and method before updating. estimate contains them on the first new block. first holds every forecast in that block. t indexes readings x, targets y and predictions p at sites 0,6,14. muted stores the last six examples under intervention.

Use the 108 build above for reference checks. The 109 wrapper includes tower.cpp directly. The direction learner uses local scores and gradients only. The Python driver also saves all candidates and replays for analysis. verify.py checks embedded data and verify.cjs accepts an optional directory for SVG export.

## Experiment 110

Run from the project root on a copy with Python 3.13, NumPy 2.5.5 and clang++ with C++17. The last line uses Node and jsdom.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 experiments/105/build.py
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/loop.cpp -o experiments/110/loop.so
python3 experiments/110/algebra.py
python3 experiments/110/precheck.py
# Optional regeneration
seq 0 23 | xargs -P 3 -n 1 python3 experiments/110/run.py
for script in score audit check decompose report verify; do
  python3 experiments/110/"$script".py || exit 1
done
python3 build_index.py
# While 110 is newest
node experiments/110/verify.cjs
```

Job i runs world pair i//2 at [16,80][i%2] sites. audit.py accepts optional job numbers. The portable notebook includes 16-site runs. Unpack pm8-110-80sites.zip beside it into the same parent directory to add the 80-site runs, or regenerate all 24 from the included source. Keep the unmodified companion data for exact replay. The compiled libraries can be rebuilt with the commands above. check.py --quick verifies primary scores and actions without redoing the original 105 training comparison.

All jobs record the five histories in Fixed, Varied, Replay, Explore, Passive order. snap is the six pre-update checkpoints. loss and wrong sum errors per block averaged over listeners, short sites and all sites, in that order. targetLoss and targetWrong charge an eligible consequence to the command's block. t, x, p, y record live examples at 0, 6 and 14. action stores executed address and sign for the first four histories on eligible origins, slopes stores the two private derivatives on Fixed, Varied and Explore. run.world, run.plan and run.restore deterministically reconstruct the natural and executed histories. source and cue contain the independent probe slopes (two sources and one cue). listener stores every common forecast at the distant sites, commonLoss and commonWrong give listener, short and population errors in the same column order as loss. score.py writes paired estimates. decompose.py writes the later diagnostic analysis. Pass a directory to verify.cjs for optional SVG export.

## Experiment 111

Run from the project root on a copy with Python 3.13, NumPy 2.5.5 and clang++ with C++17. The last line uses Node and jsdom.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 experiments/105/build.py
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/regulate.cpp -o experiments/111/regulate.so
python3 experiments/111/algebra.py
python3 experiments/111/precheck.py
# Optional regeneration
seq 0 23 | xargs -P 3 -n 1 python3 experiments/111/run.py
for script in score audit check report verify; do
  python3 experiments/111/"$script".py || exit 1
done
python3 build_index.py
# While 111 is newest
node experiments/111/verify.cjs
```

Job i runs world pair i//2 at [16,80][i%2] sites. audit.py accepts optional job numbers. The portable notebook includes 16-site runs. Unpack pm8-111-80sites.zip beside it into the same parent directory to add the 80-site runs, or regenerate all 24 from the included source. Keep the unmodified companion data for exact replay. The compiled libraries can be rebuilt with the commands above. check.py --quick verifies primary scores and actions without redoing the original 105 training comparison.

All jobs record six histories in Graded, Visit, Block, Random, Fixed, Passive order. snap is the six pre-update checkpoints. loss and wrong sum block errors averaged over listeners, short sites and all sites, in that order. targetLoss and targetWrong charge an eligible consequence to the command's block. t, x, p, y record live examples at 0, 6 and 14. action stores executed address and sign for the first five histories on eligible origins, strength stores the unbounded absolute request and rev indicates reversal. run.world, run.plan and run.restore deterministically reconstruct the natural and executed histories. source and cue contain independent probe slopes (two sources and one cue). listener stores every common forecast at the distant sites, commonLoss and commonWrong give listener, short and population errors in the same order as loss. score.py writes paired estimates. check.py --worlds followed by job numbers runs the 105 comparison in parts. Pass a directory to verify.cjs for optional SVG export.

## Experiment 112

From the project root, use Python 3.13, NumPy 2.5.5 and clang++ with C++17. Node with jsdom verifies the offline controls. The 112 archive contains all raw jobs at both sizes.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 experiments/105/build.py
python3 experiments/112/build.py
python3 experiments/112/precheck.py
# Optional regeneration
seq 0 23 | xargs -P 3 -n 1 python3 experiments/112/run.py
python3 experiments/112/audit.py
python3 experiments/112/score.py
python3 experiments/112/check.py --deep 0 1
python3 experiments/112/check.py
python3 experiments/112/survival.py
python3 experiments/112/report.py
python3 build_index.py
python3 experiments/112/verify.py
# While 112 is newest
node experiments/112/verify.cjs
```

Job i uses world i//2 and [16,64][i%2] sites. audit.py accepts job numbers. build.py compiles the Global path from query.cpp with private derivatives and final state exposed. The raw files use NAMES order in run.py. state contains six visit boundaries, at is sensor ID per site per meeting. vote and flags contain the placement score and accepted moves by proposed pair. Imposed or offline movements have no computed vote. loss and bad sum squared errors and sign mistakes over sites and ticks per block, omitting each visit's last forecast. examples holds issued forecasts on physical sensors 0 through 3 at meeting offsets 0, 63, 64 and 510. Recreate targets and partners with run.world. summary.json has per-world and paired estimates. survival.json holds the later exploratory counts and intervals. verify.cjs optionally accepts an SVG export directory.

## Experiment 113

From the project root, use Python 3.13, NumPy 2.5.5 and clang++ with C++17. Node with jsdom verifies the offline controls. The 113 archive contains all raw jobs at both sizes.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 experiments/105/build.py
python3 experiments/112/build.py
python3 experiments/113/build.py
python3 experiments/113/algebra.py
python3 experiments/113/precheck.py
# Optional regeneration
seq 0 23 | xargs -P 3 -n 1 python3 experiments/113/run.py
python3 experiments/113/audit.py
python3 experiments/113/score.py
python3 experiments/113/check.py --deep 0 1
python3 experiments/113/check.py
python3 experiments/113/survival.py
python3 experiments/113/check_bonds.py
python3 experiments/113/report.py
python3 build_index.py
python3 experiments/113/verify.py
# While 113 is newest
node experiments/113/verify.cjs
```

Job i uses world i//2 and [16,64][i%2] sites. audit.py accepts job numbers. build.py compiles the Global path from query.cpp with a second detached reverse sweep and final state exposed. The raw files use NAMES order in run.py. state contains six visit boundaries, at is sensor ID per site per meeting. vote and flags contain the placement score and accepted moves by proposed pair. Rank sorts its own error votes. Moves and imposed changes have no vote. loss and bad sum squared errors and sign mistakes over sites and ticks per block, omitting each visit's last forecast. examples holds issued forecasts on physical sensors 0 through 3 at meeting offsets 0, 63, 64 and 510. Recreate targets and partners with run.world. summary.json has per-world and paired estimates. pre contains the 8 selected initial states on each of the Outcome and Error trajectories. probes records the exchange calculations in KEYS order. survival.json contains bond durations, release and paired estimates plus the finite exchange diagnostics. verify.cjs optionally accepts an SVG export directory.

## Experiment 114

Reproduce from the project root on a copy, with clang++, Python 3.13, NumPy 2.5.5, and Node with jsdom for the last line. The portable notebook includes all 8- and 32-sensor runs. Unpack pm8-114-128sites.zip to the same parent directory for the largest runs, or regenerate from the provided source.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/delegate.cpp -o experiments/114/delegate.so
python3 experiments/114/precheck.py
# Optional regeneration
seq 0 35 | xargs -P 3 -n 1 python3 experiments/114/run.py
python3 experiments/114/audit.py
python3 experiments/114/score.py
python3 experiments/114/check.py
python3 experiments/114/oracle.py
python3 experiments/114/report.py
python3 build_index.py
python3 experiments/114/verify.py
# While 114 is newest
node experiments/114/verify.cjs
```

Job i is world i//3 at [8,32,128][i%3] sensors. audit.py can replay individual job numbers. The raw array order follows NAMES. maps are parameters before each block and after the final update, one row per prediction with two weights, bias and angle. The last two rows predict root inputs and do not rotate. levels sums internal squared errors per block and depth, including crossing targets. identity stores the worst discrepancy divided by one plus sensory squared error. loss and top are sums across scored ticks and coordinates per block. The top field is meaningful only on the controlled visits. alignment measures mean squared overlap of the two top directions with the true directions there. time and examples hold the selected forecasts. Fields with prefix cut omit the two cross terms of the top predictor in a diagnostic copy. Tree-specific fields cover the first eight methods. Recreate input and targets with run.world. summary.json holds paired estimates. oracle.json is the separate post-scoring calculation.

## Experiment 115

From the project root on a copy. Use clang++, Python 3.13, NumPy 2.5.5 and Node with jsdom. The small and middle scale records are included in the 115 snapshot. Extract pm8-115-128sites.zip to its same parent for the 12 large jobs or regenerate from source.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/complement.cpp -o experiments/115/complement.so
python3 experiments/115/precheck.py
# Optional regeneration
seq 0 35 | xargs -P 3 -n 1 python3 experiments/115/run.py
python3 experiments/115/audit.py
python3 experiments/115/score.py
python3 experiments/115/check.py
python3 experiments/115/report.py
python3 build_index.py
python3 experiments/115/verify.py
# While 115 is newest
node experiments/115/verify.cjs
```

The job numbering and arrays follow 114, with the 115 order given by run.NAMES and run.VISITS. The last two columns of maps are now the input and target angles. Alignment refers to the output direction. The new source array tracks overlap of the input directions. Each overlap is the mean across halves of a squared inner product and only meaningful for controlled visits. Lag matrices are reconstructed by deterministic replay. Precheck verifies both sides of the singular directions, cuts and forecasts are checked independently in check.py. See DESIGN.md for the argument and its boundary.

## Experiment 116

From the project root on a copy. Use clang++, Python 3.13, NumPy 2.5.5 and Node with jsdom. The small and middle scale records are included in the 116 snapshot. Extract pm8-116-128sites.zip to its same parent for the 12 large jobs or regenerate from source.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/exterior.cpp -o experiments/116/exterior.so
python3 experiments/116/precheck.py
# Optional regeneration
seq 0 35 | xargs -P 2 -n 1 python3 experiments/116/run.py
python3 experiments/116/audit.py
python3 experiments/116/score.py
python3 experiments/116/check.py
python3 experiments/116/factor.py
python3 experiments/116/report.py
python3 build_index.py
python3 experiments/116/verify.py
# While 116 is newest
node experiments/116/verify.cjs
```

Use the same job numbering and score arrays as 115 with 116's run.NAMES and run.VISITS. Every 16th predictor state is kept in maps, including the last, and samplemaps records the parameters at the selected examples. Loss arrays are still at the 32-origin resolution. Recreate the signs with key 40 and all intermediate states with run.tree. The extra reuse entries in summary.json contain differences from Reuse, diff entries are relative to Random. See DESIGN.md for the measurement calculation and EXPLANATION.md for the separate post-trial argument checked by factor.py.

## Experiment 117

From the project root on a copy. Use clang++, Python 3.13, NumPy 2.5.5 and Node with jsdom. The small and middle scale records are included in the 117 snapshot. Extract pm8-117-128sites.zip to its same parent for the 12 large jobs or regenerate from source.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/exterior.cpp -o experiments/116/exterior.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/exchange.cpp -o experiments/117/exchange.so
python3 experiments/117/precheck.py
# Optional regeneration
seq 0 35 | xargs -P 3 -n 1 python3 experiments/117/run.py
python3 experiments/117/audit.py
python3 experiments/117/score.py
python3 experiments/117/check.py
python3 experiments/117/impulse.py
python3 experiments/117/report.py
python3 build_index.py
python3 experiments/117/verify.py
# While 117 is newest
node experiments/117/verify.cjs
```

Use the 116 job numbering with 117's run.NAMES and run.VISITS. For each method axes stores sums of squared errors in each true target direction per 32 origins. Ignore these projections on raw visits. An erase prefix indicates a copy with all state emptied on this tick. A cut prefix removes root cross terms. The maps and samplemaps arrays track the state at 512-origin boundaries and the start of each sampled 32-origin block, respectively. Columns are two forecast coefficients, bias, input angle, target angle, time angle and incoming memory. energy records accumulated squares of inputs and outputs at each time rotation. summary.json differences are relative to Learn. impulse.json contains the post-trial frozen responses. precheck uses the previous experiment for the bypass comparison.

## Experiment 118

From the project root on a copy. Use clang++, Python 3.13, NumPy 2.5.5 and Node with jsdom. The snapshot includes 8-sensor records. Unpack pm8-118-runs-1.zip and pm8-118-runs-2.zip to the same parent directory for 32- and 128-sensor records, or regenerate from source.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/exterior.cpp -o experiments/116/exterior.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/receive.cpp -o experiments/118/receive.so
python3 experiments/118/precheck.py
# Optional regeneration
seq 0 35 | xargs -P 3 -n 1 python3 experiments/118/run.py
python3 experiments/118/audit.py
python3 experiments/118/score.py
python3 experiments/118/check.py
python3 experiments/118/overlap.py
python3 experiments/118/report.py
python3 build_index.py
python3 experiments/118/verify.py
# While 118 is newest
node experiments/118/verify.cjs
```

Use the 116 job numbering with 118's run.NAMES and run.VISITS. For each method axes stores sums of squared errors in each true target direction per 32 origins. Ignore these projections on raw visits. An erase prefix indicates a copy with all state emptied on this tick. A cut prefix removes root cross terms. The maps and samplemaps arrays track the state at 512-origin boundaries and the start of each sampled 32-origin block, respectively. Columns are two current coefficients, bias, input and target angles, two memory coefficients, r, two private traces, the exterior trace and two derivative traces. The penultimate row carries common root state. summary.json differences are relative to Receive. overlap.json contains exploratory spatial and temporal diagnostics. precheck uses 116 for the bypass comparison.

## Experiment 119

From the project root on a copy. Use clang++, Python 3.13, NumPy 2.5.5 and Node with jsdom. The snapshot includes 8- and 32-sensor records. Unpack pm8-119-128sites.zip to the same parent directory for 128-sensor records, or regenerate from source.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/receive.cpp -o experiments/118/receive.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/share.cpp -o experiments/119/share.so
python3 experiments/119/precheck.py
# Optional regeneration
seq 0 35 | xargs -P 3 -n 1 python3 experiments/119/run.py
seq 0 35 | xargs -P 3 -n 1 python3 experiments/119/audit.py
python3 experiments/119/score.py
python3 experiments/119/check.py
python3 experiments/119/turnover.py
python3 experiments/119/report.py
python3 build_index.py
python3 experiments/119/verify.py
# While 119 is newest
node experiments/119/verify.cjs
```

Use the 116 job numbering with 119's run.NAMES and run.VISITS. For each method axes stores sums of squared errors in each true target direction per 32 origins. Ignore these projections on raw visits. A cut prefix removes the root cross terms. For each tree method, links and maps record the input slot addresses and parameters at 512-tick boundaries. The first n link entries give physical indices and n+i is the output of unit i. The last two entries are unused. Parameter columns are two current weights, bias, two angles, two lag weights and padding. samplemaps gives the state at the start of each sampled 32-origin block. tests gives the three competing losses for each half-window and meeting in Share, Echo and Clear. summary.json differences use Share as reference. turnover.json describes the post-trial analysis. precheck uses the 118 binary for equivalence.

## Experiment 120

From the project root on a copy. Use clang++, Python 3.13, NumPy 2.5.5 and Node with jsdom. The snapshot includes 8- and 32-sensor records. Unpack pm8-120-128sites.zip to the same parent directory for 128-sensor records, or regenerate from source.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/share.cpp -o experiments/119/share.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/plane.cpp -o experiments/120/plane.so
python3 experiments/120/precheck.py
# Optional regeneration
seq 0 35 | xargs -P 3 -n 1 python3 experiments/120/run.py
seq 0 35 | xargs -P 3 -n 1 python3 experiments/120/audit.py
python3 experiments/120/score.py
python3 experiments/120/check.py
python3 experiments/120/zero.py
python3 experiments/120/report.py
python3 build_index.py
python3 experiments/120/verify.py
# While 120 is newest
node experiments/120/verify.cjs
```

Use the 116 job numbering with 120's run.NAMES and run.VISITS. For each method axes stores sums of squared errors in each true target direction per 32 origins. Ignore these projections on raw visits. A cut prefix removes the top forecast. For the first six models sampleT stores A, B and D at each sampled tick. sampleW and memory store the forecast coefficients and incoming memory at the start of each sampled 32-tick block. motion is [method, interval, level, frame block, measure] where measures are squared basis and projector changes. boundary holds Align's live, rotated and compensated predictions every 512 ticks. summary.json savings are relative to Align. zero.json contains the post-trial decomposition against zero. 119's library supplies the One control. The excluded first launch is documented in TRIALS.md. Do not include unscored/ in results.

## Experiment 121

From the project root on a copy. Use clang++, Python 3.13, NumPy 2.5.5 and Node with jsdom. The snapshot includes 8- and 32-sensor records. Unpack pm8-121-128sites.zip to the same parent directory for 128-sensor records, or regenerate from source.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/share.cpp -o experiments/119/share.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/plane.cpp -o experiments/120/plane.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/express.cpp -o experiments/121/express.so
python3 experiments/121/precheck.py
# Optional regeneration
seq 0 35 | xargs -P 3 -n 1 python3 experiments/121/run.py
seq 0 35 | xargs -P 3 -n 1 python3 experiments/121/audit.py
python3 experiments/121/score.py
python3 experiments/121/check.py
python3 experiments/121/report.py
python3 build_index.py
python3 experiments/121/verify.py
# While 121 is newest
node experiments/121/verify.cjs
```

Use the 116 job numbering with 121's run.NAMES and run.VISITS. For each method axes stores sums of squared errors in each true target direction per 32 origins. Ignore these projections on raw visits. The six tree readouts share an identical 120 trajectory. products stores block sums of forecast times target and squared forecast by site before scaling. crossing contains single-origin boundary terms. gains gives [block, method, site]. levels is the charged squared error including crossings. The two scalar controls and Zero appear in examples, loss and axes alongside the six tree methods. Frame and weight samples follow 120 without a leading method index.

## Experiment 122

From the project root on a copy. Use clang++, Python 3.13, NumPy 2.5.5 and Node with jsdom. The snapshot includes 8- and 32-sensor records. Unpack pm8-122-128sites.zip to the same parent directory for 128-sensor records, or regenerate from source.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/share.cpp -o experiments/119/share.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/plane.cpp -o experiments/120/plane.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/express.cpp -o experiments/121/express.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/cascade.cpp -o experiments/122/cascade.so
python3 experiments/122/algebra.py
python3 experiments/122/precheck.py
# Optional regeneration
seq 0 35 | xargs -P 3 -n 1 python3 experiments/122/run.py
seq 0 35 | xargs -P 3 -n 1 python3 experiments/122/audit.py
python3 experiments/122/score.py
python3 experiments/122/check.py
python3 experiments/122/report.py
python3 build_index.py
python3 experiments/122/verify.py
# While 122 is newest
node experiments/122/verify.cjs
```

Use the 116 job numbering with 122's run.NAMES and run.VISITS. For each method axes stores sums of squared errors in each true target direction per 32 origins. Ignore these projections on raw visits. products stores sums of unscaled proposal times incoming target and squared proposal by site. crossing isolates the boundary terms. gains has shape [block, site]. Bridge occupies the last site. sampleT stores the two projection maps. sampleW stores the forecast weights including Bridge in the last four rows. signals gives current and previous inputs, proposed forecasts and targets, with only forecasts and targets stored for the extra Bridge rows. Use run.contributions to compute ordered savings.

## Experiment 123

From the project root on a copy. Use clang++, Python 3.13, NumPy 2.5.5 and Node with jsdom. The snapshot includes 8- and 32-sensor records. Unpack pm8-123-128sites.zip to the same parent directory for 128-sensor records, or regenerate from source.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/share.cpp -o experiments/119/share.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/plane.cpp -o experiments/120/plane.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/express.cpp -o experiments/121/express.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/cascade.cpp -o experiments/122/cascade.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/modes.cpp -o experiments/123/modes.so
python3 experiments/123/precheck.py
# Optional regeneration
seq 0 35 | xargs -P 3 -n 1 python3 experiments/123/run.py
seq 0 35 | xargs -P 3 -n 1 python3 experiments/123/audit.py
python3 experiments/123/score.py
python3 experiments/123/check.py
python3 experiments/123/diagnose.py
python3 experiments/123/report.py
python3 build_index.py
python3 experiments/123/verify.py
# While 123 is newest
node experiments/123/verify.cjs
```

Use the 116 job numbering with 123's run.NAMES and run.VISITS. For each method axes stores sums of squared errors in each true target direction per 32 origins. Ignore these projections on raw visits. terms holds actual Mode corrections by sample, site and local coordinate. isolated gives squared error saved by each level against Base per block. gains holds frame strengths in Mode, Fast, Mean, Fixed order. cross records responses in Mode, Fast, Mean, Top, Fixed order for the three changing visits only, repeated for each of the 15 interior blocks in a frame by construction. sampleT holds the two projection maps. diagnosis.json contains the exploratory last-frame bounds.

## Experiment 124

From the project root on a copy. Use clang++, Python 3.13, NumPy 2.5.5 and Node with jsdom. The snapshot includes 8- and 32-sensor records. Unpack pm8-124-128sites.zip to the same parent directory for 128-sensor records, or regenerate from source.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/share.cpp -o experiments/119/share.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/plane.cpp -o experiments/120/plane.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/express.cpp -o experiments/121/express.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/cascade.cpp -o experiments/122/cascade.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/modes.cpp -o experiments/123/modes.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/teach.cpp -o experiments/124/teach.so
python3 experiments/124/precheck.py
# Optional regeneration
seq 0 35 | xargs -P 3 -n 1 python3 experiments/124/run.py
seq 0 35 | xargs -P 3 -n 1 python3 experiments/124/audit.py
python3 experiments/124/score.py
python3 experiments/124/check.py
python3 experiments/124/report.py
python3 build_index.py
python3 experiments/124/verify.py
# While 124 is newest
node experiments/124/verify.cjs
```

Use the 116 job numbering with 124's run.NAMES and run.VISITS. For each method axes stores sums of squared errors in each true target direction per 32 origins. Ignore these projections on raw visits. terms holds temporary Parent corrections by sample, site and local coordinate. sampleT holds projection maps for each of the first five populations in run.NAMES order. states holds the actual context before shuffling by population, block and site (left half, right half, final). retained holds mean squared lengths at the relevant receiving sites by population and frame for visits 18 to 22. Use score.contexts to recover correlations on changing visits.

## Experiment 125

Work from the project root in a separate copy. Use clang++, Python 3.13, NumPy 2.5.5 and Node with jsdom. To regenerate the inputs, place `618/corpus.txt`, `434/code.txt`, and `581/digits.txt` under `../pattern-machine-7/experiments/`. If you have the original snapshot, it includes 16-sensor records. Unpack pm8-125-32.zip, pm8-125-128a.zip, pm8-125-128b.zip and pm8-125-128c.zip to the same parent directory for 32- and 128-sensor records, or regenerate from source.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/share.cpp -o experiments/119/share.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/plane.cpp -o experiments/120/plane.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/express.cpp -o experiments/121/express.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/cascade.cpp -o experiments/122/cascade.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/modes.cpp -o experiments/123/modes.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/trade.cpp -o experiments/125/trade.so
test -f experiments/125/source.npz || python3 experiments/125/source125.py
python3 experiments/125/precheck.py
# Generate the runs in a fresh clone.
seq 0 35 | xargs -P 3 -n 1 python3 experiments/125/run.py
seq 0 35 | xargs -P 3 -n 1 python3 experiments/125/audit.py
python3 experiments/125/score.py
python3 experiments/125/check.py
python3 experiments/125/diagnose.py
python3 experiments/125/report.py
python3 build_index.py
python3 experiments/125/verify.py
# While 125 is newest
node experiments/125/verify.cjs
```

Job 3k+s uses source group k=0…11 and widths 16, 32 and 128 in order. Use run.NAMES for models and run.VISITS for windows. raw holds per-sensor losses in each 32-tick block and mixed visit. axes stores squared errors in both true directions in spatial visits. terms and sampleT are the local contributions and maps for reconstructing actual Trade predictions. offers stores each sender's Trade weights at block start. order maps each recipient to its peer. trial gives the numerator and denominator of acceptance. strength stores the actual fractions for the first seven methods, with shuffle holding the permutation for Shuffle. `source125.py` verifies the three PM7 inputs against fixed checksums and writes `source.npz`. diagnose.py reconstructs the exploratory deletion test including both blocks.

## Experiment 126

From the project root on a copy. Use clang++, Python 3.13, NumPy 2.5.5 and Node with jsdom. All 36 jobs and the numerical sources from 125 are in the snapshot.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/share.cpp -o experiments/119/share.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/plane.cpp -o experiments/120/plane.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/express.cpp -o experiments/121/express.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/cascade.cpp -o experiments/122/cascade.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/modes.cpp -o experiments/123/modes.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/roam.cpp -o experiments/126/roam.so
python3 experiments/126/precheck.py
# Optional regeneration
seq 0 35 | xargs -P 3 -n 1 python3 experiments/126/run.py
seq 0 35 | xargs -P 3 -n 1 python3 experiments/126/audit.py
python3 experiments/126/score.py
python3 experiments/126/check.py
python3 experiments/126/history.py
python3 experiments/126/report.py
python3 build_index.py
python3 experiments/126/verify.py
# While 126 is newest
node experiments/126/verify.cjs
```

Job 3k+s uses source group k=0…11 and widths 16, 32 and 128 in order. Use run.NAMES for models and run.VISITS for windows. raw holds per-sensor losses in each 32-tick block and mixed visit. axes stores squared errors in both true directions in spatial visits. terms and sampleT are the local contributions and maps for reconstructing actual Roam predictions. trial holds both local sums of squared errors. alternate records the next cost with the previous incumbent trained, in that next block. strength gives decisions for the first seven models, order and shuffle the contact and reassignment permutations. Recover each Roam identity with score.lineage. history.py computes the exploratory prior exposure test. The original PM7 source manifest and packing are in experiments/125/source125.py.

## Experiment 127

From the project root on a copy. Use clang++, Python 3.13, NumPy 2.5.5 and Node with jsdom. All 36 jobs and the numerical sources from 125 are in the snapshot.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/share.cpp -o experiments/119/share.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/plane.cpp -o experiments/120/plane.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/express.cpp -o experiments/121/express.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/cascade.cpp -o experiments/122/cascade.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/modes.cpp -o experiments/123/modes.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/attend.cpp -o experiments/127/attend.so
python3 experiments/127/precheck.py
# Optional regeneration
seq 0 35 | xargs -P 3 -n 1 python3 experiments/127/run.py
seq 0 35 | xargs -P 3 -n 1 python3 experiments/127/audit.py
python3 experiments/127/score.py
python3 experiments/127/check.py
python3 experiments/127/cue.py
python3 experiments/127/report.py
python3 build_index.py
python3 experiments/127/verify.py
# While 127 is newest
node experiments/127/verify.cjs
```

Job 3k+s uses source group k=0…11 and widths 16, 32 and 128 in order. Use run.NAMES for models and run.VISITS for windows. Each job holds one totals array in model, 32-tick block, region, measure order. Regions are prose, code and ink or cue, response and unused. The per-pair count gives the denominator for hidden loss and left inspection, double it for prior and bid errors. diagnostic holds five same-history expected losses in DIAG order. samples records the previous physical input, previous cost input, forecast, bid, acquisition mask, bottom bid, unbounded forecasts of the two trees and measured quarter-loss at 35 ticks per policy. cue.py is exploratory. Use the 125 source manifest for the recorded natural streams.

## Experiment 128

From the project root on a copy. Use clang++, Python 3.13, NumPy 2.5.5 and Node with jsdom. All 36 jobs and the numerical sources from 125 are in the snapshot.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/share.cpp -o experiments/119/share.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/plane.cpp -o experiments/120/plane.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/express.cpp -o experiments/121/express.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/cascade.cpp -o experiments/122/cascade.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/modes.cpp -o experiments/123/modes.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/attend.cpp -o experiments/127/attend.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/benefit.cpp -o experiments/128/benefit.so
python3 experiments/128/algebra.py
python3 experiments/128/precheck.py
# Optional regeneration
seq 0 35 | xargs -P 3 -n 1 python3 experiments/128/run.py
seq 0 35 | xargs -P 3 -n 1 python3 experiments/128/audit.py
python3 experiments/128/score.py
python3 experiments/128/check.py
python3 experiments/128/decompose.py
python3 experiments/128/report.py
python3 build_index.py
python3 experiments/128/verify.py
# While 128 is newest
node experiments/128/verify.cjs
```

Job 3k+s uses source group k=0…11 and widths 16, 32 and 128 in order. Use run.NAMES for models and run.VISITS for windows. totals holds sums by method, 32-tick block and region for prior squared error, hidden squared error, left and effective picks. Divide by twice count for the prior, count for the other measures. Regions are prose, code and ink, two source pairs and two target pairs, or cue and response. samples follows run.FIELDS for each of 40 matched ticks. Credit fields belong to the preceding observation and are unused by Cost and Direct. credit contains sums by current region and side of the error term, squared effect, within-site benefit, squared preceding innovation and pending measurement flag. decompose.py performs the exploratory error split. Source archives were extracted in 125.

## Experiment 129

From the project root on a copy. Use clang++, Python 3.13, NumPy 2.5.5 and Node with jsdom. All 36 jobs and the numerical sources from 125 are in the snapshot.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/share.cpp -o experiments/119/share.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/plane.cpp -o experiments/120/plane.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/express.cpp -o experiments/121/express.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/cascade.cpp -o experiments/122/cascade.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/modes.cpp -o experiments/123/modes.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/attend.cpp -o experiments/127/attend.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/benefit.cpp -o experiments/128/benefit.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/duplex.cpp -o experiments/129/duplex.so
python3 experiments/129/precheck.py
# Optional regeneration
seq 0 35 | xargs -P 3 -n 1 python3 experiments/129/run.py
seq 0 35 | xargs -P 3 -n 1 python3 experiments/129/audit.py
python3 experiments/129/score.py
python3 experiments/129/check.py
python3 experiments/129/report.py
python3 build_index.py
python3 experiments/129/verify.py
# While 129 is newest
node experiments/129/verify.cjs
```

Job 3k+s uses source group k=0…11 and widths 16, 32 and 128 in order. Use run.NAMES for models and run.VISITS for windows. totals holds sums by method, 32-tick block and region for prior squared error, hidden squared error, left and effective picks. Divide by twice count for the prior, count for the other measures. Regions are prose, code and ink, two source pairs and two target pairs, or cue and response. samples follows run.FIELDS for each of 40 matched ticks. Credit fields belong to the preceding observation and are unused by Wire. Only the squared effect updates adaptive bids. credit contains sums by current region and side of the error term, squared effect, within-site benefit, squared preceding innovation and pending measurement flag. The fifth region isolates the two distant Switch target pairs. far identifies the participating packs. Source archives were extracted in 125.

## Experiment 130

From the project root on a copy. Use clang++, Python 3.13, NumPy 2.5.5 and Node with jsdom. All 36 jobs and the numerical sources from 125 are in the snapshot.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/share.cpp -o experiments/119/share.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/plane.cpp -o experiments/120/plane.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/express.cpp -o experiments/121/express.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/cascade.cpp -o experiments/122/cascade.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/modes.cpp -o experiments/123/modes.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/attend.cpp -o experiments/127/attend.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/benefit.cpp -o experiments/128/benefit.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/duplex.cpp -o experiments/129/duplex.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/change.cpp -o experiments/130/change.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/omit.cpp -o experiments/130/omit.so
python3 experiments/130/precheck.py
python3 experiments/130/reference.py
# Optional regeneration
seq 0 35 | xargs -P 3 -n 1 python3 experiments/130/run.py
seq 0 35 | xargs -P 3 -n 1 python3 experiments/130/audit.py
python3 experiments/130/score.py
python3 experiments/130/check.py
seq 0 35 | xargs -P 3 -n 1 python3 experiments/130/omit.py
python3 experiments/130/omit.py
python3 experiments/130/report.py
python3 build_index.py
python3 experiments/130/verify.py
# While 130 is newest
node experiments/130/verify.cjs
```

Job 3k+s uses source group k=0…11 and widths 16, 32 and 128 in order. Use run.NAMES for models and run.VISITS for windows. score stores sums over 512 ticks by method and region (prior error, hidden error, mean update error per site repeated for each reading, count). Divide hidden by half the count. The other two use the entire count. samples stores the last completed input, base forecast, outcome, visibility, issued forecast, gain, unscaled correction, four proposed and four actual update entries. In Lead and Turn the four regions are early inputs, early responses, delayed inputs and delayed responses. Remaining regions follow 129. Omission arrays store intact, early removed, late removed, both removed and base per 512 ticks for the final half of each inserted visit. The separate intervention was specified after the registered scores.

## Experiment 131

From the project root on a copy. Use clang++, Python 3.13, NumPy 2.5.5 and Node with jsdom. All 36 jobs and the numerical sources from 125 are in the snapshot.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/share.cpp -o experiments/119/share.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/plane.cpp -o experiments/120/plane.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/express.cpp -o experiments/121/express.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/cascade.cpp -o experiments/122/cascade.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/modes.cpp -o experiments/123/modes.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/attend.cpp -o experiments/127/attend.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/benefit.cpp -o experiments/128/benefit.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/duplex.cpp -o experiments/129/duplex.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/change.cpp -o experiments/130/change.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/exchange.cpp -o experiments/131/exchange.so
python3 experiments/131/precheck.py
python3 experiments/131/reference.py
# Optional regeneration
seq 0 35 | xargs -P 3 -n 1 python3 experiments/131/run.py
seq 0 35 | xargs -P 3 -n 1 python3 experiments/131/audit.py
python3 experiments/131/score.py
python3 experiments/131/check.py
python3 experiments/131/partners.py
python3 experiments/131/report.py
python3 build_index.py
python3 experiments/131/verify.py
# While 131 is newest
node experiments/131/verify.cjs
```

Job 3k+s uses source group k=0…11 and widths 16, 32 and 128 in order. Use run.NAMES for models and run.VISITS for windows. score stores sums over 512 ticks by method and region (prior error, hidden error, mean update error per site repeated for each reading, count). Divide hidden by half the count. The other two use the entire count. samples stores the last completed input, base forecast, outcome, visibility, issued forecast, gain, unscaled correction, four proposed and four actual update entries. In Lead, Turn, Split and Regroup the four regions are early inputs, early responses, delayed inputs and delayed responses. Remaining regions follow 129. orders lists the physical sites at each slow release in Exchange, Physical, Random, Blind and Given order. quad holds candidate slot indices and cost the agreement scores. groups stores the two held-out memberships.

## Experiment 132

From the project root on a copy. Use clang++, Python 3.13, NumPy 2.5.5 and Node with jsdom. All 36 jobs and the numerical sources from 125 are in the snapshot.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/share.cpp -o experiments/119/share.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/plane.cpp -o experiments/120/plane.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/express.cpp -o experiments/121/express.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/cascade.cpp -o experiments/122/cascade.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/modes.cpp -o experiments/123/modes.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/attend.cpp -o experiments/127/attend.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/benefit.cpp -o experiments/128/benefit.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/duplex.cpp -o experiments/129/duplex.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/change.cpp -o experiments/130/change.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/exchange.cpp -o experiments/131/exchange.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/events.cpp -o experiments/132/events.so
python3 experiments/132/precheck.py
python3 experiments/132/reference.py
# Optional regeneration
seq 0 35 | xargs -P 3 -n 1 python3 experiments/132/run.py
seq 0 35 | xargs -P 3 -n 1 python3 experiments/132/audit.py
python3 experiments/132/score.py
python3 experiments/132/check.py
python3 experiments/132/age.py
python3 experiments/132/report.py
python3 build_index.py
python3 experiments/132/verify.py
# While 132 is newest
node experiments/132/verify.cjs
```

Job 3k+s uses source group k=0…11 and widths 16, 32 and 128 in order. Use run.NAMES for models and run.VISITS for windows. score stores sums over 512 ticks by method and region (prior error, hidden error, squared difference between issued and base forecasts, count). Divide hidden by half the count. The other two use the entire count. samples stores the last completed input, base forecast, outcome, visibility, issued forecast, gain, unscaled correction, and four proposed update entries. In Lead, Turn, Split and Regroup the four regions are early inputs, early responses, delayed inputs and delayed responses. Remaining regions follow 129. Pace and Reverse add four to the region number for long processes. marks encodes silence (0), evidence (1), timeout (2) for each site on every tick. lost holds counts of messages superseded before a population update. clocks.json uses the column order of the report’s clock table. The simulation replays incomplete slow frames on disposable state to stream variable events in bounded memory. This adds simulator work beyond the reported algorithmic counts.

## Experiment 133

From the project root on a copy. Use clang++, Python 3.13, NumPy 2.5.5 and Node with jsdom. All 36 jobs and the numerical sources from 125 are in the snapshot.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/share.cpp -o experiments/119/share.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/plane.cpp -o experiments/120/plane.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/express.cpp -o experiments/121/express.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/cascade.cpp -o experiments/122/cascade.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/modes.cpp -o experiments/123/modes.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/attend.cpp -o experiments/127/attend.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/benefit.cpp -o experiments/128/benefit.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/duplex.cpp -o experiments/129/duplex.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/change.cpp -o experiments/130/change.so


clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/look.cpp -o experiments/133/look.so
python3 experiments/133/precheck.py
python3 experiments/133/reference.py
# Optional regeneration
seq 0 35 | xargs -P 3 -n 1 python3 experiments/133/run.py
seq 0 35 | xargs -P 3 -n 1 python3 experiments/133/audit.py
python3 experiments/133/score.py
python3 experiments/133/check.py
python3 experiments/133/access.py

python3 experiments/133/report.py
python3 build_index.py
python3 experiments/133/verify.py
# While 133 is newest
node experiments/133/verify.cjs
```

Job 3k+s uses source group k=0…11 and widths 16, 32 and 128 in order. Use run.NAMES for the seven independent policies and run.VISITS for windows. score sums in 512 tick blocks hold squared error, hidden squared error, fast squared error, count, correct previous inspections and eligible responses. Divide hidden error by half the count. Regions 0–4 follow 129, except Lead, Common and Many where 0–3 are early inputs and responses then late inputs and responses. In Common and Many, 5–8 also split early and late responses into first eight ticks from a change of side and the remainder. Omit the first tick for this split and access. side stores the active input per site for each response tick. picks counts first choices per pair. Samples store completed previous reading, fast forecast, target, inspection, forecast, gain, unscaled correction, bid, innovation variance, outside squared length, local squared length and local squared length used for bidding. Wires and coins allow decisions to be checked. The snapshot contains the recorded trials. Rerun the optional generation step on a copy only.

## Experiment 134

From the project root on a copy. Use clang++, Python 3.13, NumPy 2.5.5 and Node with jsdom. All 36 jobs and the numerical sources from 125 are in the snapshot.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/share.cpp -o experiments/119/share.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/plane.cpp -o experiments/120/plane.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/express.cpp -o experiments/121/express.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/cascade.cpp -o experiments/122/cascade.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/modes.cpp -o experiments/123/modes.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/attend.cpp -o experiments/127/attend.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/benefit.cpp -o experiments/128/benefit.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/duplex.cpp -o experiments/129/duplex.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/change.cpp -o experiments/130/change.so


clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/look.cpp -o experiments/133/look.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/third.cpp -o experiments/134/third.so
python3 experiments/134/precheck.py
python3 experiments/134/reference.py
# Optional regeneration
seq 0 35 | xargs -P 3 -n 1 python3 experiments/134/run.py
seq 0 35 | xargs -P 3 -n 1 python3 experiments/134/audit.py
python3 experiments/134/score.py
python3 experiments/134/check.py

python3 experiments/134/report.py
python3 build_index.py
python3 experiments/134/verify.py
# While 134 is newest
node experiments/134/verify.cjs
```

Job 3k+s uses source group k=0…11 and widths 16, 32 and 128. run.NAMES lists models and run.VISITS lists environments. Scores sum by 1024-tick period, method and region. Fields give prior squared error, hidden squared error, middle error, upper error and physical count. Middle and upper errors average over four or sixteen entries per row and are weighted by physical count. Divide hidden by half the count. Regions in the prefix follow 133 without the eight-tick split. Link and Invert use 0–3 for early inputs, early responses, delayed inputs, delayed responses. Add four for the first period after a sign change. Index 8 is unused. H stores the hidden signs at each site for the two new visits. Samples store previous completed input, fast prediction, outcome, mask, issued forecast, fast gain, unscaled adjustment, four middle predictions, middle gain. The 133 live rule runs throughout. Given uses the true map in the final two visits only. The tests include exact reconstruction and separate batch computations from 130. Rerun generation on a copy only.

## Experiment 135

From the project root on a copy. Use clang++, Python 3.13, NumPy 2.5.5 and Node with jsdom. All 36 jobs and the numerical sources from 125 are in the snapshot.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/share.cpp -o experiments/119/share.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/plane.cpp -o experiments/120/plane.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/express.cpp -o experiments/121/express.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/cascade.cpp -o experiments/122/cascade.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/modes.cpp -o experiments/123/modes.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/attend.cpp -o experiments/127/attend.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/benefit.cpp -o experiments/128/benefit.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/duplex.cpp -o experiments/129/duplex.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/change.cpp -o experiments/130/change.so


clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/look.cpp -o experiments/133/look.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/use.cpp -o experiments/135/use.so
python3 experiments/135/precheck.py
python3 experiments/135/reference.py
# Optional regeneration
seq 0 35 | xargs -P 3 -n 1 python3 experiments/135/run.py
seq 0 35 | xargs -P 3 -n 1 python3 experiments/135/audit.py
python3 experiments/135/score.py
python3 experiments/135/check.py

python3 experiments/135/direct.py
python3 experiments/135/report.py
python3 build_index.py
python3 experiments/135/verify.py
# While 135 is newest
node experiments/135/verify.cjs
```

Job 3k+s uses source group k=0…11 and widths 16, 32 and 128. run.NAMES lists models and run.VISITS lists environments. Scores sum by 1024-tick period, method and region. Fields give prior squared error, hidden squared error, middle error, raw upper error, physical count, unscaled local operation error and capped gain count. The final two columns also divide by physical count. The upper score describes error relative to Q, even when the learner uses normalized targets, so it is not a comparable loss across methods. Middle and upper errors average over four or sixteen entries per row and are weighted by physical count. Divide hidden by half the count. Regions in the prefix follow 133 without the eight-tick split. Link and Invert use 0–3 for early inputs, early responses, delayed inputs, delayed responses. Add four for the first period after a sign change. Index 8 is unused. H stores the hidden signs at each site for the two new visits. Samples store previous completed input, fast prediction, outcome, mask, issued forecast, fast gain, unscaled adjustment, four middle predictions, middle gain. run.NAMES gives Use, Two, Stack, Round, Smooth, Direct, Wrong, Given and Mean. The 133 live rule runs throughout. Given uses the true map in the final two visits only. The tests include exact reconstruction and separate batch computations from 130. Rerun generation on a copy only.

## Experiment 136

From the project root on a copy. Use clang++, Python 3.13, NumPy 2.5.5 and Node with jsdom. All 36 jobs and the numerical sources from 125 are in the snapshot.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/share.cpp -o experiments/119/share.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/plane.cpp -o experiments/120/plane.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/express.cpp -o experiments/121/express.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/cascade.cpp -o experiments/122/cascade.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/modes.cpp -o experiments/123/modes.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/attend.cpp -o experiments/127/attend.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/benefit.cpp -o experiments/128/benefit.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/duplex.cpp -o experiments/129/duplex.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/change.cpp -o experiments/130/change.so


clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/look.cpp -o experiments/133/look.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/wire.cpp -o experiments/136/wire.so
python3 experiments/136/precheck.py
python3 experiments/136/reference.py
# Optional regeneration
seq 0 35 | xargs -P 3 -n 1 python3 experiments/136/run.py
seq 0 35 | xargs -P 3 -n 1 python3 experiments/136/audit.py
python3 experiments/136/score.py
python3 experiments/136/check.py
python3 experiments/136/axis.py
python3 experiments/136/own.py
python3 experiments/136/extra_check.py

python3 experiments/136/report.py
python3 build_index.py
python3 experiments/136/verify.py
# While 136 is newest
node experiments/136/verify.cjs
```

Job 3k+s uses source group k=0…11 and widths 16, 32 and 128. run.NAMES lists models and run.VISITS lists environments. Scores sum by 1024-tick period, method and region. Fields give prior squared error, hidden squared error, middle error, normalized upper error, physical count, unscaled local operation error and capped gain count. The final two columns also divide by physical count. Upper error measures squared deviation from the normalized change M. Middle and upper errors average over four or sixteen entries per row and are weighted by physical count. Divide hidden by half the count. Regions in the prefix follow 133 without the eight-tick split. Link and Invert use 0–3 for early inputs, early responses, delayed inputs, delayed responses. Add four for the first period after a sign change. Index 8 is unused. H stores the hidden signs at each site for the two new visits. Samples store previous completed input, fast prediction, outcome, mask, issued forecast, fast gain, unscaled adjustment, four middle predictions, middle gain. run.NAMES gives Peer, Two, Dense, Own, Fixed, Direct, Stale, Given and Mean. The 133 live rule runs throughout. Given uses the true map in the final two visits only. The tests include exact reconstruction and separate batch computations from 130. The frames array stores Peer, Own and Fixed sender, reply and output vectors for the first directed edge at all 20 complete releases. Rerun generation on a copy only.

## Experiment 137

From the project root on a copy. Use clang++, Python 3.13, NumPy 2.5.5 and Node with jsdom. All 36 jobs and the numerical sources from 125 are in the snapshot.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/share.cpp -o experiments/119/share.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/plane.cpp -o experiments/120/plane.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/express.cpp -o experiments/121/express.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/cascade.cpp -o experiments/122/cascade.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/modes.cpp -o experiments/123/modes.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/attend.cpp -o experiments/127/attend.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/benefit.cpp -o experiments/128/benefit.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/duplex.cpp -o experiments/129/duplex.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/change.cpp -o experiments/130/change.so


clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/look.cpp -o experiments/133/look.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/wire.cpp -o experiments/136/wire.so
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC pm8/repeat.cpp -o experiments/137/repeat.so
python3 experiments/137/precheck.py
python3 experiments/137/reference.py
# Optional regeneration
seq 0 35 | xargs -P 3 -n 1 python3 experiments/137/run.py
seq 0 35 | xargs -P 3 -n 1 python3 experiments/137/audit.py
python3 experiments/137/score.py
python3 experiments/137/geometry.py
python3 experiments/137/check.py

python3 experiments/137/report.py
python3 build_index.py
python3 experiments/137/verify.py
# While 137 is newest
node experiments/137/verify.cjs
```

Job 3k+s uses source group k=0…11 and widths 16, 32 and 128. run.NAMES lists models and run.VISITS lists environments. Scores sum by 1024-tick period, method and region. Fields give all squared error, hidden squared error, physical count and inspection count. Divide the first by total count and the second by total minus inspected. Every scored region has both sensors of each included pair, so exactly half are hidden. Active policies have different trajectories. Use prior comparisons for performance on matched outcomes.

The earlier visits use 133 region IDs. Link and Invert assign 0–3 to early inputs, early responses, delayed inputs and delayed responses. Add four when the hidden sign turns. H stores those signs by site. Samples contain previous completed input, base, target, mask, issued prediction, gain, unscaled adjustment, the four coefficients returned to the sensor and the inspection bid. Live and Own use their own base for missing values. New models use their issued forecast. The snap array holds Repeat state after each visit in order of frame (64), horizontal direction (4), completed input (4), fitted weights (16), downward operation (16), last emitted code (4) and two pairs of calibration sums. This is an inspection record, not a restart file. The 136 kernel remains necessary for comparisons. Regenerate on a copy only.
