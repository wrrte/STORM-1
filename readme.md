# Implementation of STORM: Efficient Stochastic Transformer based World Models for Reinforcement Learning



export CUDA_VISIBLE_DEVICES=5
source .bashrc
cd STORM-1
conda activate storm



News: This project is no longer maintained, and we recommend using the new [OC-STORM](https://github.com/weipu-zhang/OC-STORM) repo, which also contains full code for running STORM on Atari games.

This repo contains an implementation of STORM. 

Following the **Training and Evaluating Instructions** to reproduce the main results presented in our paper. One may also find **Additional Useful Information** useful when debugging and observing intermediate results. To reproduce the speed metrics mentioned in the paper, please see **Reproducing Speed Metrics**.

## Training and Evaluating Instructions

1. Install the necessary dependencies. Note that we conducted our experiments using `python 3.10`.
    ```shell
    pip install -r requirements.txt
    ```
    Installing `AutoROM.accept-rom-license` may take several minutes.

2. Train the agent.
    ```shell
    chmod +x train.sh
    ./train.sh
    ```

    The `train.sh` file controls the environment and the running name of a training process. 
    ```shell
    env_name=MsPacman
    python -u train.py \
        -n "${env_name}-life_done-wm_2L512D8H-100k-seed1" \
        -seed 1 \
        -config_path "config_files/STORM.yaml" \
        -env_name "ALE/${env_name}-v5" \
        -trajectory_path "trajectory/${env_name}.pkl"
    ```

    - The `env_name` on the first line can be any Atari game, which can be found [here](https://gymnasium.farama.org/environments/atari/).
    
    - `-n` option is the name for the tensorboard logger and checkpoint folder. You can change it to your preference, but we recommend keeping the environment's name first. The tensorboard logging folder is `runs`, and the checkpoint folder is `ckpt`.

    - The `-seed` parameter controls the running seed during the training. We evaluated our method using 5 seeds and report the mean return in Table 1.

    - The `-config_path` points to a YAML file that controls the model's hyperparameters. The configuration in `config_files/STORM.yaml` is the same as in our paper.

    - With `EvalMode: final_only`, training finishes at `SampleMaxSteps` before evaluation. `FinalEvalStep: 100000` loads `ckpt/<run_name>/world_model_100000.pth` and `agent_100000.pth` for that evaluation; both checkpoints must exist. Final training weights are still saved separately as `world_model_final.pth` and `agent_final.pth`. Set `JointTrainAgent.FinalEvalStep None` on the command line (or `FinalEvalStep: null` in YAML) to evaluate the end-of-training weights. This setting also selects the final checkpoint when `EvalMode: active`; periodic evaluations continue to use the current weights. The selected step is logged as `eval/checkpoint_step`.

    - The `-trajectory_path` is only useful when the option `UseDemonstration` in the YAML file is set to `True` (by default it's `False`). This corresponds to the ablation studies in Section 5.3. We provide the pre-collected trajectories in the `D_TRAJ.7z` file, and you need to decompress it for use.
    

3. Evaluate the agent. The evaluation results will be presented in a CSV file located in the `eval_result` folder.
    ```shell
    chmod +x eval.sh
    ./eval.sh
    ```

    The `eval.sh` file controls the environment and the running name when testing an agent.

    ```shell
    env_name=MsPacman
    python -u eval.py \
        -env_name "ALE/${env_name}-v5" \
        -run_name "${env_name}-life_done-wm_2L512D8H-100k-seed1"\
        -config_path "config_files/STORM.yaml" 
    ```

    The `-run_name` option is the same as the `-n` option in `train.sh`. It should be kept the same as in the training script.

    **BF16 / FP32 evaluation comparison:** `JointTrainAgent.EvalPrecision` accepts
    `auto`, `bf16`, `fp32`, or `both`. The supplied STORM config uses `both`.
    Intermediate and final evaluations run both precisions on the same weights.
    `EvalSeed: 0` fixes the policy RNG and assigns distinct environment seeds
    `0, 1, ..., EvalEpisodes-1` in both arms. Each environment contributes only its
    first complete episode, including the terminal reward.

    Existing checkpoints can be compared without starting training:

    ```bash
    CUDA_VISIBLE_DEVICES=0 python -u eval.py \
        -config_path config_files/STORM.yaml \
        -env_name ALE/Krull-v5 -run_name Krull-2170_baseline \
        -step 100000 -precision both -seed 10000 -episodes 100
    ```

    Standalone evaluation writes timestamped mean and per-episode CSV files under
    `eval_result/`, with precision and environment-seed columns. Explicit BF16 and
    FP32 evaluation disable TF32; FP32 disables autocast in both the world model
    and the agent. Model precision, train/eval flags, backend settings, and Python,
    NumPy, CPU/CUDA RNG states are restored afterwards. Training precision and
    optimizer/scaler settings are preserved. Equal initial RNG states do not imply
    identical actions or trajectories once numerical results differ.

    Training logs contain `eval/bf16/episode_avg_return`,
    `eval/fp32/episode_avg_return`, per-episode returns under each prefix, and
    `eval/fp32_minus_bf16`. The existing `eval/episode_avg_return` and per-episode
    tags use the BF16 arm when `both` is selected. Override training settings with
    `JointTrainAgent.EvalPrecision both JointTrainAgent.EvalEpisodes 100
    JointTrainAgent.EvalSeed 10000` on the training command. `auto` uses the
    model's existing AMP configuration; older YAML files default to `auto`.

## Additional Useful Information

### GPU model queues and reusable warmups

A **seed belongs to one GPU model**, independently of the game. All A6000
workers on this machine share one priority queue; a seed is never tied to a
physical card number. Workers identify the actual model and UUID using
`nvidia-smi`. Different models cannot consume each other's jobs.

`config_files/game_seeds/type_A6000.json` lists the selected games, seeds,
and saved warmups. Set `enabled: false` to exclude a pair from future default
enqueues. Explicit `--games`/`--game-seeds` can request it again. Discovery runs
on enqueue and immediately before execution, so newly published shared
warmups become available automatically. Both explicit pairs and saved
selections prefer compatible existing snapshots.

```bash
cd /home/choemj/STORM-1
conda activate storm

# Preview using the existing A6000 selections. No jobs or training are started.
python enqueue_train.py --gpu-type A6000 \
  --warmup-offset-pairs '[[50000,-2]]' \
  --hash-target-pairs '[[9,4],[10,8],[12,16]]' \
  --set JointTrainAgent.Retrieval.enable Both \
  --priority 10 --dry-run
```

Remove `--dry-run` to enqueue. Higher priority numbers run first; ties use
insertion order. New high-priority jobs do not preempt running training.
Identical pending/running experiments are deduplicated. Configuration is
snapshotted when enqueued, so later edits to `STORM.yaml` do not alter an
already queued experiment. The pair options default to `[]`, replacing the
YAML pair lists. With no warmup pairs, the selected config's scalar
`warmup_steps`/`anchor_offset` applies. Each warmup/offset pair is a separate
job; its selected experiment/hash variants retain individual completion state.

For STORM, Freeway defaults to `JointTrainAgent.UseDemonstration: true`, while
other games retain the configured value (false in `STORM.yaml`). The same
game-specific setting applies to warmup compatibility, new collection, and
retrieval/baseline continuations. An explicit
`--set JointTrainAgent.UseDemonstration False` requests the no-demonstration
ablation instead.

```bash
# In separate tmux sessions, start only the cards you want to use.
bash 0_train.sh
bash 4_train.sh
bash 7_train.sh --once  # Run one unfinished training configuration on GPU 7.

# Any physical index is supported; there is no 0–7 restriction.
bash queue_train.sh 12 --once

python queue_train.py status --gpu-type A6000
python queue_train.py status --all
python queue_train.py priority JOB_ID 100
python queue_train.py retry FAILED_JOB_ID  # preserves completed branches
```

Stopping workers 0–3 leaves their unstarted jobs available to workers 4–7.
Ctrl-C/SIGTERM terminates the active job's process tree and returns its job to
the same model pool. The next free worker takes the highest-priority runnable
job. Completed branches are skipped. Collection for the same game/seed is
serialized until a warmup is published; continuations can then run on multiple
cards of that model concurrently.

Queue training requests a full model/optimizer/replay/RNG checkpoint at the
next episode boundary when stopped. If it finishes saving within the shutdown
grace period (120 seconds by default; set `STORM_QUEUE_STOP_GRACE` to change it), another worker resumes from that checkpoint.
Otherwise it uses the last complete checkpoint or the shared warmup, restarting
only the unfinished branch. This is not an exact mid-episode ALE-state restore.
Checkpoint publication is atomic; partially written checkpoints are ignored.

### Fill each assigned game to five shared warmups

Run the setup once per server in the STORM environment. It detects local GPU
models and reads the same allocation workbook as `check_shared_warmup_results.py`.

```bash
python enqueue_five_seeds.py --dry-run
python enqueue_five_seeds.py
bash 0_train.sh
```

Start additional cards with their usual `N_train.sh` scripts. Use
`python stop.py --0` to finish the current stage and `python queue_status.py --all`
to inspect decisions. Setup skips active groups and games with five warmups.
Optional filters include `--gpu-type 3090` and `--games Alien Amidar`. Default
priority is 10. Use `--priority` to change it at enqueue time.

Existing registered warmups define the frozen mean baseline HNS. Missing
baselines run first from their exact checkpoints. New candidates use a 50k
shared warmup and the 100k BF16 baseline evaluation. All new scores must be
available before selection. Accept the group if its mean reaches the old
mean, or if each candidate reaches the individual minimum. That minimum is
the old mean for a recommendation of four seeds and 0.1 HNS below it otherwise.
On failure the queue deletes the lowest candidate's local collector and
baseline artifacts, allocates one fresh seed and checks the combination again.
Only accepted groups enter the seed registry. Queue history and remote W&B
records are retained.

The RTX 3090 registry marks the replacement baselines Kangaroo 2000217
and RoadRunner 2000269 with `screening_override`. This field names the
exact registered replacement warmup. FLASH and the warmup report allow
that path despite the earlier rejection. The original attempt stays rejected
and active screening still blocks the seed. The score workbook labels these
rows `예외 등록`.

Run `python check_shared_warmup_results.py` in the STORM environment on each
server to refresh its local report. It detects TITAN RTX, RTX 3090 and A6000
and writes `results/shared_warmup_selection_<model>_check.xlsx` per detected
model. Use `--gpu-type titan`, `--gpu-type 3090` or `--gpu-type A6000` to
select one model explicitly. The script reads the local queue and seed registry
without starting jobs or contacting other servers.

The first sheet (`5시드 선별`) shows registered seeds, screening progress,
acceptances, rejections and the final five-seed baseline mean. The second
(`5시드 상세`) includes original scores, backfills, candidates and replacements.
HNS comes from the frozen queue records, so rejected scores survive cleanup.

To combine machines, pull the latest changes on each server, run the checker,
then commit and push that server's workbook before moving to the next server.
The first four sheets combine the current model with the other models' files
in `results/`. Each file contributes only its own GPU's rows, so repeating
the cycle refreshes scores without importing stale copies. Old workbooks
can contribute `시드별 진행` and `전체 GPU 조합` until they are regenerated
with the five-seed sheets. Check `기준` for source files and timestamps.
The original recommendation and checkpoint sheets remain local to the model.

### Queue missing FLASH and ablation runs

Run these commands from STORM-1 in the STORM environment on each TITAN RTX,
RTX 3090 or A6000 server.

```bash
python enqueue_flash.py --dry-run
python enqueue_flash.py
bash 0_train.sh
```

The preview reads local files without modifying the queue. The second command
adds one job per missing warmup and branch to the usual SQLite queue. Existing
workers pick them up automatically. Start additional workers with their normal
`N_train.sh` scripts as needed. The default priority is 0, below the five-seed
screening priority of 10.

The script uses enabled, registered 50k checkpoints for assigned games. It
includes all five seeds after selection and the previously swept checkpoints
for games still being screened. It skips provisional and rejected candidates.
Each job resumes the exact checkpoint, rebuilds the PCA-ITQ index, and evaluates
the 100k checkpoint over 20 episodes. Missing or incompatible warmups are
reported and skipped. No new warmups are collected.

| Branch | Settings |
| --- | --- |
| `retrieval` | Full FLASH, 10 bits, target 4, multiplicative threshold 3.5 |
| `add` | Additive scoring, additive threshold 4.0 |
| `value` | Absolute value signal |
| `target1` | Target 1, anchor only |
| `randomneighor` | Random neighbors, using the existing preset spelling |
| `td_error_only` | TD-error-only scoring, threshold 3.5 |
| `separate` | Full FLASH retrieval with neighbor exchange across consecutive Actor-Critic updates |

To run only this ablation, use `python enqueue_flash.py --branches separate`.
The default batch also includes it. Deploy the shared parent-directory files
`training_branches.py`, `retrieval.py` and `separate_replay.py` with STORM-1.

Separate replay pairs disjoint groups of the same realized size with different
refreshed hash keys. For groups A and B it uses A with B's neighbors now and
B with A's neighbors on the next Actor-Critic update. Unpaired groups run
immediately. Checkpoints preserve the delayed observations, actions, weights
and pairing RNG. The evaluated checkpoint and last update drain pending
contexts without starting new pairs. Full FLASH keeps its original timing,
so the comparison also includes the effect of delaying some contexts.

`SeparateReplay/cumulative_separation_rate` tracks the fraction of retrieved
neighbor occurrences scheduled apart from their own anchor. Other groups
and random replay can still include the same frame. The score exporter adds
a Separate replay column on the next refresh and can read older workbooks.
Run `python results/apply_flash_scores.py --ablation-only` to update the main
and appendix ablation tables. Both tables match Separate replay to Full FLASH
by game, training seed and warmup checkpoint. Missing scores appear as `-`.

Repeat `python enqueue_flash.py` as new groups are accepted. The script
checks completed sweep CSVs against their manifests, local final evaluations
and the local queue. It skips completed branches, pending or running jobs,
and paused or held work. Failed and cancelled branches without a result are
eligible again. Use `--games Gopher`, `--gpu-type titan`, `--branches retrieval add`
or `--priority 5` to narrow or prioritize a batch.

### ICML score workbook and manuscript

Run from `STORM-1` in the `storm` environment. A reads W&B and writes
`../ICML_paper/experiment/flash_scores.xlsx`. B runs offline. Neither script
starts training or writes to the queue.

The only Python files this workflow needs in `results/` are
`export_flash_scores.py` and `apply_flash_scores.py`. Keep the frozen
`manifest.json` and `runs.csv` files under `experiments/hash-grid-anchor-rehash-combined/`
and `experiments/threshold-target-combined/`, plus `hash_method_comparison/3090.csv`
and `hash_method_comparison/A6000.csv`. A uses these data for verification
and historical scores. B uses A's workbook reader and the paper's
`ICML_paper/experiment/plot_main_performance.py`.

```bash
python results/export_flash_scores.py
python results/apply_flash_scores.py --check
python results/apply_flash_scores.py --ablation-only --preview-dir /tmp/flash-preview
python results/apply_flash_scores.py --ablation-only
python results/apply_flash_scores.py
```

The three visible tabs contain raw evaluation returns, with five rows per game.
Random and Human give the per-game reference returns for HNS 0 and 1.
Within a seed, A bolds a sole Full FLASH winner or every higher score, including
Baseline. It underlines the highest scores above Full FLASH and appends
`(score − Full FLASH) / (Human − Random)` in parentheses as a display format.
The stored scores stay numeric. Run A again after editing to refresh the
emphasis and displayed HNS differences.
STORM uses the registered shared warmups and 20-episode BF16 evaluations.
DRAMA uses 10 episodes after the 100k freeze, TWISTER uses 100 at 100k.
STORM ablations follow the same configuration checks as `update_tex_ablation.py`.
The newest valid W&B attempt for the same game, seed, method and warmup takes
precedence. Original STORM baselines use archived run IDs to recheck W&B
and retain the original median across repeat evaluations. By default A also
uses local verified STORM results, archived baselines and the existing
Full FLASH sweep fallback (the higher of two matching sweep results).
Use `--wandb-only` for a separate export without those fallback scores.

Inspect cell notes for sources. The hidden `_runs` sheet lists validated records,
including alternative attempts. `_sync` tracks prior values and overrides.
Preserve the sheet names, row identities, hidden metadata and column headers.
Edit only score cells, using numbers, including zero, or clear a score to
exclude it. A preserves these changes and saves the previous file as
`flash_scores.previous.xlsx`. B also reads edits directly. A rebuilds the
layout on refresh, so keep other notes and formatting in a separate file.

To keep one verified W&B run across refreshes, use `--pin`. To resume automatic
selection after a manual edit, exclusion or pin, use `--reset`. The method
names are `baseline` and the six branch keys above. A pin must belong to
the same warmup. GPU number and host can differ.

```bash
python results/export_flash_scores.py --pin STORM:RoadRunner:2000269:baseline=9xvlxxll
python results/export_flash_scores.py --reset STORM:RoadRunner:2000269:baseline
```

W&B covers all hosts. DRAMA and TWISTER screening decisions and STORM
evaluations missing from W&B can be local to one server. A exchanges these
records as one JSON file per host under `STORM-1/results/flash_scores_sources/`.
The script writes only its own host's file, reads all snapshots in the directory,
and leaves unchanged files untouched. It does not run Git or copy queue
databases, login credentials, or workbooks.

Use the same code, STORM seed registry, frozen inputs, and latest reviewed
workbook on each host. Run the first command on each server after its local
decisions or evaluations change. Commit that host's JSON in STORM-1 and
pull the changes on the other hosts. Run the second command on the host
editing the workbook. It also refreshes that host's JSON before collecting W&B.

```bash
python results/export_flash_scores.py --sync-only
python results/export_flash_scores.py
```

Check the reported snapshot hosts and timestamps. The timestamp records the
last content change. `--shared-dir DIR` overrides the local directory.
`--no-share` disables the exchange. Additional
read-only SQLite snapshots can be provided with `--drama-db PATH` and
`--twister-db PATH`. Manual edits are in `ICML_paper/experiment/flash_scores.xlsx`,
which belongs to a separate Git repository. Keep that file current when
switching hosts and avoid simultaneous edits.

If more than five candidates remain ambiguous, A keeps them in `_runs`
and leaves the disputed slots blank. An explicit rejection removes only
an automatic provisional baseline for the same game, seed and warmup.
Unexpected losses still stop the export. Inspect a separate `--output`
before using `--allow-removals`. Manual overrides never transfer between
different warmups.

B updates each backbone once all 26 games have five baseline–FLASH pairs.
For incomplete backbones it keeps the existing main table columns and the
original pairs in `experiment/main_performance.xlsx`. Keep this file beside
the manuscript in its experiment directory for partial updates and previews.
B regenerates both `main_performance_ci{,_mean}.pdf` plots with 50,000 paired
bootstrap draws. A complete STORM panel also updates the Frostbite mean
and both ablation tables in `FLASH.tex`. TWISTER's protocol text changes
only when TWISTER is complete. Use `--ablation-only` to update just the
STORM ablation tables before all STORM pairs arrive. Each variant uses its own
matched Full FLASH subset. Use `--dry-run` to render without writing or
`--preview-dir DIR` for a separate copy of generated files. Review narrative
claims and compile the manuscript after updating. Training curves, individual
episode distributions and diagnostic figures require their original data.

### Frostbite context coverage

`--context-coverage` queues one standalone pure STORM run per Frostbite seed.
It records from the start of training, so these jobs use the same priority
queue and do their own initial collection. The existing warmup catalog and
other queue entries are unaffected. Use your worker's GPU model and selected
seeds. The example previews a single new seed.

```bash
python enqueue_train.py --gpu-type A6000 --games Frostbite --new-seeds 1 \
  --context-coverage --set JointTrainAgent.SampleMaxSteps 100000 --dry-run
```

Remove `--dry-run` to enqueue. For a legacy text-command queue, put a regular
`train.py` command on one line with the same flag.

```bash
python -u train.py -n frostbite-coverage-42001 -seed 42001 -config_path config_files/STORM.yaml -env_name ALE/Frostbite-v5 -trajectory_path unused --context-coverage JointTrainAgent.SampleMaxSteps 100000
```

The trace is saved in `runs/<run_name>_X/context_coverage/`, and explicit
50k and 70k model checkpoints are saved for the critic diagnostic. A resumed
queue run reopens the trace listed in its checkpoint. Preserve the trace
directory together with its corresponding training checkpoints.

This mode also runs the Frostbite critic alignment evaluation every 10,000
environment steps after the training updates at that step. It uses the same
verified shared contexts and templates in every run. Results are saved as
`runs/<run_name>_X/value_alignment/step_<step>/statistics.json` with the
context-mean Spearman and Kendall correlations. The directory also contains
`model_values.npz` for later confidence interval calculations and
`protocol.json` for data provenance. A seed rejected at 20k reaches the 10k
evaluation and stops before the 20k update and evaluation.

Calibrate on a separately recorded Frostbite pilot seed. Use one frozen pure
STORM world-model checkpoint and its matching config as the reference encoder.
The calibration records both file hashes and the fixed pilot thresholds.

```bash
python frostbite_coverage_analysis.py calibrate \
  --pilot runs/PILOT_X/context_coverage \
  --encoder-checkpoint ckpt/REFERENCE_X/world_model_100000.pth \
  --encoder-config runs/REFERENCE_X/config.yaml \
  --output coverage/calibration.json

python frostbite_coverage_analysis.py analyze \
  --trace runs/EXPERIMENT_X/context_coverage \
  --calibration coverage/calibration.json --output coverage/seed.json
```

The default window covers the entire recorded run. The seed JSON includes
the visual neighbor count and the fraction of updates containing at least one
anchor–neighbor pair, using both all updates and anchor-containing updates as
denominators. Later outcomes are an exploratory result. Use the same
calibration file for all analyzed seeds.

Use the automatic 50k and 70k results for alignment changes. The
[standalone critic alignment evaluator](probing/FROSTBITE_VALUE_ANALYSIS.md)
also uses the verified shared contexts by default and can compute full
statistics from saved stage values with `--analyze-only`.
To compare exposure during that alignment interval, analyze with
`--start-step 50000 --end-step 70000`. Exposure over the entire run also
includes updates after the 70k checkpoint.
To combine measurements, supply `summarize` with a JSON array containing one
entry per seed. Paths are resolved relative to that JSON file. For example,
in `coverage/cohort.json`:

```json
[
  {
    "metrics": "seed.json",
    "alignment_50000": "../runs/EXPERIMENT_X/value_alignment/step_50000/statistics.json",
    "alignment_70000": "../runs/EXPERIMENT_X/value_alignment/step_70000/statistics.json",
    "final_evaluation": "../runs/EXPERIMENT_X/final_evaluation.json"
  }
]
```

```bash
python frostbite_coverage_analysis.py summarize --input coverage/cohort.json --output coverage/report
```

Alignment and evaluation fields can be omitted for runs still awaiting those
measurements. `probe_accuracy` can be included when available. The report saves
one CSV row per training seed, scatter plots and seed-level correlations.
Final evaluation must also finish before a branch is marked complete. Temporary
resume checkpoints are removed after branch success.

#### Collect scatter-plot data across servers

From the repository root, list local coverage runs and export the completed ones.
The first collection creates `coverage/calibration.json` if needed. It uses
the separate 20k trace from seed 1000074 and the 100k pure STORM checkpoint
and config from `Frostbite-life_done-wm_2L512D8H-100k-seed6000_X`.
To choose other inputs for a new calibration, pass
`--pilot runs/PILOT_X/context_coverage`, `--encoder-checkpoint` and `--encoder-config`.
Version 2 calibrations use the trained model weights. Recreate earlier calibrations
and their scatter datasets under fresh paths.

```bash
python frostbite_scatter_data.py --list
python frostbite_scatter_data.py --calibration coverage/calibration.json
```

The collector checks the trace, final evaluation and critic-alignment files. Use
repeatable `--run` flags to select local run names, training seeds or W&B IDs.
`results/frostbite_scatter.json` stores one row per seed. Use `joint_update_rate`
for the horizontal axis and `evaluation_return`, `alignment_spearman` and
`alignment_kendall` for the vertical axes. The defaults measure coverage over the full 100k run and use
alignment at 100k. `--start-step`, `--end-step` and `--alignment-step` set the
protocol when creating a new dataset.

The collector and `frostbite_coverage_analysis.py analyze` compare up to 100
imagination batches concurrently on the CPU. Use `--parallel-batches 1` for
serial analysis. Progress shows the environment step reached during comparison.

The first collection exports the frozen observation encoder and posterior head
to `results/frostbite_scatter.encoder.pt`. The JSON records its SHA-256 digest.
For a previous dataset, running the collector once on the machine with the
original calibration inputs exports the encoder even if all seeds are saved.
With a custom `--output`, keep the matching `.encoder.pt` beside the JSON.

```bash
git add results/frostbite_scatter.json results/frostbite_scatter.encoder.pt
```

Commit and push both files with the updated scripts. After pulling on another
server, run `python frostbite_scatter_data.py` there. The collector verifies the
shared encoder, reads the thresholds from the JSON and adds completed local runs
using their recorded batches, critic alignment and evaluation returns. Each
server can have its own independent training checkpoints.

To plot the merged JSON, run:

```bash
python plot_frostbite_scatter.py
python plot_frostbite_scatter.py --x-metric pairs_per_batch
```

The first command saves `results/frostbite_scatter_joint_update_rate.png`, with
panels for final evaluation return, mean critic Spearman ρ and mean critic
Kendall τ_b. The collector reads both correlations from the selected alignment
checkpoint's `statistics.json` and fills in Kendall for previously saved seeds.
While merging servers, the plot reports missing seeds and shows the number
of available seeds on a partial Kendall panel. Older datasets with no Kendall
values still produce the first two panels.
Each point represents one seed. The horizontal axis is scaled to the observed
range of joint update rates, expressed as percentages. The plot requires only
the JSON and Matplotlib. Use `--input` for another dataset, `--output` for a
custom figure path (including PDF), or `--x-metric neighbors_per_anchor` to
inspect the average number of similar neighbors per anchor.

The second command saves `results/frostbite_scatter_pairs_per_batch.png`.
It plots mean evaluation return and mean critic Spearman ρ side by side
using the full training window. The figure is 3.25 inches wide for a single
paper column. Use `--output frostbite_scatter_pairs_per_batch.pdf` for a vector PDF.
Its x-axis is `total_pairs / imagination_batches`, including batches with zero
matches. Within each batch the analysis deduplicates endpoints, then counts
each eligible anchor–neighbor match in the same way as `neighbors_per_anchor`.
For an older JSON, run `python frostbite_scatter_data.py` once on each server,
syncing the JSON between servers. The collector fills in missing cutoffs and
skips seeds that already have all requested results.

To compare fixed cosine similarity cutoffs, run the collector on each server
and sync the same scatter JSON between servers. For example,

```bash
python frostbite_scatter_data.py
python plot_frostbite_scatter.py --threshold 0.85 --x-metric pairs_per_batch
```

By default the collector measures pilot q99 and fixed cutoffs 0.8, 0.85, 0.9
and 0.95. Explicit `--threshold` flags replace the fixed list for that run.
Each cutoff includes pairs with cosine similarity at least that value.
Additional cutoffs share one encoding and similarity pass per run. The collector
stores the results under each seed's `threshold_metrics` and skips cutoffs
already collected for that seed. The original fields use the pilot q99 stored
in the dataset. The plot uses q99 by default. For a custom cutoff the figure
filename includes the cutoff, and the plot reports any missing seeds.

A dead worker's running job is recovered when its lease lock is released.
A surviving trainer retains that lock, preventing duplicate execution after a
worker-only SIGKILL. Errors are recorded as failed jobs rather than retried in
an endless loop.

With the model queue, `--once` runs one unfinished branch through final evaluation.
For a hash/target sweep, this is one hash/target pair for the selected game,
seed and warmup/offset pair. A requested baseline counts as its own run.
The worker collects a missing shared warmup before that run. Remaining branches
return to the queue with the job's original priority and insertion order.
If no work is available, the worker exits immediately. `--max-jobs N` counts
whole queue jobs, including all their remaining branches.

New seeds can be allocated without choosing numbers manually:

```bash
python enqueue_train.py --gpu-type A6000 --games Alien Pong --new-seeds 2 --dry-run
# Or use existing/exact pairs, still preferring reusable warmups:
python enqueue_train.py --gpu-type A6000 --game-seeds '[["Alien",6000],["Pong",6010]]' --dry-run
python queue_train.py seeds
```

GPU assignments apply to game/seed pairs. Different games can use the same
explicit seed on different GPU models. A given game/seed pair has one assigned
model. Existing queues upgrade automatically, retaining job assignments and
previously allocated numbers.

`--new-seeds` uses allocation ranges to produce previously unused numbers.
A6000 uses `1000000–1999999`, RTX 3090 `2000000–2999999`, TITAN RTX
`3000000–3999999`, PRO 6000 Blackwell `4000000–4999999`, RTX 4090
`5000000–5999999`, RTX 5090 `6000000–6999999`, and RTX 6000 Ada
`7000000–7999999`. Other models receive persisted nonoverlapping ranges.
Explicit seeds can come from any range. `--new-seeds --dry-run` previews
numbers without allocating them.

Compatibility checks include model dimensions, replay/training-prefix settings,
statistics EMA settings, warmup targets, dynamic warmup settings and the
statistics needed by the requested retrieval preset. Post-warmup hash/target,
offset and retrieval experiment settings may vary. If no compatible source
exists, the job collects a new shared warmup with all three statistics signals
and then runs its continuations. The original config file is never edited.

After a compatible replacement is verified, incompatible old snapshots for the
same pair/covered warmup targets are removed to reclaim disk space. A source
pinned by a running/retryable failed job or useful to another pending experiment is retained;
different warmup targets are retained as well. Deletion is restricted to shared
warmup directories under this repository's `ckpt/`. A dry run never deletes
checkpoints. Catalog inspection can also be requested explicitly:

```bash
python warmup_catalog.py --gpu-type A6000 --refresh
```

Runtime data is stored under `training_queue/` (excluded from Git):

| File | Purpose |
| --- | --- |
| `queue.sqlite3` | Authoritative pending/running/completed/failed jobs, priorities, game/seed GPU assignments and execution events |
| `warmup_inventory.json` | Inspected warmups, compatibility metadata and excluded-source reasons |
| `leases/` | Process-held locks preventing duplicate claims/recovery |
| `requests/` | Frozen collector configs |
| `imported_warmups/` | Metadata/config adapters and symlinks for reusable legacy snapshots |
| `legacy_backup/` | Original per-card selections, queues and history from migration |

### Exporting the current hash/target comparison

Name each new grid when enqueueing by adding `--experiment grid-v2` to the
usual `enqueue_train.py` command (keep the desired game/seed selection, grid,
and `Retrieval.enable Both` options). Set `DEFAULT_EXPERIMENT` near the top of
`results/classify_wandb_runs.py` to make it the default report, or supply the
name with `--experiment` on the command line.

```bash
# Refresh the configured experiment from local final evaluations:
python results/classify_wandb_runs.py --offline --excel
# Select an experiment explicitly:
python results/classify_wandb_runs.py --experiment grid-v2 --offline --excel
# Rebuild only the workbook from the already collected CSV:
python results/convert_csv_to_excel.py --experiment grid-v2
# List experiment names without contacting W&B:
python results/classify_wandb_runs.py --list-experiments
```

Named queues store the experiment name in each job. The batch membership is
immutable: repeating the same named command skips its existing jobs, even when
completed, while reusing that name with another grid/game/seed set is rejected.
Resume failed members with `queue_train.py retry`; use a new experiment name
for another trial. Unnamed queues retain their previous deduplication behavior.

The collector reads games, seeds and grid pairs from the named queue and freezes
those Job IDs and warmups on first collection. No source-code changes or manual
output path changes are needed for a new grid. Each experiment gets its own
`results/experiments/NAME/manifest.json`, `runs.csv`, and `results.xlsx`. Later
collections reuse only those exact jobs, including retries. Historical W&B
runs, other experiments, old CSVs and archived/manual results are excluded.
`--gpu-type` and repeated `--job-id` optionally filter the first capture.

To refresh the original `hash_target_*` report, select
`--manifest results/hash_target_campaign.json`. Reporting reads the queue database without
claiming, recovering, or changing training jobs. Local completed evaluations
take priority over W&B; retry attempts are never averaged together.

The overview contains ranks, settings, completion counts, Mean/Median HNS, IQM,
Optimality Gap, game mean scores, and four global metric heatmaps. It maximizes
the number of settings compared on the same game/seed warmups, then the number
of shared samples. The interim sheet maximizes the number of shared samples
across at least two settings, then the number of settings. Both sheets show
scores without ranks when only one setting can be included. Baseline scores
appear when ready for every sample used by that sheet. The GPU/seed and run
detail sheets show each completed final evaluation. IQM gives each game equal
total weight and averages the middle 50% of the weighted seed scores.
Optimality Gap averages
`max(0, 1 - mean_seed_HNS)` across games.

### Shared warmup inventory across A6000, RTX 3090 and TITAN RTX

`warmup_registry.py` collects **game → GPU model → seed → snapshots** and
exchanges the inspection results through the `warmup-inventory` Git branch on
`origin`. This branch contains only JSON metadata. Checkpoint/replay payloads
stay on their original machine. Synchronization uses a temporary repository,
so the source checkout's branch, staged changes and uncommitted edits are kept.
The script must first be available in each machine's source checkout.

A collection **round** freezes the configuration and requested warmup targets,
so every machine uses the same compatibility criteria even if its local YAML
differs. Create the round **once, on the first machine**:

```bash
conda activate storm
python warmup_registry.py start --round warmups-20261123 \
  --gpu-types A6000 RTX3090 titan
```

The default profile is `config_files/STORM.yaml` with the scalar warmup target
and no pair sweep, matching the default enqueue command. `start` also accepts
`--config`, `--warmup-offset-pairs`, `--hash-target-pairs`, and repeated
`--set KEY VALUE`, just like `enqueue_train.py`. Use a new round name to change
the profile or to collect fresh results from all three models again. `start`
alone records no scan, and old rounds never satisfy a new round's coverage.

Run the following command **on each corresponding machine**, starting with the
machine that created the round. Git authentication and a Git author identity
must already be configured for the repository's `origin` remote.

```bash
# A6000 machine: publish the round and its local inspection.
python warmup_registry.py sync --round warmups-20261123 --gpu-type A6000

# RTX 3090 machine: fetch the same round, inspect local files, and publish.
python warmup_registry.py sync --round warmups-20261123 --gpu-type RTX3090

# TITAN RTX machine: the same operation completes the three-model collection.
python warmup_registry.py sync --round warmups-20261123 --gpu-type titan

# Back on any machine: fetch the final overview without rescanning/publishing.
python warmup_registry.py pull --round warmups-20261123
python warmup_registry.py report --round warmups-20261123 --json
```

`sync` fetches existing reports before scanning, commits only this machine's
report and the round manifest, and pushes without force. Concurrent writers
are retried against the updated branch. Failed publication preserves the
local scan; retry `sync` after fixing connectivity/authentication. `--remote`
and `--branch` select a different Git remote or dedicated inventory branch.
No source-code commits are included in this push. Ordinary `git pull` of
`main` does not refresh the inventory; use the script's `pull` command.

The display lists pending GPU models, each machine's scan time/publication
status, usable seeds by game/model, incompatible settings, excluded files,
and GPU conflicts for game/seed pairs. When the same pair appears on multiple
models, an explicit game/seed registration determines which model can reuse it.
Without a registration, the conflicting pair is flagged on each observed model.
Collection completion means at least one scan for each of the three models;
Git completion additionally requires every locally displayed scan to have
been published. These indicators do not hide incompatibilities or conflicts.

`--machine ID` overrides the hostname; use a distinct, stable ID for each
machine, including multiple machines of the same model. GPU indices are not
used. The inventory is accurate **as of each scan**, not a live remote disk
check. Rescanning replaces that machine's report, removing deleted snapshots
from the current inventory. New rounds keep prior round history separate.

Inspection reuses the queue's CPU checkpoint/configuration checks. Checkpoints
remain on the machine that generated them, so `--gpu-type` assigns every local
snapshot to that machine's GPU model. Historical `queue_origin.json` and W&B
GPU logs are not required and do not override this assignment. Reports record
the machine/model as `provenance.kind: machine_location`. After updating an
older scanner, rerun `sync` on any machine whose reports excluded snapshots
for missing GPU history; existing published reports are replaced on that scan.
A structurally valid snapshot can
still be incompatible with the frozen profile. With multiple requested warmup
targets, “usable” means compatible with **at least one** request; the JSON
includes the compatibility result and reason for every request/snapshot.

The scanner does not enqueue training, change game/seed selections, or remove
checkpoints. Local-only inspection and reporting also work offline once the
round manifest is cached:

```bash
python warmup_registry.py scan --round warmups-20261123 --gpu-type A6000
python warmup_registry.py report --round warmups-20261123
```

Local files are in `training_queue/shared_warmups/rounds/ROUND/manifest.json`
and `machines/GPU_TYPE/MACHINE.json` beneath that round directory. They are
excluded from the source branch and published on the dedicated inventory
branch. The initial A6000 inspection found 53 snapshots / 49 valid pairs;
all 49 pairs match the default profile, including Freeway's demonstration
snapshots. The extra four snapshots are duplicate game/seed pairs, not
unidentified pairs. Each round's report shows which other machines have
published an inspection.

### Cleaning warmups with missing statistics or broken payloads

`cleanup_warmups.py` re-inspects local files using a cached round's frozen
profile. It selects snapshots missing statistics required by that profile,
and published snapshots with recognized checkpoint/replay corruption. Other
warmup targets (such as 30k/70k when requesting 50k), other configuration
variants, and game/seed GPU conflicts alone are retained. Unknown inspection
errors and directories without publication metadata are retained as well.

Snapshot counts and game/seed counts differ: the RTX 3090 inventory had 264
snapshots for 181 pairs. Its 83 extra snapshots are not all invalid. For this
round, 171 snapshots matched the requested 50k profile, 76 covered 30k/70k
targets, and 17 lacked required statistics. TITAN had 6 statistics-deficient
snapshots across 6 pairs, including one pair with another compatible snapshot.
The cleanup selects the 17 / 6 deficient snapshots, subject to a fresh local
inspection and protection for queued/retryable work.

After updating the source code on each machine, use its own GPU type. The
default command previews targets, reasons and disk size:

```bash
# On the RTX 3090 machine:
python cleanup_warmups.py --round warmups-20261123 --gpu-type RTX3090

# On the TITAN machine:
python cleanup_warmups.py --round warmups-20261123 --gpu-type titan
```

Add `--apply` to delete, then publish that machine's updated inventory:

```bash
# On the RTX 3090 machine:
python cleanup_warmups.py --round warmups-20261123 --gpu-type RTX3090 --apply
python warmup_registry.py sync --round warmups-20261123 --gpu-type RTX3090

# On the TITAN machine:
python cleanup_warmups.py --round warmups-20261123 --gpu-type titan --apply
python warmup_registry.py sync --round warmups-20261123 --gpu-type titan
```

Use the same `--machine ID` as inventory collection if you overrode the hostname.
Only real `ckpt/RUN/shared_warmup_STEP` directories are eligible. Pending,
running, and retryable failed jobs protect their pinned sources and sources
compatible with their requests. Files changed since inspection are skipped.
The audit under `training_queue/cleanup/` records candidates, reasons, deletion
results and protected sources. Applying cleanup updates seed-file references,
the local discovery cache and the local machine inventory. It starts no
training; later queued requests collect replacements as needed. After both
machines publish, run `python warmup_registry.py pull --round warmups-20261123`
on A6000 to view the combined result.

### Migrating older queues

For an older checkout, stop its old queue workers and migrate once:

```bash
python queue_train.py migrate --gpu-type A6000
```

Migration preserves seed values and original files in a backup, imports pending
and interrupted jobs, and writes `type_A6000.json`. It refuses migration while
an old worker holds its lock. This workspace's 53 existing snapshots have A6000
model evidence in their saved W&B metadata; the 49 selected game/seed pairs are
now in the A6000 pool. Existing checkpoints were not deleted during migration.

**Legacy shell queues:** pass an explicit queue filename to keep the previous
one-shell-command-per-line behavior. These queues have no permanent game/seed
ownership or interruption recovery; use the default model queue for those features.

```bash
bash 0_train.sh job_queue_random_neighbor.txt
bash 0_train.sh job_queue_random_neighbor.txt --once
bash 0_train.sh job_queue_td_error_only.txt
```

Legacy queue pops use their corresponding `.lock` files. Blank lines and
comments are skipped, and each job has its own shell environment and working
directory. Relative paths resolve from STORM-1. To run the baseline-first
campaign, use `bash baseline_train.sh 0`; its `job_queue_baseline_first.txt`
contains campaign reservations.

### First TD-error-only result for every game

Use the dedicated `config_files/STORM.td_error_only.yaml`. It disables the
warmup/offset sweep, uses a single 50k retrieval warmup, and evaluates the 100k
checkpoint. Edit `td_error_z_score_threshold` there before preparing the queue:

```shell
../miniconda3/envs/storm/bin/python td_error_only_queue.py prepare
bash 0_train.sh job_queue_td_error_only.txt
```

Additional GPUs must explicitly select the same legacy queue, for example
`bash 1_train.sh job_queue_td_error_only.txt`.
Run the preparation command with the STORM Python
environment; its executable is saved in every queue command.

Preparation adds exactly one selected seed per game, with no second-seed jobs.
It chooses the smallest existing Full FLASH seed number for each game from
`results/main_performance_std/paired_scores.csv`, without inspecting its score.
Use `prepare --seed 7` to explicitly select one common seed instead. Same seed
numbers alone do not establish identical warmup trajectories.

The preparation output gives a manifest path under
`results/td_error_only_queue/<campaign>/manifest.json`. Inspect progress with:

```shell
../miniconda3/envs/storm/bin/python td_error_only_queue.py status \
  --manifest results/td_error_only_queue/<campaign>/manifest.json
```

Failed jobs, including zero-exit jobs without a valid final evaluation, are
appended after the remaining games. The default limit is three attempts per
game, set by `prepare --max-attempts`. Each retry starts a fresh run with a new
attempt name and log. A valid local `final_evaluation.json`, rather than an
exit code alone, establishes completion. Per-game locks prevent simultaneous
duplicate jobs when workers share the same filesystem. Repeating `prepare`
adds missing jobs while skipping completed, currently locked, and queued jobs.
Failures reaching the attempt limit remain visible in `status` and their logs.

Preparation freezes the effective YAML in the campaign directory. Edit the
source YAML and run `prepare` again for a new threshold/configuration campaign;
use a separate `--queue` if the previous campaign still has pending work.
The existing GPU-specific queues are separate from this dedicated queue.

### Paired warmup and anchor-offset experiments

Set `JointTrainAgent.Retrieval.warmup_offset_pairs` to the exact pairs to run:

```yaml
JointTrainAgent:
  Retrieval:
    enable: True
    warmup_offset_pairs:
      - [20000, -4]
      - [50000, -2]
      - [50000, 0]
      - [80000, -2]
      - [dynamic_warmup, -2]
    dynamic_warmup_multiplier: 2.6
    dynamic_warmup_delay_steps: 0
```

Each entry is `[warmup_steps, anchor_offset]`; these are explicit pairs, not a
Cartesian product. A nonempty list overrides the single `warmup_steps` for
collection. The collector trains once without retrieval and saves full
model/optimizer/replay/statistics/RNG state at
the first episode boundary at or after each target. Targets reaching the same
boundary share one snapshot. All branches then run sequentially from their own
snapshot to the original `SampleMaxSteps`, using their specified offset and the
other common settings, including `anchor_weight_r`.

`enable: Both` runs retrieval for each pair and one baseline per distinct
requested warmup. Existing named experiment lists also work: each preset is
combined with each pair, with baseline deduplicated per warmup. An empty pair
list preserves the original single-run/Both behavior. Only fixed nonnegative
integer warmups and `dynamic_warmup` (also written `-1`) are supported; offsets
must be integers. `NumEnvs` must be 1, and the actual boundary
must precede both the training end and the selected final evaluation step.

Dynamic detection runs on the same retrieval-free trajectory, using completed
episode returns including terminal rewards. After `min_warmup_steps`, the
detector compares the last five-episode average against the recent smoothed
mean plus `dynamic_warmup_multiplier` times its standard deviation (at least
25 completed episodes are required). It checks only when a new episode ends,
or once on becoming eligible/resuming, and latches the first detection step.
For detection at step `d`, the dynamic target is:

```text
min(max_warmup_steps, max(dynamic_warmup_target_steps, d + dynamic_warmup_delay_steps))
```

Without a detection, the target is `max_warmup_steps`. The collector saves at
the first real episode end (`terminated` or `truncated`, not a life loss) at or
after the target. Thus the actual snapshot may exceed the cap. The cap must
precede the selected final evaluation step. Detection does not enable retrieval
in the collector: it continues until every fixed and dynamic target has a
snapshot, then stops immediately. Multiple dynamic offsets share one snapshot;
fixed and dynamic targets reaching the same boundary also share a snapshot.
With an empty pair list, `warmup_steps: -1` uses the same delay and boundary rule.

Append this to the usual training command to select pairs from the shell:

```shell
JointTrainAgent.Retrieval.enable True JointTrainAgent.Retrieval.warmup_offset_pairs "[[20000, -4], [50000, -2], [50000, 0], [80000, -2]]"
```

The collector uses `runs/<name>_WarmupSweep/` and
`ckpt/<name>_WarmupSweep/`. Its `warmups.json` maps requested targets to actual
snapshot steps. Branch names include the requested warmup, offset and preset,
for example `<name>_w50000_offset_m2_retrieval` or
`<name>_wdynamic_offset_m2_retrieval`. Snapshot creation preserves the
collector's RNG and hash/PCA state. Hash rebuilding happens after restoring a
branch, equally for retrieval and baseline. As with Both, branches start a new
episode; emulator state is not saved.

Saved targets can be reused later with new offsets:

```shell
python -u train.py --resume_warmup ckpt/Pong-17_WarmupSweep \
  JointTrainAgent.Retrieval.enable True \
  JointTrainAgent.Retrieval.warmup_offset_pairs "[[20000, -1], [50000, -3]]"
```

Only targets present in `warmups.json` can be selected; a maximum-step snapshot
cannot reconstruct an earlier unsaved model. Followups keep the original
checkpoints/manifests and use separate job names unless `-n` is provided.
Saved dynamic targets can be reused with new offsets, provided their detection
settings are unchanged. Changing the multiplier, delay, minimum, target or cap
requires a new collection. The index and snapshot metadata record the detection,
target and actual snapshot steps. Pending detection/delay state is also retained
when resuming an interrupted collector.
CSV records include `Anchor Offset` and `Warmup Offset Pairs`; Excel keeps
nondefault warmups/offsets on separate rows. The actual shared boundary is
recorded separately from the requested warmup. Keep a fresh `-n` for a new
collection; `--resume_from` with the same collector name/config can continue a
saved collection checkpoint if all earlier target snapshots are available.

FLASH supports the `RandomNeighor` ablation: it runs hash retrieval and lazy
re-verification, then replaces each verified neighbor with a valid random replay
context while preserving the anchor, final group size, weights and batch rules.
Set `JointTrainAgent.Retrieval.enable RandomNeighor` on an existing training
command, or use `enable: [retrieval, RandomNeighor]` in YAML to compare both from
one shared warmup. From a saved reusable warmup:

```shell
python -u train.py --resume_warmup ckpt/<run>_Shared JointTrainAgent.Retrieval.enable RandomNeighor
```

The run suffix is `_randomneighor`. See [the training guide](../retrieval_training.md)
for sampling, weighting and checkpoint details.

### Shared-warmup hash-bit and target sweep

Set `hash_target_pairs` to the explicit `[hash_bits, target]` pairs to train.
For a 3-by-3 grid, list all nine pairs. `target` includes the anchor.
Use an empty `warmup_offset_pairs` to collect exactly one warmup target:

```yaml
JointTrainAgent:
  Retrieval:
    enable: Both
    warmup_steps: 50000
    warmup_offset_pairs: []
    hash_target_pairs:
      - [9, 4]
      - [9, 8]
      - [9, 16]
      - [10, 4]
      - [10, 8]
      - [10, 16]
      - [12, 4]
      - [12, 8]
      - [12, 16]
```

Launch the usual `train.py` command with this config. Warmup is trained once,
up to the first episode boundary at or after 50k. Each pair then starts from
the same model, optimizer, replay, EMA statistics and RNG snapshot. `Both` adds
one baseline continuation per requested warmup, rather than one per hash/target
pair. `enable: True` runs only the retrieval pairs. All continuations execute
sequentially. A nonempty `warmup_offset_pairs` combines every hash/target pair
with every requested warmup/offset pair.

Reuse an existing WarmupSweep without repeating collection:

```shell
python -u train.py --resume_warmup ckpt/Pong-17_WarmupSweep \
  -n Pong-17-grid \
  JointTrainAgent.Retrieval.enable Both \
  JointTrainAgent.Retrieval.warmup_offset_pairs '[[50000, -2]]' \
  JointTrainAgent.Retrieval.hash_target_pairs '[[9, 4], [10, 8], [12, 16]]'
```

For a reusable ordinary `_Shared` checkpoint, supply
`JointTrainAgent.Retrieval.enable "['retrieval', 'baseline']"`, omit the
`warmup_offset_pairs` override, and use the same `hash_target_pairs` override.
Snapshot metadata supplies the original environment and seed; each snapshot
must contain the EMA signals required by the selected experiments.

Before any hash lookup in a grid branch, the old projection, buckets and
queued anchors are discarded while EMA statistics are restored. The new
`hash_bits` controls both the bit vector and the PCA projection (or the initial
random projection when `use_pca: False`); the complete replay index is rebuilt.
Rebuild randomness is isolated from the restored training RNG, so changing
the PCA width does not itself shift the branch's training RNG at activation.
Subsequent learning trajectories can differ as retrieval changes.

Names include `_h9_t4`, `_h10_t8`, etc.; W&B records each branch's effective
config and Excel keeps grid runs on separate hash/target rows. The original
snapshots are retained. Sweep followups use their own manifests/results under
`followups/`. Reusing a WarmupSweep without a new `-n` assigns a fresh job name;
use a fresh `-n` for each ordinary shared-checkpoint followup.

`hash_bits` must be an integer from 1 through 62 and `target` a positive integer.
Duplicate pairs are rejected. Each explicit pair overrides the scalar settings
for that branch. Keep `max_anchors`, `multiplier`, `max_contexts` and weighting
settings fixed when comparing pairs; groups remain subject to `max_contexts`.
The `target1` named preset conflicts with a pair's target; use a pair with target
1 instead. An empty `hash_target_pairs` preserves the existing sweep behavior.

### TD-error-only anchor ablation

Set `score_combination: td_error_only` to select anchors using only
`ReLU(z_TD)`, where `z_TD` normalizes the absolute one-step TD error with the
preceding per-environment EMA mean and variance. The value-difference term is
omitted. Sequence-maximum selection, anchor offsets, hash-neighbor retrieval,
group weights and imagination-batch allocation follow the existing settings.

```yaml
JointTrainAgent:
  Retrieval:
    enable: True
    trigger_mode: z_score
    score_combination: td_error_only
    td_error_z_score_threshold: 3.5
    warmup_steps: 50000
    warmup_offset_pairs: []
```

Edit `td_error_z_score_threshold` in `config_files/STORM.yaml` to tune this
mode's threshold. `z_score_threshold` and `additive_z_score_threshold` continue
to control the multiplicative and additive modes, respectively. The value 3.5
is a starting setting; it does not establish a matched trigger frequency.
Use `Retrieval/triggered_anchors_step` to compare counts with Full FLASH.

For a paired comparison from one 50k warmup, leave the common
`score_combination: multiply` and set:

```yaml
JointTrainAgent:
  Retrieval:
    enable: [retrieval, td_error_only]
    score_combination: multiply
    td_error_z_score_threshold: 3.5
    warmup_steps: 50000
    warmup_offset_pairs: []
```

The `td_error_only` preset overrides only `enable` and `score_combination`.
Its run suffix is `_td_error_only`. A saved reusable warmup can also launch it:

```shell
python -u train.py --resume_warmup ckpt/<run>_Shared \
  JointTrainAgent.Retrieval.enable td_error_only \
  JointTrainAgent.Retrieval.td_error_z_score_threshold 3.5
```

TD-error-only needs only TD-error EMA statistics when resuming. Shared warmup
collection still saves the union needed by its selected experiments;
`save_warmup: True` retains both value statistics for future comparisons.
W&B records the scoring mode and threshold in the effective config. CSV exports
`TD Error Z Score Threshold`, and Excel separates TD-error-only results by
threshold so threshold sweeps are not averaged together.

Retrieval groups support fixed or relative anchor weights:

```yaml
JointTrainAgent:
  Retrieval:
    anchor_weight: 0.0625
    anchor_weight_r: null
```

With `anchor_weight_r: null` (the default, including older configs), the anchor
gets `anchor_weight` and each of its `K` final neighbors gets
`(1 - anchor_weight) / K`. Set `anchor_weight_r` to a finite positive number `r`
to use `r / (K + r)` for the anchor and `1 / (K + r)` for each neighbor instead.
The relative setting takes precedence over `anchor_weight`; `r=1` gives equal
weights and `r=2` makes the anchor twice as heavy as each neighbor. Counts are
taken after re-verification, validity filtering and `max_contexts` truncation.
Each group's weights still sum to one; a lone anchor always has weight one.
The same rules apply to `RandomNeighor`.

Append `JointTrainAgent.Retrieval.anchor_weight_r 2` to a training command,
including a `--resume_warmup` command, to select relative weights. Append
`JointTrainAgent.Retrieval.anchor_weight_r None` to return to fixed weights.
Restoring a checkpoint keeps the receiving run's weighting settings.
W&B stores `anchor_weight_r`, CSV exports `Anchor Weight R`, and Excel lists relative runs on
separate rows such as `target: 16 (anchor r: 2)`.

STORM retrieval uses a per-call CPU snapshot of termination flags and batched
replay reads to reduce CUDA synchronization while preserving sampling and model
input order. See [retrieval execution optimizations](diagnostics/retrieval_execution_optimizations.md)
for equivalence checks, measured timings and reproduction commands.

You can use Tensorboard to visualize the training curve and the imagination videos:
```shell
 chmod +x TensorBoard.sh
 ./TensorBoard.sh
 ```


## Reproducing Speed Metrics
To reproduce the speed metrics mentioned in the paper, please consider the following:
- Hardware requirements: NVIDIA GeForce RTX 3090 with a high frequence CPU, we use `11th Gen Intel(R) Core(TM) i9-11900K` in our experiments. Low frequence CPUs may lead to a GPU idle and slow down the traning. To make full use of a powerful GPU, one can traing several agents at the same time on one device.
- Software requiements: `PyTorch>=2.0.0` is required.

## Troubleshooting
### Mixed precision on other devices
- By default (`STORM_AMP_DTYPE=auto`, or unset), **NVIDIA TITAN RTX** uses FP16 and other GPUs use BF16. Detection respects `CUDA_VISIBLE_DEVICES`; there is no general fallback for older GPUs such as V100. The policy is defined in `sub_models/precision.py`.
- To use the same FP16 path on an A6000, RTX 3090, or another GPU, prefix that job with `STORM_AMP_DTYPE=fp16`. For example, put the following single line in `job_queue_A6000.txt` (run workers from the `STORM` directory):
  ```shell
  STORM_AMP_DTYPE=fp16 python -u train.py -n Pong-fp16-seed1 -seed 1 -config_path config_files/STORM.yaml -env_name ALE/Pong-v5 -trajectory_path Pong.pkl
  ```
  Existing `0_train.sh` and other workers pass this through without changes. The prefix applies to that command and its child processes, including shared-warmup branches; it does not change later queue jobs. For a separately queued resume/followup or standalone evaluation, repeat the prefix. Use `STORM_AMP_DTYPE=bf16` to force BF16 or `STORM_AMP_DTYPE=auto` for GPU detection.
- The selected dtype applies to world-model/agent autocast, imagination buffers, and KV caches. FP16 attention uses `-6e4` for masking to prevent overflow; BF16 keeps `-1e9`. This selects mixed precision, not a conversion of all model/checkpoint tensors. Optimizer settings are unchanged.
- The startup message `AMP dtype: torch.float16` confirms FP16 selection. Changes apply to newly started training processes; an already-running process keeps its loaded code.
- On devices like the NVIDIA A100, using bfloat16 may slow down the training. In this case, you can toggle the `self.use_amp = True` option in both `agents.py` and `sub_models/world_models.py`.

### Windows and WSL
We've recently observed if one **clones the repo** from `Powershell` and then calls `train.sh` under `WSL shell`, then it may throw an error related to arg parse. This may be due to invisible newlines in the files somehow generated when cloning with git. The solution is to download the zip or clone directly inside `WSL`.

### ALE error
pip install "gymnasium[atari,accept-rom-license]==0.29.1"

## Code references
We've referenced several other projects during the development of this code:
- [Attention is all you need pytorch](https://github.com/jadore801120/attention-is-all-you-need-pytorch) For Transformer structure, attention operation, and other building blocks.
- [Hugging Face Diffusers](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/embeddings.py) For trainable positional encoding.
- [DreamerV3](https://github.com/danijar/dreamerv3) For Symlog loss, layer & kernel configuration in VAE.

## Bibtex

```
@inproceedings{
    zhang2023storm,
    title={{STORM}: Efficient Stochastic Transformer based World Models for Reinforcement Learning},
    author={Weipu Zhang and Gang Wang and Jian Sun and Yetian Yuan and Gao Huang},
    booktitle={Thirty-seventh Conference on Neural Information Processing Systems},
    year={2023},
    url={https://openreview.net/forum?id=WxnrX42rnS}
}
```
