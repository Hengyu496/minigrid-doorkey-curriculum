# Reproducing the DoorKey curriculum experiment

The commands below run in PowerShell from the repository root. A shallow clone includes the six trained policies, raw episode records and experiment scripts.

```powershell
git clone --depth 1 https://github.com/Hengyu496/minigrid-doorkey-curriculum.git minigrid-doorkey
Set-Location minigrid-doorkey
```

The course report cites paths relative to `MiniGrid/` in the original submission ZIP. In this repository, `config.json` is under `scripts/`, episode records are under `artifacts/results/`, and tables and diagnostics are under `artifacts/analysis/`. Trajectory records and still images are under `artifacts/demo/`, and the two finished videos are under `videos/`. The Git bundle preserves the original training revision. [Configuration](../scripts/config.json) · [Training source bundle](../artifacts/source/minigrid-training.bundle)

## Environment

The recorded setup used Windows x64, Python 3.10.10, PyTorch 2.4.1+cpu, MiniGrid 3.1.0 and Stable-Baselines3 2.6.0. Each CPU training job used one Torch thread on an Intel Core i7-12700H. Checkpoints contain Python objects serialized with cloudpickle, so replay uses the recorded Python version.

**Conda.** The environment file selects Python and installs the pinned CPU packages. [Environment definition](../environment.yml)

```powershell
conda env create --file environment.yml
conda activate minigrid-doorkey
$py = 'python'
```

**Python venv.** With 64-bit Python 3.10.10 installed, the root requirements file supplies the same Python packages. Use the selected `$py` in the commands below. [Pinned packages](../requirements.txt)

```powershell
py -3.10 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py --version
& $py -m pip install -r requirements.txt
& $py -m pip check
```

## Verification, tables and frozen-policy replay

The first two commands use only the Python standard library. The results check reads the original episode CSVs, recomputes success rates within each training seed and compares the paired differences with the published tables. The package check reads the manifest and files from the working directory, so further unstaged edits to a listed file can produce a hash mismatch. [Repository manifest](../artifacts/SHA256SUMS.txt)

```powershell
& $py scripts/verify_results.py
& $py scripts/verify_package.py
```

In a Git checkout, `update_manifest.py` generates the manifest from the Git index. After staging the manifest, run `& $py scripts/update_manifest.py --check` to compare it with the staged file contents. [Repository maintenance](repository-maintenance.md)

The next commands use the experiment environment. They rebuild the paper’s main tables and learning curves, compare initialization and optimizer state across checkpoints, and verify all 1,200 original final-test episodes. The replay also scores 1,200 supplemental episodes with the same frozen checkpoints.

```powershell
& $py scripts/analyze.py
& $py scripts/check_training_controls.py
& $py scripts/check_final_policies.py
```

Outputs appear in `reproduced/analysis/`. The main files are `summary.csv`, `per_seed.csv`, `paired_deltas.csv`, `learning_curves.png`, `training_controls.csv`, `frozen_policy_replay.csv` and `sensitivity_episodes.csv`. To redraw just the development curves from the archived table, run `& $py scripts/plot_report_curves.py`. [Archived analysis](../artifacts/analysis/)

## Failure diagnostics and demonstrations

Run this block after the frozen-policy replay. It rebuilds the matched-episode counts, the four individual trajectories and their cycle checks, both demonstration videos, and the paired path figure. The demo scripts also generate start and end images alongside the traces.

```powershell
& $py scripts/diagnose.py --supplemental-episodes reproduced/analysis/sensitivity_episodes.csv
& $py scripts/make_demo.py --analysis reproduced/analysis
& $py scripts/check_case_cycles.py --traces reproduced/demo
& $py scripts/make_matched_demo.py
& $py scripts/plot_matched_paths.py --traces reproduced/demo/matched
```

The stage counts and cycle checks appear in `reproduced/analysis/diagnostics/`, the videos and traces in `reproduced/demo/`, and the figure in `reproduced/analysis/matched_paths.png`. [Stage definitions](../artifacts/analysis/diagnostics/README.md) · [Matched trajectory data](../artifacts/demo/matched/)

Both archived videos run for 40 seconds. The four-case demonstration shows two successes and two timeouts. The matched demonstration follows both policies from the same two 8×8 starting states. Each policy solves one of them. [Four-case video](../videos/DoorKey_demo.mp4) · [Matched 8×8 video](../videos/Matched_DoorKey_8x8.mp4)

## Training from scratch

The 4,000-step smoke test runs the curriculum switch at step 2,000, saves checkpoints and performs development evaluation. Training requires a new destination for each method and seed. Choose a fresh directory to repeat a run.

```powershell
& $py scripts/train_minigrid.py train --method curriculum --seed 0 --smoke --results reproduced/smoke
```

The full experiment fits three direct-training baselines and three curriculum policies. Every run saves checkpoints at step zero and at 50,000-step intervals. At one million steps it evaluates the final policy on both map sizes. On the recorded host with concurrent jobs, wall time through the last checkpoint averaged 133.1 minutes for direct training and 133.9 for the curriculum. This includes development evaluation and checkpoint writes and ends before the final tests.

```powershell
foreach ($method in 'baseline', 'curriculum') {
    foreach ($seed in 0, 1, 2) {
        & $py scripts/train_minigrid.py train --method $method --seed $seed --results reproduced/training
        if ($LASTEXITCODE -ne 0) { throw "Training failed for $method, seed $seed." }
    }
}
& $py scripts/analyze.py --results reproduced/training --output reproduced/retrained-analysis
```

Each run writes to `reproduced/training/<method>/seed_<seed>/`. Its `metadata.json` records the configuration hash, script hash, Git revision and runtime. To repeat final evaluation on a newly trained baseline, run `& $py scripts/train_minigrid.py evaluate --method baseline --seed 0 --results reproduced/training`. The original training source is preserved at commit `0d76b3f7915b15199e4f613737f909bc688e197c`. [Training source bundle](../artifacts/source/minigrid-training.bundle) · [Archived training logs](../artifacts/logs/)

To have a new run record that exact training revision, clone the bundle into a fresh directory. Copying the two training inputs preserves the bytes used in the recorded runs, regardless of Git’s local line-ending settings. Use `reproduced/training-source/train_minigrid.py` as the trainer in the commands above.

```powershell
New-Item -ItemType Directory -Path reproduced -Force | Out-Null
git clone artifacts/source/minigrid-training.bundle reproduced/training-source
if ($LASTEXITCODE -ne 0) { throw "The training-source checkout needs a fresh directory." }
Copy-Item -LiteralPath 'scripts/train_minigrid.py','scripts/config.json' -Destination 'reproduced/training-source' -ErrorAction Stop
git -C reproduced/training-source rev-parse HEAD
```

## Protocol and interpretation

- **Policy and budget.** PPO takes a local 7×7×3 symbolic observation through Farama’s 16/32/64-filter convolutional encoder with 128 output features. Both methods used eight environments × 250 transitions per rollout and minibatches of 80. The tutorial uses one environment and the SB3 defaults of 2,048 steps and minibatches of 64. At 200,000 steps both arms restart in 6×6 while retaining policy and optimizer state. The 5×5 and 6×6 timeouts are 250 and 360 steps respectively, so the warm-up changes map size and timeout together. [Training configuration](../scripts/config.json)
- **Evaluation.** Seeds 0, 1 and 2 define the three paired training runs. Each checkpoint uses the same 30 development episode seeds (100000–100029). Six final policies act deterministically on test seeds 200000–200099 on 6×6 and 300000–300099 on 8×8. Supplemental lists start at 400000 and 500000. Different episode seeds can generate the same initial state. Adjacent training seeds also share some initial worker seed values because of vector-environment rank offsets. [Raw records](../artifacts/results/) · [Episode matching](../artifacts/analysis/diagnostics/README.md#episode-matching)
- **Metrics.** Reaching the goal earns `1 − 0.9 × steps / episode limit`. Other steps yield zero. Success is the fraction of episodes reaching the goal. Median length uses each policy’s own successes. Development AUC is trapezoidal success integrated across one million training steps and divided by that budget. Time to 80% is the first recorded checkpoint reaching the threshold. The paired effect is curriculum minus baseline for each training seed, summarized by its mean and sample standard deviation. [Paired results](../artifacts/analysis/paired_deltas.csv)

## Team contributions and verification

| Team member | Contribution |
| --- | --- |
| Hengyu ZUO | Presented the DoorKey task, PPO baseline and development curves. Led technical verification by rebuilding tables, replaying frozen policies and checking trajectories. |
| Shengyi CHUNG | Presented the 5×5 warm-up and the experimental controls at the 200,000-step switch. Explained the development and final-test protocols. |
| Junliang HUANG | Explained the paired 6×6 and 8×8 results and the observed failure modes. Demonstrated two matched 8×8 episodes and discussed the limits of transfer. |

Hengyu ZUO reran all six saved policies on the 1,200 original test episodes and checked success, return, episode length and stage reached against the archived records. He then evaluated the same policies on 1,200 supplemental episodes. To verify the original 8×8 result, he matched the two policies by training seed and episode ID. Of 300 pairs, only the curriculum succeeded in 66 and only the baseline in 32. The difference of 34 successes reproduces the 11.3-percentage-point gain. [Frozen-policy replay](../artifacts/analysis/frozen_policy_replay.csv) · [Paired outcomes](../artifacts/analysis/diagnostics/paired_outcomes.csv)

## Sources and AI assistance

The team used OpenAI Codex to adapt Farama’s PPO tutorial to DoorKey and to write and debug the experiment scripts. This included checks of each seed pair’s initial policy weights and Adam’s update count across the curriculum switch. Codex launched local training and evaluation commands, helped compare per-seed and matched-episode results, produced learning curves and trajectory plots, and assisted with drafting and editing the report and slides. All three members reviewed and agreed on the division of work and the AI use described here.

The environment and implementation follow Farama’s DoorKey documentation, its training tutorial and Stable-Baselines3 PPO. [DoorKey environment](https://minigrid.farama.org/environments/minigrid/DoorKeyEnv/) · [Farama training tutorial](https://minigrid.farama.org/content/training/) · [SB3 PPO 2.6.0](https://stable-baselines3.readthedocs.io/en/v2.6.0/modules/ppo.html) · [PPO paper](https://arxiv.org/abs/1707.06347)

## Public checkpoint provenance

The released checkpoints use a generic source path in serialized Python debugging metadata. Their policy weights and optimizer files are byte-identical to the training artifacts. The repository manifest and frozen-policy fingerprints identify the files distributed here.
