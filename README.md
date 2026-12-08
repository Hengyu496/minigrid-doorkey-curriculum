# A smaller first room for MiniGrid DoorKey

Hengyu ZUO · Shengyi CHUNG · Junliang HUANG

In DoorKey, an agent must find the key, unlock the door and reach the goal using a local 7×7 observation. Only the goal earns a reward. This AIAA 4220 project tested whether starting in a smaller room improves final success on the 6×6 task. The baseline trained PPO directly on 6×6 for one million environment steps. The curriculum spent 200,000 steps on 5×5 and the remaining 800,000 on 6×6, with the same CNN, optimizer settings and total budget.

## Final success across three training seeds

| Test | Direct training | Curriculum | Paired gain (percentage points) |
| --- | ---: | ---: | ---: |
| 6×6 target task | 92.3 ± 0.6% | 96.3 ± 3.8% | +4.0 ± 3.5 |
| 8×8 zero-shot transfer | 37.0 ± 24.0% | 48.3 ± 9.1% | +11.3 ± 15.0 |

Entries are means ± sample standard deviations across training seeds 0, 1 and 2. Each frozen policy faced the same 100 test episode seeds per map size. Subtracting baseline success from curriculum success within each seed gave gains of +6, +6 and 0 points on 6×6. On 8×8 the changes were −1, +7 and +28 points, so most of the transfer gain came from seed 2. [Per-seed results](MiniGrid/analysis/per_seed.csv) · [Paired differences](MiniGrid/analysis/paired_deltas.csv)

A supplemental evaluation used 100 additional episode seeds per map size. The mean gains were +6.3 points on 6×6 and +9.0 on 8×8. Both evaluations used the same six frozen policies, so the number of training-seed pairs remained three. [Supplemental results](MiniGrid/analysis/frozen_policy_replay.csv)

![Development success at successive checkpoints for direct and curriculum training](MiniGrid/analysis/learning_curves.png)

Each point uses 30 fixed 6×6 development episodes. Gray lines trace individual training seeds. The blue and orange lines show the method means, with shading for ±1 sample standard deviation clipped to 0–100%. The horizontal guide marks 80% success and the vertical guide marks the curriculum switch. Despite the higher final test mean, only seed 1 reached 80% development success earlier with the curriculum. [Checkpoint data](MiniGrid/analysis/learning_curves.csv)

## Repository and environment

The experiment ran on Windows x64 with Python 3.10.10, CPU PyTorch 2.4.1, MiniGrid 3.1.0 and Stable-Baselines3 2.6.0. The following PowerShell commands use the repository root as the working directory.

```powershell
git clone --depth 1 https://github.com/Hengyu496/minigrid-doorkey-curriculum.git minigrid-doorkey
Set-Location minigrid-doorkey
```

**Quick result check.** With Python 3.10, the first command recalculates success rates and paired gains from the 12 final-test CSVs and compares them with the archived tables. The second verifies the file checksums. Both use only the Python standard library. GitHub Actions runs both checks on pushes and pull requests. [Verification workflow](.github/workflows/verify.yml)

```powershell
python scripts/verify_results.py
python MiniGrid/verify_package.py
```

**Conda.** The environment file installs the recorded Python version and CPU dependencies.

```powershell
conda env create --file environment.yml
conda activate minigrid-doorkey
$py = 'python'
```

**Python venv.** With 64-bit Python 3.10.10 installed, the root requirements file installs the same Python packages. The remaining commands use the interpreter selected in either setup.

```powershell
py -3.10 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py --version
& $py -m pip install -r requirements.txt
& $py -m pip check
```

## Reproduction from archived checkpoints

The following commands rebuild the tables and learning curves from episode records, check the training controls, and replay the six frozen policies. The replay compares 1,200 original test episodes with the archived records and scores another 1,200 episodes on supplemental seed lists.

```powershell
& $py MiniGrid/analyze.py --results MiniGrid/results --output reproduced/analysis
& $py MiniGrid/check_training_controls.py --results MiniGrid/results --output reproduced/analysis/training_controls.csv
& $py MiniGrid/check_final_policies.py --results MiniGrid/results --output reproduced/analysis
```

In `reproduced/analysis/`, `summary.csv` contains the method means, `learning_curves.png` is the figure above, and `frozen_policy_replay.csv` records the policy-level replay checks. The detailed workflow also rebuilds trajectory diagnostics, figures and videos. [Full reproduction commands](MiniGrid/README.md#reproduce-using-the-archived-models)

## Training from scratch

The 4,000-step smoke run exercises both curriculum stages, checkpoint saving and development evaluation. Use a fresh output directory for each attempt.

```powershell
& $py MiniGrid/train_minigrid.py train --method curriculum --seed 0 --smoke --results reproduced/smoke
```

The full experiment fits six policies. Each run saves checkpoints every 50,000 steps and evaluates the final policy on both map sizes. On the recorded Intel Core i7-12700H, wall time through the last checkpoint averaged about 133 minutes per baseline run and 134 per curriculum run with jobs sharing the CPU.

```powershell
foreach ($method in 'baseline', 'curriculum') {
    foreach ($seed in 0, 1, 2) {
        & $py MiniGrid/train_minigrid.py train --method $method --seed $seed --results reproduced/training
        if ($LASTEXITCODE -ne 0) { throw "Training failed for $method, seed $seed." }
    }
}
& $py MiniGrid/analyze.py --results reproduced/training --output reproduced/retrained-analysis
```

New checkpoints and episode logs appear under `reproduced/training/<method>/seed_<seed>/`. The archived training revision is `0d76b3f`. [Training configuration](MiniGrid/config.json) · [Original source checkout](MiniGrid/README.md#retrain-from-scratch)

## Data, report and demonstration

| Material | Contents |
| --- | --- |
| [Training and test records](MiniGrid/results/) | Six run directories with checkpoints, training logs, development records and final episode CSVs. |
| [Analysis](MiniGrid/analysis/) · [Failure diagnostics](MiniGrid/analysis/diagnostics/README.md) | Aggregate results, matched outcomes and the stages at which episodes ended. |
| [Matched replay, 40 seconds](MiniGrid/demo/Matched_DoorKey_8x8.mp4) · [Episode paths](MiniGrid/analysis/matched_paths.png) | Both policies face the same two 8×8 starts. Each succeeds on a different start. |
| [Report (PDF)](AIAA4220_MiniGrid_Report_Final.pdf) · [Word](AIAA4220_MiniGrid_Report_Final.docx) | Experimental design, paired results, limitations and contribution disclosure. |
| [Slides (PDF)](AIAA4220_MiniGrid_Presentation_Final.pdf) · [PowerPoint](AIAA4220_MiniGrid_Presentation_Final.pptx) | Team presentation and supporting results. The PowerPoint includes the replay. |

The baseline adapts Farama’s training example to DoorKey using the Stable-Baselines3 implementation of PPO. [DoorKey environment](https://minigrid.farama.org/environments/minigrid/DoorKeyEnv/) · [Farama training tutorial](https://minigrid.farama.org/content/training/) · [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/v2.6.0/modules/ppo.html) · [PPO paper](https://arxiv.org/abs/1707.06347)

## Public archive

The report and slides retain the authors’ names and omit their student numbers. The released checkpoints use a generic source path in serialized Python debugging metadata. Their policy weights and optimizer files are byte-identical to the training artifacts. The experiment manifest and frozen-policy fingerprints identify the files distributed here.
