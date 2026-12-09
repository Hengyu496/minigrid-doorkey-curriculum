# A smaller first room for MiniGrid DoorKey

Hengyu ZUO · Shengyi CHUNG · Junliang HUANG

DoorKey rewards an agent only when it reaches the goal beyond a locked door. This experiment tested whether a smaller first room helps PPO learn to find the key, open the door and reach the goal. Under the same one-million-step budget, the baseline trained entirely on 6×6. The curriculum spent its first 200,000 steps on 5×5 and the remaining 800,000 on 6×6.

## Demonstration videos

| Download | What to watch for |
| --- | --- |
| [Four DoorKey runs · MP4, 40 s](https://raw.githubusercontent.com/Hengyu496/minigrid-doorkey-curriculum/main/videos/DoorKey_demo.mp4) | Two agents reach the goal on 6×6. Two time out on 8×8. The overlays show the key, door and goal events. |
| [Paired 8×8 replay · MP4, 40 s](https://raw.githubusercontent.com/Hengyu496/minigrid-doorkey-curriculum/main/videos/Matched_DoorKey_8x8.mp4) | The same two policies start in the same room. The baseline succeeds on layout 300000 and the curriculum succeeds on layout 300007. |

[![Animated preview of the two policies on both 8×8 layouts](videos/matched-preview.gif)](https://raw.githubusercontent.com/Hengyu496/minigrid-doorkey-curriculum/main/videos/Matched_DoorKey_8x8.mp4)

The full-resolution recordings are in [videos/](videos/). The [case records and step traces](artifacts/demo/) identify the policies and episode seeds.

## Results

| Final test | Direct training | Curriculum | Paired gain (percentage points) |
| --- | ---: | ---: | ---: |
| 6×6 target task | 92.3 ± 0.6% | 96.3 ± 3.8% | +4.0 ± 3.5 |
| 8×8 zero-shot transfer | 37.0 ± 24.0% | 48.3 ± 9.1% | +11.3 ± 15.0 |

Each entry is a mean ± sample standard deviation across three training seeds. Each final policy faced the same 100 test episode seeds per map size. The 6×6 paired gains were +6, +6 and 0 points. On 8×8 they were −1, +7 and +28, so seed 2 accounted for most of the transfer gain. On 100 additional episode seeds per size, the gains averaged +6.3 and +9.0 points respectively, using the same six frozen policies. [Per-seed results](artifacts/analysis/per_seed.csv) · [Supplemental evaluation](artifacts/analysis/frozen_policy_replay.csv)

![Six-by-six development success over one million training steps for direct and curriculum training](artifacts/analysis/learning_curves.png)

Each checkpoint uses 30 fixed 6×6 development episodes. Gray lines trace the three training seeds. Blue shows the direct 6×6 mean and orange shows the curriculum mean. Shading spans ±1 sample standard deviation. The horizontal guide marks 80% success. The vertical guide marks the curriculum switch. [Checkpoint data](artifacts/analysis/learning_curves.csv)

## Quick verification

From the repository root, Python 3.10 can recompute the paired gains from all 12 final-test CSVs and check the archived files using only the standard library. GitHub Actions also checks that the manifest covers every tracked project file. All three checks run on pushes and pull requests. [Verification workflow](.github/workflows/verify.yml)

```powershell
python scripts/verify_results.py
python scripts/verify_package.py
```

## Reproduce the experiment

Run these PowerShell commands from the repository root. The first block installs the Windows x64 environment, replays the archived final policies on both test lists and redraws the learning curves.

```powershell
conda env create -f environment.yml
conda activate minigrid-doorkey
python scripts/check_final_policies.py
python scripts/plot_report_curves.py
```

To train a new pair of one-million-step policies for seed 0, use a fresh output directory.

```powershell
python scripts/train_minigrid.py train --method baseline --seed 0 --results reproduced/training
python scripts/train_minigrid.py train --method curriculum --seed 0 --results reproduced/training
```

The [full reproduction guide](docs/reproduction.md) includes the commands for all three seeds, rebuilding tables and videos, and the team contribution and AI-use statements. [Run configuration](scripts/config.json) · [Raw training and test records](artifacts/results/) · [Summary table](artifacts/analysis/summary.csv)


[Public checkpoint provenance](docs/reproduction.md#public-checkpoint-provenance)

## Repository contents

| Location | Contents |
| --- | --- |
| [docs/](docs/) | Reproduction instructions, team contributions and repository maintenance guides. Course report and slides are submitted separately. |
| [scripts/](scripts/) | Training, evaluation, analysis, plotting and verification commands; the fixed experiment configuration. |
| [artifacts/results/](artifacts/results/) | Six runs with 21 checkpoints each, development and final episode CSVs, metadata and timing. |
| [artifacts/analysis/](artifacts/analysis/) | Published tables, learning curves, paired outcomes and failure diagnostics. |
| [artifacts/demo/](artifacts/demo/) | Case metadata and trajectory records corresponding to the demonstrations. |
| [videos/](videos/) | Two 40-second videos and the animated preview. |
| [artifacts/source/](artifacts/source/) | Git bundle preserving the original training revision. |
| [environment.yml](environment.yml), [requirements.txt](requirements.txt) | Recorded Windows x64 / Python 3.10.10 environment. |

Recomputed outputs belong in `reproduced/`, which Git ignores. The archived experiment files remain separate from new runs. The public checkpoints retain the original policy and optimizer bytes; see the provenance section above for the serialized metadata adaptation.

[中文仓库使用与维护说明](docs/repository-guide.zh-CN.md) · [Maintaining the repository](docs/repository-maintenance.md)
