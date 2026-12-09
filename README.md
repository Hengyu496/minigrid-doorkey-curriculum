# A smaller first room for MiniGrid DoorKey

Hengyu ZUO · Shengyi CHUNG · Junliang HUANG

[Research report (PDF)](docs/report.pdf) · [Editable report (Word)](docs/report.docx) · [Presentation (PowerPoint)](docs/slides.pptx) · [Matched-policy replay (40-second video)](artifacts/demo/Matched_DoorKey_8x8.mp4)

DoorKey rewards an agent only when it reaches the goal beyond a locked door. This experiment tested whether a smaller first room helps PPO learn to find the key, open the door and reach the goal. Under the same one-million-step budget, the baseline trained entirely on 6×6. The curriculum spent its first 200,000 steps on 5×5 and the remaining 800,000 on 6×6.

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

The recorded environment used Windows x64, Python 3.10.10 and CPU PyTorch 2.4.1. The reproduction guide covers installation, frozen-policy evaluation, figure and video generation, a 4,000-step smoke test, and training all six policies. [Environment setup](docs/reproduction.md#environment) · [Reproduction guide](docs/reproduction.md) · [Training and test records](artifacts/results/) · [Experiment configuration](scripts/config.json)

[Public checkpoint provenance](docs/reproduction.md#public-checkpoint-provenance)

## Repository contents

| Location | Contents |
| --- | --- |
| [docs/](docs/) | Report, presentation, reproduction instructions and repository maintenance guide. |
| [scripts/](scripts/) | Training, evaluation, analysis, plotting and verification commands; the fixed experiment configuration. |
| [artifacts/results/](artifacts/results/) | Six runs with 21 checkpoints each, development and final episode CSVs, metadata and timing. |
| [artifacts/analysis/](artifacts/analysis/) | Published tables, learning curves, paired outcomes and failure diagnostics. |
| [artifacts/demo/](artifacts/demo/) | Two 40-second videos and the corresponding trajectory records. |
| [artifacts/source/](artifacts/source/) | Git bundle preserving the original training revision. |
| [environment.yml](environment.yml), [requirements.txt](requirements.txt) | Recorded Windows x64 / Python 3.10.10 environment. |

Recomputed outputs belong in `reproduced/`, which Git ignores. The archived experiment files remain separate from new runs. The public checkpoints retain the original policy and optimizer bytes; see the provenance section above for the serialized metadata adaptation.

[中文仓库使用与维护说明](docs/repository-guide.zh-CN.md) · [Maintaining the repository](docs/repository-maintenance.md)
