"""Plot the MiniGrid report's development curves from checkpoint-level success rates."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from project_paths import ARTIFACTS, CONFIG, REPRODUCED


METHODS = {"baseline": ("Direct 6×6", "#18579B"), "curriculum": ("Curriculum", "#B8530D")}
SEEDS = {0: ("#586676", "--", "o"), 1: ("#737E89", ":", "s"), 2: ("#3D4854", "-.", "^")}


def draw_curves(curves, config, output, baseline_only=False):
    """Draw mean, sample SD and individually identifiable runs on a fixed percentage scale."""
    methods = ["baseline"] if baseline_only else list(METHODS)
    seeds = list(config["train_seeds"])
    budget = config["total_steps"]
    steps = np.arange(0, budget + 1, config["checkpoint_every"])
    x = steps / 1000
    fig, axes = plt.subplots(1, len(methods), figsize=(6.46, 2.61 if baseline_only else 2.89),
                             dpi=300, sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.103, right=0.972, bottom=0.277,
                        top=0.805 if baseline_only else 0.748, wspace=0.14)
    handles = []
    for ax, method in zip(axes[0], methods):
        title, color = METHODS[method]
        table = curves.loc[curves.method == method].pivot(index="step", columns="seed", values="success")
        if set(table.columns) != set(seeds) or not np.array_equal(table.index, steps):
            raise ValueError(f"Unexpected seeds or checkpoint steps for {method}")
        # Normalize floating-point round trips through the checkpoint CSV before plotting.
        values = np.round(table[seeds].to_numpy(dtype=float), decimals=12) * 100
        if not np.isfinite(values).all() or values.min() < 0 or values.max() > 100:
            raise ValueError(f"Invalid success rates for {method}")
        mean = values.mean(axis=1)
        sd = values.std(axis=1, ddof=1)
        ax.fill_between(x, np.maximum(0, mean - sd), np.minimum(100, mean + sd),
                        color=color, alpha=0.13, linewidth=0)
        ax.axhline(80, color="#8B9098", lw=0.65, ls="--", zorder=1)
        if method == "curriculum":
            ax.axvline(config["curriculum_switch"] / 1000, color="#6B7076", lw=0.9, ls=":")
        for j, seed in enumerate(seeds):
            gray, line, marker = SEEDS[seed]
            ax.plot(x, values[:, j], color=gray, ls=line, lw=1.00, marker=marker,
                    markevery=(j + 1, 4), markersize=3.1, markerfacecolor="white",
                    markeredgewidth=0.75)
        ax.plot(x, mean, color=color, lw=2.05, solid_capstyle="round", zorder=4)
        handles.append(Line2D([], [], color=color, lw=2.05, label=f"{title} mean"))
        ax.set_xlim(0, budget / 1000)
        ax.set_ylim(-3, 103)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xticks(np.arange(0, budget / 1000 + 1, 200 if baseline_only else 250))
        ax.tick_params(labelsize=8.4, length=3, color="#81909C", pad=2)
        ax.spines[["top", "right"]].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color("#81909C")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E3E7EB", linewidth=0.65)
        if not baseline_only:
            ax.set_title(title, fontsize=10, fontweight="bold", color=color, pad=5)
    for seed in seeds:
        gray, line, marker = SEEDS[seed]
        handles.append(Line2D([], [], color=gray, ls=line, lw=1.0, marker=marker,
                              markerfacecolor="white", markeredgewidth=0.75,
                              markersize=3.1, label=f"Seed {seed}"))
    handles.append(Patch(facecolor="#DCE2E7", edgecolor="#B8C2CB", linewidth=0.5, label="±1 SD"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.99),
               ncol=len(handles), frameon=False, fontsize=8.25, handlelength=2,
               columnspacing=0.9, handletextpad=0.4)
    axes[0, 0].set_ylabel("6×6 success (%)", fontsize=9.3, labelpad=4)
    fig.text(0.535, 0.12, "Training environment steps (thousands)", fontsize=9.3, ha="center")
    guides = "Horizontal dashes = 80% success."
    if not baseline_only:
        guides += " Vertical dots = 200k switch."
    fig.text(0.50, 0.030, f"{guides}  Each point uses 30 fixed 6×6 episodes.",
             fontsize=8.1, ha="center", color="#3D4854")
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", type=Path, default=ARTIFACTS / "analysis/learning_curves.csv")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=REPRODUCED / "analysis")
    args = parser.parse_args()
    curves = pd.read_csv(args.curves)
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    draw_curves(curves, config, args.output / "baseline_curve.png", baseline_only=True)
    draw_curves(curves, config, args.output / "learning_curves.png")
