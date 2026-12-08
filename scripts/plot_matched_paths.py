"""Plot the recorded positions of the two policies on both paired video layouts."""
import argparse
import csv
import json
from pathlib import Path

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import minigrid  # Registers the environment.

from project_paths import ARTIFACTS, REPRODUCED


COLORS = {"baseline": "#245889", "curriculum": "#9f4b18"}


def draw_case(ax, env, case, traces_dir):
    env.reset(seed=case["episode_seed"])
    state = env.unwrapped
    with (traces_dir / (case["case"] + ".csv")).open(newline="") as file:
        rows = list(csv.DictReader(file))
    positions = [(int(r["x"]), int(r["y"])) for r in rows]
    if positions[0] != tuple(state.agent_pos) or len(positions) != case["steps"] + 1:
        raise ValueError("Trace does not match its recorded starting point or length")
    labels = {"key": ("K", "#f7d365"), "door": ("D", "#eec180"), "goal": ("G", "#a2d4ab")}
    for x in range(state.width):
        for y in range(state.height):
            obj = state.grid.get(x, y)
            kind = obj.type if obj else "floor"
            fill = "#727d83" if kind == "wall" else labels.get(kind, ("", "#fbfaf5"))[1]
            ax.add_patch(Rectangle((x - .5, y - .5), 1, 1, facecolor=fill,
                                   edgecolor="#d8dbd8", linewidth=.28))
            if kind in labels:
                ax.text(x - .39, y - .05, labels[kind][0], fontsize=7, weight="bold",
                        color="#152b33", zorder=4)
    color = COLORS[case["method"]]
    ax.plot(*zip(*positions), color=color, linewidth=2.5, zorder=2, solid_capstyle="round")
    ax.plot(*positions[0], linestyle="none", marker="o", ms=6, mew=1.5,
            markeredgecolor=color, markerfacecolor="white", zorder=3)
    ax.plot(*positions[-1], linestyle="none", marker="x", ms=7, mew=1.8, color="#222328", zorder=5)
    outcome = "Goal" if case["success"] else "Timeout"
    ax.set_title(f"{case['episode_seed']} · {case['method'].title()}\n{outcome}, {case['steps']} steps",
                 color="#173044", fontsize=10, pad=3)
    ax.set(xlim=(-.5, state.width - .5), ylim=(state.height - .5, -.5), aspect="equal")
    ax.axis("off")


def plot(traces_dir, output):
    cases = json.loads((traces_dir / "cases.json").read_text())
    if len(cases) != 4 or any(c["size"] != 8 for c in cases):
        raise ValueError("Expected four matched 8x8 traces")
    fig, axs = plt.subplots(1, 4, figsize=(8.2, 2.8))
    env = gym.make("MiniGrid-DoorKey-8x8-v0")
    try:
        for ax, case in zip(axs, cases):
            draw_case(ax, env, case, traces_dir)
        fig.subplots_adjust(left=.01, right=.99, top=.82, bottom=.19, wspace=.08)
        handles = [Line2D([], [], color=color, lw=2.5, label=f"{method.title()} path")
                   for method, color in COLORS.items()]
        handles.extend([
            Line2D([], [], ls="none", marker="o", mec="#283746", mfc="white", label="Start"),
            Line2D([], [], ls="none", marker="x", color="#222328", label="End"),
        ])
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .073),
                   ncol=4, frameon=False, fontsize=9, handlelength=1.9, columnspacing=1.8)
        fig.text(.5, .035, "K = key     D = door     G = goal     |     Repeated positions overlap.     "
                 "Source: demo/matched/ (training seed 0).", ha="center", fontsize=8.5)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=240, facecolor="white", bbox_inches="tight", pad_inches=.035)
    finally:
        env.close()
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traces", type=Path, default=ARTIFACTS / "demo/matched")
    p.add_argument("--output", type=Path, default=REPRODUCED / "analysis/matched_paths.png")
    args = p.parse_args()
    plot(args.traces, args.output)
