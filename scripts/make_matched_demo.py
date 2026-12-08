"""Render paired frozen policies on the first 8x8 test seed of each discordant outcome."""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from project_paths import ARTIFACTS, REPRODUCED
from make_demo import font, replay
from train_minigrid import configure_torch


METHODS = ("baseline", "curriculum")
COLORS = ("#25528a", "#a94e14")
FPS = 12
FONTS = {size: font(size, bold) for size, bold in
         ((16, False), (19, False), (20, True), (23, True), (29, True), (31, True))}


def examples(results, seed):
    tables = {m: pd.read_csv(results / m / f"seed_{seed}" / "test_8.csv")
              .set_index("episode_seed", drop=False) for m in METHODS}
    if not tables["baseline"].index.equals(tables["curriculum"].index):
        raise ValueError("The two final test lists must match")
    for left_wins in (True, False):
        matches = ((tables["baseline"].success == int(left_wins))
                   & (tables["curriculum"].success == int(not left_wins)))
        if not matches.any():
            raise ValueError("This training-seed pair lacks one of the two discordant outcomes")
        episode_seed = tables["baseline"].index[matches].min()
        yield [tables[m].loc[episode_seed] for m in METHODS]


def draw_frame(cases, traces, boards, step, part, fast):
    canvas = Image.new("RGB", (1120, 640), "#f8f8f5")
    draw = ImageDraw.Draw(canvas)
    ink, muted = "#182e39", "#3c5260"
    draw.text((28, 14), "DoorKey on the same 8×8 layout", fill=ink, font=FONTS[31])
    subtitle = (f"Pair {part}/2   |   Training seed {cases[0]['train_seed']}   |   "
                f"Evaluation seed {cases[0]['episode_seed']}   |   Frozen at 1M steps")
    draw.text((29, 59), subtitle, fill=muted, font=FONTS[19])
    draw.line((560, 98, 560, 560), fill="#d5dcda", width=2)
    for j, (case, trace, frames) in enumerate(zip(cases, traces, boards)):
        x = 28 + j * 559
        shown = min(step, case["steps"])
        row = trace[shown]
        draw.text((x, 100), METHODS[j].title(), fill=COLORS[j], font=FONTS[29])
        board = Image.fromarray(frames[shown]).resize((320, 320), Image.Resampling.NEAREST)
        canvas.paste(board, (x + 75, 151))
        if shown == case["steps"]:
            action = "Goal reached" if case["success"] else "Timed out"
            status_color = "#216642" if case["success"] else "#943f30"
        else:
            action = f"Action: {row['action']}"
            status_color = ink
        draw.text((x, 487), f"Step {shown}   |   {action}", fill=status_color, font=FONTS[23])
        milestones = ("Key picked", "Door opened", "Door crossed")
        reached = "  /  ".join(milestones[:row["stage"]]) if row["stage"] else "No milestone yet"
        draw.text((x, 530), reached, fill=muted, font=FONTS[19])
    draw.line((28, 568, 1092, 568), fill="#c5ceca", width=2)
    label = "Time compressed to show the timeout" if fast else "Both policies advance on the same step clock"
    draw.text((28, 585), label, fill=ink, font=FONTS[20])
    draw.text((28, 614), "Full maps shown for diagnosis. Each policy sees only its local 7×7 observation.",
              fill=muted, font=FONTS[16])
    return np.asarray(canvas)


def make(config_path, results, out):
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    configure_torch(config)
    traces_dir = out / "matched"
    traces_dir.mkdir(parents=True, exist_ok=True)
    all_cases = []
    video = out / "Matched_DoorKey_8x8.mp4"
    with imageio.get_writer(video, fps=FPS, codec="libx264", pixelformat="yuv420p",
                            output_params=["-movflags", "+faststart"]) as writer:
        for part, pair in enumerate(examples(results, config["train_seeds"][0]), start=1):
            playbacks = [replay(row, config, results, traces_dir, 2 * part - 1 + j)
                         for j, row in enumerate(pair)]
            cases, boards, traces = zip(*playbacks)
            if not np.array_equal(boards[0][0], boards[1][0]):
                raise ValueError("Paired video must start from the same state")
            last = max(case["steps"] for case in cases)
            steps = np.concatenate((np.zeros(FPS), np.linspace(0, 30, 10 * FPS),
                                    np.linspace(31, last, 6 * FPS), np.full(3 * FPS, last)))
            for frame_index, step in enumerate(np.rint(steps).astype(int)):
                writer.append_data(draw_frame(cases, traces, boards, step, part,
                                              fast=frame_index >= 11 * FPS))
            all_cases.extend(cases)
    (traces_dir / "cases.json").write_text(json.dumps(all_cases, indent=2), encoding="utf-8")
    print(f"{video}: {2 * 20} s at {FPS} fps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--results", type=Path, default=ARTIFACTS / "results")
    parser.add_argument("--output", type=Path, default=REPRODUCED / "demo")
    args = parser.parse_args()
    make(args.config, args.results, args.output)
