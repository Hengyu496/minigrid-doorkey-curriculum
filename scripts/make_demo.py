"""Replay four deterministic held-out episodes and save their evidence."""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO

from project_paths import ARTIFACTS, REPRODUCED
from train_minigrid import configure_torch, find_door, make_env, write_rows

METHODS = ("baseline", "curriculum")
STAGES = ("Find the key", "Unlock the door", "Cross the door", "Reach the goal")


def choose_examples(episodes):
    examples = []
    primary = episodes[episodes.split.str.startswith("test")]
    if primary.empty:
        primary = episodes[episodes.checkpoint == episodes.checkpoint.max()]
    for method in METHODS:
        query = primary[primary.method == method]
        successes = query[query.success == 1].sort_values(["split", "train_seed", "episode_seed"])
        if len(successes):
            subset = successes[successes.split == successes.iloc[0].split]
            chosen = {int(row.episode_seed) for row in examples}
            different = subset[~subset.episode_seed.isin(chosen)]
            if not different.empty:
                subset = different
            mid = subset.length.median()
            examples.append(subset.loc[(subset.length - mid).abs().idxmin()])
    used_stages = set()
    for method in METHODS:
        query = primary[primary.method == method]
        failures = query[query.success == 0].copy()
        if len(failures):
            failures["stage"] = failures.picked_key + failures.opened_door + failures.crossed_door
            stages = list(failures.stage.value_counts().index)
            stage = next((stage for stage in stages if stage not in used_stages), stages[0])
            used_stages.add(stage)
            subset = failures[failures.stage == stage].sort_values(
                ["split", "train_seed", "episode_seed"], ascending=[False, True, True]
            )
            examples.append(subset.iloc[0])
    for outcome in (1, 0):
        needed = 2 - sum(int(row.success) == outcome for row in examples)
        if not needed:
            continue
        for _, row in episodes[(episodes.success == outcome) &
                            (episodes.split.str.startswith("test") | (episodes.checkpoint > 0))].iterrows():
            identity = (row.method, row.train_seed, row.split, row.checkpoint, row.episode_seed)
            if any(identity == (x.method, x.train_seed, x.split, x.checkpoint, x.episode_seed)
                   for x in examples):
                continue
            examples.append(row)
            needed -= 1
            if not needed:
                break
        if needed:
            raise ValueError(f"Could not find two observed trajectories with success={outcome}.")
    return sorted(examples, key=lambda row: (-row.success, row.method, row.train_seed))


def replay(row, config, root, out, i):
    size = int(row.split[-1])
    step = int(row.checkpoint)
    model = PPO.load(root / row.method / f"seed_{row.train_seed}" / "checkpoints" /
                     f"step_{step:07d}.zip", device="cpu")
    env = make_env(config[f"env_{size}"], render_mode="rgb_array")
    frames, trace, total = [], [], 0.0
    key_picked = door_opened = door_crossed = False
    try:
        obs, _ = env.reset(seed=int(row.episode_seed))
        state = env.unwrapped
        door_x, door_y = find_door(state)
        name = f"case_{i}_{row.method}_{row.split}_e{row.episode_seed}"
        action_name = "reset"
        reward = 0.0
        terminated = truncated = False
        while True:
            x, y = state.agent_pos
            carrying = state.carrying is not None and state.carrying.type == "key"
            is_open = state.grid.get(door_x, door_y).is_open
            key_picked |= carrying
            door_opened |= is_open
            door_crossed |= bool(x > door_x)
            stage = int(key_picked) + int(door_opened) + int(door_crossed)
            trace.append(dict(step=state.step_count, action=action_name, x=int(x), y=int(y),
                              direction=int(state.agent_dir), carrying_key=int(carrying),
                              door_is_open=int(is_open), stage=stage, reward=reward,
                              terminated=int(terminated), truncated=int(truncated)))
            frames.append(env.render())
            if terminated or truncated:
                break
            action, _ = model.predict(obs, deterministic=True)
            action_name = state.actions(int(action)).name
            obs, reward, terminated, truncated, _ = env.step(int(action))
            total += reward
        assert len(trace) - 1 == row.length and np.isclose(total, row["return"]), name
        assert int(terminated and reward > 0) == row.success, name
        write_rows(out / f"{name}.csv", trace)
        timed = {"steps": len(trace) - 1, "stage": stage,
                 "case": name, "method": row.method, "train_seed": int(row.train_seed),
                 "split": row.split, "size": size, "checkpoint": step,
                 "episode_seed": int(row.episode_seed), "success": int(row.success),
                 "return": total, "last_actions": [t["action"] for t in trace[-12:]],
                 "last_unique_positions": len({(t["x"], t["y"]) for t in trace[-30:]}),
                 "first_stage_steps": [
                     next((t["step"] for t in trace if t["stage"] >= s), None) for s in (1, 2, 3)
                 ]}
        for suffix, j in (("start", 0), ("end", len(frames) - 1)):
            Image.fromarray(frames[j]).save(out / f"{name}_{suffix}.png")
        return timed, frames, trace
    finally:
        env.close()


def font(size, bold=False):
    for name in (("arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else ("arial.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def video_frame(image, case, state, number):
    canvas = Image.new("RGB", (896, 512), "#f3f5f7")
    draw = ImageDraw.Draw(canvas)
    board = Image.fromarray(image).resize((368, 368), Image.Resampling.NEAREST)
    canvas.paste(board, (36, 78))
    fg, sub = "#182337", "#41526a"
    title = "Success" if case["success"] else "Failure"
    color = "#157347" if case["success"] else "#a23e25"
    draw.text((36, 25), f"DoorKey rollout {number}   /   {title}", fill=color, font=font(28, True))
    x = 435
    draw.text((x, 100), f'{case["method"].title()}   {case["size"]}×{case["size"]}', fill=fg, font=font(32, True))
    draw.text((x, 149), f'Train seed {case["train_seed"]}   Episode seed {case["episode_seed"]}',
              fill=sub, font=font(21))
    draw.text((x, 180), f'{case["split"]}   ·   {case["checkpoint"]:,} training steps', fill=sub, font=font(20))
    draw.text((x, 232), f'Step {state["step"]} / {case["steps"]}   ·   {state["action"]}', fill=fg, font=font(22))
    for j, text in enumerate(("Key picked", "Door opened", "Door crossed")):
        fill = "#157347" if j < state["stage"] else sub
        draw.text((x, 279 + 30*j), f"{'[x]' if j < state['stage'] else '[ ]'}  {text}", fill=fill, font=font(20))
    if state["step"] == case["steps"]:
        outcome = "Goal reached" if case["success"] else f'Timed out · {STAGES[case["stage"]]}'
        draw.text((x, 392), outcome, fill=color, font=font(23, True))
    draw.text((36, 466), "Full simulator view for diagnosis. The policy used only its 7×7 observation.",
              fill=sub, font=font(19))
    return np.asarray(canvas)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    p.add_argument("--results", type=Path, default=ARTIFACTS / "results")
    p.add_argument("--analysis", type=Path, default=ARTIFACTS / "analysis")
    p.add_argument("--output", type=Path, default=REPRODUCED / "demo")
    args = p.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    configure_torch(config)
    rows = choose_examples(pd.read_csv(args.analysis / "episodes.csv"))
    args.output.mkdir(parents=True, exist_ok=True)
    cases = []
    fps = 12
    with imageio.get_writer(args.output / "DoorKey_demo.mp4", fps=fps, codec="libx264",
                            pixelformat="yuv420p", macro_block_size=16) as writer:
        for i, row in enumerate(rows, 1):
            case, frames, trace = replay(row, config, args.results, args.output, i)
            cases.append(case)
            for j in np.rint(np.linspace(0, len(trace) - 1, 8 * fps)).astype(int):
                writer.append_data(video_frame(frames[j], case, trace[j], i))
            ending = video_frame(frames[-1], case, trace[-1], i)
            for _ in range(2 * fps):
                writer.append_data(ending)
    (args.output / "cases.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()


