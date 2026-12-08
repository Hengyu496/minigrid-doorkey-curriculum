"""Find and verify physical-state cycles in the four archived demonstration traces.

Step t is the state after t actions. Step count is checked separately because it
controls the timeout. The stored traces have no observation arrays; each replayed
policy image is checked against a fresh observation from the simulator.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from project_paths import ARTIFACTS, CONFIG, REPRODUCED
from train_minigrid import configure_torch, find_door, make_env, write_rows


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inspect(case, model, env, traces):
    name = case["case"]
    with (traces / (name + ".csv")).open(encoding="utf-8-sig", newline="") as handle:
        archived = list(csv.DictReader(handle))
    require(model.num_timesteps == case["checkpoint"] and len(archived) == case["steps"] + 1, name)
    observation, _ = env.reset(seed=case["episode_seed"])
    state = env.unwrapped
    door_pos = find_door(state)
    states, images, actions, probabilities = [], [], [], []
    seen = {}
    start = repeat = None
    picked = opened = crossed = terminated = truncated = False
    last_action, reward, total_return = "reset", 0.0, 0.0
    for t, row in enumerate(archived):
        pos = tuple(map(int, state.agent_pos))
        heading = int(state.agent_dir)
        carrying = state.carrying
        item = (carrying.type, carrying.color) if carrying is not None else None
        door = state.grid.get(*door_pos)
        holding_key = item is not None and item[0] == "key"
        picked |= holding_key
        opened |= door.is_open
        crossed |= pos[0] > door_pos[0]
        current = (t, *pos, heading, int(holding_key), int(door.is_open),
                   int(picked) + int(opened) + int(crossed), int(terminated), int(truncated))
        fields = ("step", "x", "y", "direction", "carrying_key", "door_is_open", "stage", "terminated", "truncated")
        require(tuple(int(row[k]) for k in fields) == current and state.step_count == t and
                last_action == row["action"] and math.isclose(reward, float(row["reward"]), abs_tol=1e-12),
                f"Archived trace mismatch in {name} at step {t}")
        require(np.array_equal(observation, state.gen_obs()["image"]), f"Observation mismatch at {name}, {t}")
        physical = (state.grid.encode().tobytes(), pos, heading, item)
        states.append(physical)
        images.append(observation.tobytes())
        if repeat is None and physical in seen:
            start, repeat = seen[physical], t
        seen.setdefault(physical, t)
        if t == case["steps"]:
            break
        require(not (terminated or truncated), f"Episode ended early in {name}")
        with torch.inference_mode():
            tensor, _ = model.policy.obs_to_tensor(observation)
            distribution = model.policy.get_distribution(tensor).distribution.probs[0]
            action = int(distribution.argmax().item())
            predicted, _ = model.predict(observation, deterministic=True)
            require(action == int(predicted), f"Policy action mismatch in {name}")
            probabilities.append(float(distribution[action].item()))
        last_action = state.actions(action).name
        actions.append(last_action)
        observation, reward, terminated, truncated, _ = env.step(action)
        total_return += float(reward)
    success = bool(case["success"])
    require(terminated == success and (success or (truncated and state.step_count == state.max_steps)) and
            math.isclose(total_return, case["return"], abs_tol=1e-12), f"Unexpected end of {name}")
    summary = dict(method=case["method"], train_seed=case["train_seed"], size=case["size"],
                   episode_seed=case["episode_seed"], end_reason="goal" if success else "timeout",
                   steps=case["steps"], first_cycle_state_step=start, first_repeat_state_step=repeat,
                   period_actions=None, distinct_positions_in_period=None, full_cycles_observed=None,
                   trailing_actions=None)
    for phase in range(2):
        summary.update({f"phase{phase}_direction": None, f"phase{phase}_action": None,
                        f"phase{phase}_argmax_probability": None})
    if repeat is not None:
        period = repeat - start
        for t in range(repeat, len(states)):
            require(states[t] == states[t - period] and images[t] == images[t - period],
                    f"Physical state or policy observation left cycle at {name}, {t}")
        for t in range(repeat, len(actions)):
            require(actions[t] == actions[t - period] and probabilities[t] == probabilities[t - period],
                    f"Policy decision left cycle at {name}, {t}")
        cycles, tail = divmod(case["steps"] - start, period)
        positions = {s[1] for s in states[start:repeat]}
        summary.update(period_actions=period, distinct_positions_in_period=len(positions),
                       full_cycles_observed=cycles, trailing_actions=tail)
        for phase in range(min(2, period)):
            t = start + phase
            summary.update({f"phase{phase}_direction": states[t][2], f"phase{phase}_action": actions[t],
                            f"phase{phase}_argmax_probability": probabilities[t]})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--results", type=Path, default=ARTIFACTS / "results")
    parser.add_argument("--traces", type=Path, default=ARTIFACTS / "demo")
    parser.add_argument("--output", type=Path, default=REPRODUCED / "analysis/diagnostics/case_cycles.csv")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    configure_torch(config)
    cases = json.loads((args.traces / "cases.json").read_text(encoding="utf-8-sig"))
    rows = []
    for case in cases:
        checkpoint = args.results / case["method"] / f"seed_{case['train_seed']}" / "checkpoints"
        model = PPO.load(checkpoint / f"step_{case['checkpoint']:07d}.zip", device="cpu")
        env = make_env(config[f"env_{case['size']}"])
        try:
            rows.append(inspect(case, model, env, args.traces))
        finally:
            env.close()
    write_rows(args.output, rows)


if __name__ == "__main__":
    main()
