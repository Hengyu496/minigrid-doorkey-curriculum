import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import gymnasium as gym
import minigrid  # Registers MiniGrid environments
import numpy as np
import torch
from minigrid.wrappers import ImgObsWrapper
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv
from torch import nn


class MinigridFeaturesExtractor(BaseFeaturesExtractor):
    """CNN from the Farama MiniGrid SB3 tutorial, with its 128-feature setting."""

    def __init__(self, observation_space, features_dim=128):
        super().__init__(observation_space, features_dim)
        channels, height, width = observation_space.shape
        self.cnn = nn.Sequential(
            nn.Conv2d(channels, 16, 2), nn.ReLU(),
            nn.Conv2d(16, 32, 2), nn.ReLU(),
            nn.Conv2d(32, 64, 2), nn.ReLU(), nn.Flatten(),
        )
        self.linear = nn.Sequential(
            nn.Linear(64 * (height - 3) * (width - 3), features_dim), nn.ReLU()
        )

    def forward(self, observations):
        return self.linear(self.cnn(observations))


def make_env(env_id, **kwargs):
    return ImgObsWrapper(gym.make(env_id, **kwargs))


def configure_torch(config):
    torch.set_num_threads(config["torch_threads"])
    torch.set_num_interop_threads(1)


def evaluate(model, env_id, seeds):
    """Deterministic independent episodes, batched for inference only."""
    envs = [make_env(env_id) for _ in seeds]
    try:
        observations = [env.reset(seed=seed)[0] for env, seed in zip(envs, seeds)]
        returns = np.zeros(len(seeds))
        lengths = np.zeros(len(seeds), dtype=int)
        picked = [False] * len(seeds)
        opened = [False] * len(seeds)
        crossed = [False] * len(seeds)
        door_data = [find_door(env.unwrapped) for env in envs]
        active = list(range(len(seeds)))
        rows = [None] * len(seeds)
        while active:
            actions, _ = model.predict(np.stack([observations[i] for i in active]), deterministic=True)
            next_active = []
            for i, action in zip(active, actions):
                env = envs[i]
                state = env.unwrapped
                obs, reward, terminated, truncated, _ = env.step(int(action))
                door_x, door_y = door_data[i]
                picked[i] |= state.carrying is not None and state.carrying.type == "key"
                opened[i] |= state.grid.get(door_x, door_y).is_open
                crossed[i] |= bool(state.agent_pos[0] > door_x)
                returns[i] += reward
                lengths[i] += 1
                if terminated or truncated:
                    success = state.grid.get(*state.agent_pos).type == "goal" if reward > 0 else False
                    assert success == bool(terminated and reward > 0)
                    rows[i] = {
                        "episode_seed": seeds[i], "success": int(success),
                        "return": float(returns[i]), "length": int(lengths[i]),
                        "terminated": int(terminated), "truncated": int(truncated),
                        "picked_key": int(picked[i]), "opened_door": int(opened[i]),
                        "crossed_door": int(crossed[i]),
                    }
                else:
                    observations[i] = obs
                    next_active.append(i)
            active = next_active
        return rows
    finally:
        for env in envs:
            env.close()


def find_door(state):
    return next(
        (x, y) for x in range(state.width) for y in range(state.height)
        if (obj := state.grid.get(x, y)) is not None and obj.type == "door"
    )


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def capture_metadata(config_path, mode, seed, smoke):
    source = Path(__file__).resolve()
    try:
        git_commit = subprocess.check_output(
            ["git", "-C", str(source.parent), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        git_commit = None
    packages = [
        "minigrid", "gymnasium", "stable-baselines3", "numpy",
        "pygame-ce", "cloudpickle", "Farama-Notifications", "pandas", "matplotlib",
        "Pillow", "imageio", "imageio-ffmpeg",
    ]
    cpu = platform.processor()
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return {
        "method": mode, "seed": seed, "smoke": smoke,
        "python": sys.version.split()[0], "os": platform.platform(), "processor": cpu,
        "logical_cpus": os.cpu_count(), "torch_build": torch.__version__, "device": "cpu",
        "packages": {name: importlib.metadata.version(name) for name in packages},
        "code_commit": git_commit,
        "train_script_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
    }


def train(args, config):
    if args.seed not in config["train_seeds"]:
        raise ValueError("Choose one of the configured training seeds.")
    configure_torch(config)
    interval = 2000 if args.smoke else config["checkpoint_every"]
    total = 2 * interval if args.smoke else config["total_steps"]
    switch = interval if args.smoke else config["curriculum_switch"]
    rollout = config["n_envs"] * config["ppo"]["n_steps"]
    if interval % rollout or total % interval or switch % interval or not 0 < switch < total:
        raise ValueError("Align checkpoint, switch, and budget steps with complete PPO rollouts.")
    root = args.results / args.method / f"seed_{args.seed}"
    root.mkdir(parents=True, exist_ok=False)
    checkpoints = root / "checkpoints"
    checkpoints.mkdir()
    metadata = capture_metadata(args.config, args.method, args.seed, args.smoke)
    metadata["effective_config"] = config
    metadata["actual_budget"] = total
    metadata["actual_checkpoint_every"] = interval
    metadata["actual_switch"] = switch
    (root / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    def training_env(phase, env_id):
        return DummyVecEnv([
            lambda rank=rank: Monitor(
                make_env(env_id), filename=str(root / f"phase{phase}_env{rank}.monitor.csv")
            )
            for rank in range(config["n_envs"])
        ])

    def development_eval(step):
        count = 4 if args.smoke else config["dev_episodes"]
        first = config["dev_seed_start"]
        rows = evaluate(model, config["env_6"], list(range(first, first + count)))
        for row in rows:
            row.update(method=args.method, train_seed=args.seed, checkpoint=step, split="dev6")
        write_rows(root / f"dev_{step:07d}.csv", rows)
        return np.mean([row["success"] for row in rows])

    initial_env_id = config["env_5"] if args.method == "curriculum" else config["env_6"]
    env = training_env(1, initial_env_id)
    try:
        model = PPO(
            "CnnPolicy", env, seed=args.seed, device="cpu",
            policy_kwargs=dict(features_extractor_class=MinigridFeaturesExtractor,
                               features_extractor_kwargs={"features_dim": config["policy_kwargs"]["features_dim"]},
                               normalize_images=config["policy_kwargs"]["normalize_images"]),
            **config["ppo"],
        )
        learning_seconds = 0.0
        started = perf_counter()
        for step in range(0, total + 1, interval):
            if step > 0:
                tick = perf_counter()
                if step - interval == switch:
                    next_env = training_env(2, config["env_6"])
                    model.set_env(next_env, force_reset=True)
                    env.close()
                    env = next_env
                    env.seed(args.seed + config["phase_two_seed_offset"])
                model.learn(total_timesteps=interval, reset_num_timesteps=(step == interval))
                learning_seconds += perf_counter() - tick
            assert model.num_timesteps == step
            model.save(checkpoints / f"step_{step:07d}.zip")
            rate = development_eval(step)
            timing = {
                "latest_step": step, "success_dev6": float(rate),
                "training_seconds": learning_seconds,
                "wall_seconds_with_checkpoint_eval": perf_counter() - started,
            }
            (root / "timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
            print(f"{args.method} seed={args.seed} step={step} dev6={rate:.3f} "
                  f"train_s={learning_seconds:.1f} elapsed_s={timing['wall_seconds_with_checkpoint_eval']:.1f}",
                  flush=True)
        if not args.smoke:
            final_eval(args, config, model)
    finally:
        env.close()


def final_eval(args, config, model=None):
    root = args.results / args.method / f"seed_{args.seed}"
    step = config["total_steps"]
    if model is None:
        configure_torch(config)
        model = PPO.load(root / "checkpoints" / f"step_{step:07d}.zip", device="cpu")
    assert model.num_timesteps == step
    for size in (6, 8):
        first = config[f"test_{size}_seed_start"]
        rows = evaluate(model, config[f"env_{size}"], list(range(first, first + config["test_episodes"])))
        for row in rows:
            row.update(method=args.method, train_seed=args.seed, checkpoint=step, split=f"test{size}")
        write_rows(root / f"test_{size}.csv", rows)
        print(f"{args.method} seed={args.seed} final {size}x{size}: "
              f"{sum(row['success'] for row in rows)}/{len(rows)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "evaluate"])
    parser.add_argument("--method", required=True, choices=["baseline", "curriculum"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--smoke", action="store_true", help="4k-step plumbing check only")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if args.command == "train":
        train(args, config)
    else:
        final_eval(args, config)


if __name__ == "__main__":
    main()
