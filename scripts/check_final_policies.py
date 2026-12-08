"""Replay the original final tests and score the same frozen policies on two new seed lists."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from project_paths import ARTIFACTS, REPRODUCED
from train_minigrid import configure_torch, evaluate, make_env, write_rows


# Chosen before scoring the frozen policies. These lists supplement the primary tests.
EXTRA_SEED_START = {6: 400000, 8: 500000}
EPISODE_FIELDS = ("episode_seed", "success", "length", "terminated", "truncated",
                  "picked_key", "opened_door", "crossed_door")


def check_replay(original_file, replay):
    with original_file.open(newline="", encoding="utf-8-sig") as stream:
        primary = list(csv.DictReader(stream))
    if len(primary) != len(replay):
        raise ValueError(f"Episode count mismatch: {original_file}")
    for saved, observed in zip(primary, replay):
        for field in EPISODE_FIELDS:
            if int(saved[field]) != observed[field]:
                raise ValueError(f"{original_file}, seed {saved['episode_seed']}, {field}")
        if not np.isclose(float(saved["return"]), observed["return"], rtol=0, atol=1e-10):
            raise ValueError(f"Return mismatch: {original_file}, seed {saved['episode_seed']}")


def verify_environment(env_id, size):
    env = make_env(env_id)
    try:
        obs, _ = env.reset(seed=0)
        if (env.spec.id, env.unwrapped.width, env.unwrapped.height) != (env_id, size, size):
            raise ValueError(f"Environment does not match {env_id} at size {size}")
        if obs.shape != (7, 7, 3) or env.action_space.n != 7:
            raise ValueError("Unexpected MiniGrid observation or actions")
    finally:
        env.close()


def audit(results, config_path, out):
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    configure_torch(config)
    frozen_step = config["total_steps"]
    summaries, new_episodes = [], []
    for size in EXTRA_SEED_START:
        verify_environment(config[f"env_{size}"], size)
    for method in ("baseline", "curriculum"):
        for seed in config["train_seeds"]:
            run = results / method / f"seed_{seed}"
            checkpoint = run / "checkpoints" / f"step_{frozen_step:07d}.zip"
            fingerprint = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            model = PPO.load(checkpoint, device="cpu")
            if model.num_timesteps != frozen_step or tuple(model.observation_space.shape) != (3, 7, 7):
                raise ValueError(f"Unexpected saved policy: {checkpoint}")
            for size, fresh_start in EXTRA_SEED_START.items():
                env_id = config[f"env_{size}"]
                old_start = config[f"test_{size}_seed_start"]
                count = config["test_episodes"]
                original = evaluate(model, env_id, list(range(old_start, old_start + count)))
                check_replay(run / f"test_{size}.csv", original)
                fresh = evaluate(model, env_id, list(range(fresh_start, fresh_start + count)))
                for row in fresh:
                    row.update(method=method, train_seed=seed, checkpoint=frozen_step,
                               split=f"sensitivity{size}", env_id=env_id)
                new_episodes.extend(fresh)
                summaries.append(dict(method=method, train_seed=seed, size=size,
                                      checkpoint_sha256=fingerprint, primary_episodes_verified=count,
                                      primary_successes=sum(r["success"] for r in original),
                                      new_seed_start=fresh_start, new_seed_count=count,
                                      new_list_successes=sum(r["success"] for r in fresh)))
                print(method, seed, size, summaries[-1]["primary_successes"],
                      summaries[-1]["new_list_successes"], flush=True)
    write_rows(out / "frozen_policy_replay.csv", summaries)
    write_rows(out / "sensitivity_episodes.csv", new_episodes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ARTIFACTS / "results")
    parser.add_argument("--output", type=Path, default=REPRODUCED / "analysis")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    args = parser.parse_args()
    audit(args.results, args.config, args.output)
