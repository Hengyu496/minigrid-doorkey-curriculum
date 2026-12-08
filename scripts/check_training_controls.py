"""Check initialization and update counts in the project's local SB3 checkpoints."""
import argparse
import csv
import io
import json
import math
import zipfile
from pathlib import Path

import torch

from project_paths import ARTIFACTS, CONFIG, REPRODUCED


METHODS = ("baseline", "curriculum")


def load_weights(archive, member):
    return torch.load(io.BytesIO(archive.read(member)), map_location="cpu", weights_only=True)


def audit(results, config):
    ppo = config["ppo"]
    rollout = config["n_envs"] * ppo["n_steps"]
    batches = math.ceil(rollout / ppo["batch_size"])
    switch = config["curriculum_switch"]
    steps = (0, switch, switch + config["checkpoint_every"], config["total_steps"])
    rows = []
    for seed in config["train_seeds"]:
        initial = {}
        seed_rows = []
        for method in METHODS:
            for step in steps:
                relative = Path(method) / f"seed_{seed}" / "checkpoints" / f"step_{step:07d}.zip"
                with zipfile.ZipFile(results / relative) as archive:
                    data = json.loads(archive.read("data"))
                    optimizer = load_weights(archive, "policy.optimizer.pth")
                    if step == 0:
                        initial[method] = load_weights(archive, "policy.pth")
                if step % rollout or (data["num_timesteps"], data["seed"]) != (step, seed):
                    raise ValueError(f"Unexpected checkpoint step or training seed in {relative}")
                expected_epochs = (step // rollout) * ppo["n_epochs"]
                expected_adam = expected_epochs * batches
                param_ids = {pid for group in optimizer["param_groups"] for pid in group["params"]}
                state = optimizer["state"]
                expected_ids = param_ids if step else set()
                if not param_ids or set(state) != expected_ids:
                    raise ValueError(f"Incomplete or unexpected Adam state in {relative}")
                adam_steps = {int(item["step"].item()) for item in state.values()}
                if data["_n_updates"] != expected_epochs or adam_steps != ({expected_adam} if step else set()):
                    raise ValueError(f"PPO or Adam update count mismatch in {relative}")
                seed_rows.append({"method": method, "train_seed": seed, "checkpoint_step": step,
                                  "checkpoint": relative.as_posix(), "ppo_epochs": data["_n_updates"],
                                  "expected_ppo_epochs": expected_epochs,
                                  "adam_states": len(state),
                                  "adam_steps_per_state": next(iter(adam_steps), 0),
                                  "expected_adam_steps": expected_adam})
        baseline, curriculum = initial["baseline"], initial["curriculum"]
        if not baseline or baseline.keys() != curriculum.keys():
            raise ValueError(f"Initial state keys differ or are empty for seed {seed}")
        for key, tensor in baseline.items():
            other = curriculum[key]
            if tensor.dtype != other.dtype or not torch.equal(tensor, other):
                raise ValueError(f"Initial tensors differ for seed {seed}, tensor {key}")
        for row in seed_rows:
            row.update(initial_tensor_count=len(baseline), paired_initial_tensors_equal=1)
        rows.extend(seed_rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--results", type=Path, default=ARTIFACTS / "results")
    parser.add_argument("--output", type=Path, default=REPRODUCED / "analysis" / "training_controls.csv")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    rows = audit(args.results, config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} checkpoints and {len(config['train_seeds'])} initialization pairs.")


if __name__ == "__main__":
    main()
