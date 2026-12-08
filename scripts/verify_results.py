"""Recompute the reported paired success gains using only the standard library."""

import csv
import json
from pathlib import Path
from statistics import mean, stdev


EXPERIMENT = Path(__file__).resolve().parents[1] / "MiniGrid"
METHODS = ("baseline", "curriculum")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def reported_values(filename, keys):
    values = {}
    for row in read_csv(EXPERIMENT / "analysis" / filename):
        key = tuple(row[field] for field in keys)
        if key in values:
            raise ValueError(f"{filename}: duplicate group {key}")
        values[key] = float(row["success_pct"])
    return values


def test_success(config, method, seed, size):
    path = EXPERIMENT / "results" / method / f"seed_{seed}" / f"test_{size}.csv"
    start = config[f"test_{size}_seed_start"]
    count = config["test_episodes"]
    rows = read_csv(path)
    episode_ids = {int(row["episode_seed"]) for row in rows}
    if len(rows) != count or episode_ids != set(range(start, start + count)):
        raise ValueError(f"{path}: expected the configured set of {count} distinct episodes")
    for row in rows:
        if (row["method"] != method or int(row["train_seed"]) != seed
                or row["split"] != f"test{size}" or int(row["checkpoint"]) != config["total_steps"]
                or row["success"] not in {"0", "1"}):
            raise ValueError(f"{path}: unexpected record for episode {row['episode_seed']}")
    return 100 * sum(int(row["success"]) for row in rows) / count


def main():
    config = json.loads((EXPERIMENT / "config.json").read_text(encoding="utf-8-sig"))
    per_seed = reported_values("per_seed.csv", ("method", "seed", "size"))
    deltas = reported_values("paired_deltas.csv", ("seed", "size"))
    for size in (6, 8):
        gains = []
        for seed in config["train_seeds"]:
            scores = [test_success(config, method, seed, size) for method in METHODS]
            for method, score in zip(METHODS, scores):
                if per_seed.pop((method, str(seed), str(size))) != round(score, 6):
                    raise ValueError(f"per_seed.csv: success mismatch for {method}, seed {seed}, size {size}")
            gain = scores[1] - scores[0]
            if deltas.pop((str(seed), str(size))) != round(gain, 6):
                raise ValueError(f"paired_deltas.csv: gain mismatch for seed {seed}, size {size}")
            gains.append(gain)
        paired = ", ".join(f"{gain:+g}" for gain in gains)
        print(f"{size}x{size}: paired gains [{paired}] pp, mean {mean(gains):+.1f} pp, sample SD {stdev(gains):.1f} pp")
    if per_seed or deltas:
        raise ValueError("The published tables contain unexpected seed or map groups")


if __name__ == "__main__":
    main()
