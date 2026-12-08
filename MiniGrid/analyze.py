"""Validate course-budget results and generate the summary and learning curves."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from plot_report_curves import draw_curves


METHODS = ('baseline', 'curriculum')


def read_episodes(file, start, count, method, seed, step, split):
    df = pd.read_csv(file)
    assert df.episode_seed.tolist() == list(range(start, start + count)), file
    assert (df.method == method).all() and (df.train_seed == seed).all(), file
    assert (df.checkpoint == step).all() and (df.split == split).all(), file
    assert df.success.isin([0, 1]).all() and (df.length > 0).all(), file
    assert (df.success == (df.terminated.astype(bool) & (df["return"] > 0))).all(), file
    assert (df.terminated.astype(bool) | df.truncated.astype(bool)).all(), file
    assert (df.picked_key >= df.opened_door).all(), file
    assert (df.opened_door >= df.crossed_door).all(), file
    assert (df.crossed_door >= df.success).all(), file
    return df


def analyze(config, results, output):
    output.mkdir(parents=True, exist_ok=True)
    curve_rows, run_rows, episode_tables = [], [], []
    steps = list(range(0, config["total_steps"] + 1, config["checkpoint_every"]))
    for method in METHODS:
        for seed in config["train_seeds"]:
            root = results / method / f"seed_{seed}"
            metadata = json.loads((root / "metadata.json").read_text())
            timing = json.loads((root / "timing.json").read_text())
            assert not metadata["smoke"] and metadata["effective_config"] == config, root
            assert timing["latest_step"] == config["total_steps"], root
            rates = []
            for step in steps:
                df = read_episodes(root / f"dev_{step:07d}.csv", config["dev_seed_start"],
                                   config["dev_episodes"], method, seed, step, "dev6")
                assert (root / "checkpoints" / f"step_{step:07d}.zip").is_file(), root
                rate = df.success.mean()
                rates.append(rate)
                curve_rows.append({"method": method, "seed": seed, "step": step, "success": rate})
                episode_tables.append(df)
            hit = [step for step, rate in zip(steps, rates) if rate >= 0.8]
            auc = np.trapezoid(rates, steps) / config["total_steps"]
            for size in (6, 8):
                df = read_episodes(root / f"test_{size}.csv", config[f"test_{size}_seed_start"],
                                   config["test_episodes"], method, seed, steps[-1], f"test{size}")
                episode_tables.append(df)
                run_rows.append({
                    "method": method, "seed": seed, "size": size, "episodes": len(df),
                    "success_pct": 100 * df.success.mean(), "mean_return": df["return"].mean(),
                    "median_success_steps": df.loc[df.success == 1, "length"].median(),
                    "picked_pct": 100 * df.picked_key.mean(), "opened_pct": 100 * df.opened_door.mean(),
                    "crossed_pct": 100 * df.crossed_door.mean(),
                    "auc_pct": 100 * auc, "first_80_steps": hit[0] if hit else np.nan,
                    "reached_80": bool(hit), "training_minutes": timing["training_seconds"] / 60,
                    "checkpoint_wall_minutes": timing["wall_seconds_with_checkpoint_eval"] / 60,
                })
    curves = pd.DataFrame(curve_rows)
    runs = pd.DataFrame(run_rows)
    raw = pd.concat(episode_tables, ignore_index=True)
    curves.to_csv(output / "learning_curves.csv", index=False)
    runs.to_csv(output / "per_seed.csv", index=False, float_format="%.6f")
    raw.to_csv(output / "episodes.csv", index=False, float_format="%.8f")
    summary = runs.groupby(["method", "size"]).agg(
        {name: ["mean", "std", "count"] for name in (
            "success_pct", "mean_return", "median_success_steps", "picked_pct", "opened_pct",
            "crossed_pct", "auc_pct", "training_minutes", "checkpoint_wall_minutes"
        )}
    )
    summary.columns = ["_".join(name) for name in summary.columns]
    summary.to_csv(output / "summary.csv", float_format="%.6f")
    baseline = runs[runs.method == "baseline"].set_index(["size", "seed"])
    curriculum = runs[runs.method == "curriculum"].set_index(["size", "seed"])
    paired = curriculum[["success_pct", "mean_return", "auc_pct"]] - baseline[
        ["success_pct", "mean_return", "auc_pct"]
    ]
    paired.to_csv(output / "paired_deltas.csv", float_format="%.6f")
    draw_curves(curves, config, output / "baseline_curve.png", baseline_only=True)
    draw_curves(curves, config, output / "learning_curves.png")
    print(runs[["method", "seed", "size", "success_pct", "auc_pct", "first_80_steps"]].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--output", type=Path, default=Path("analysis"))
    args = p.parse_args()
    analyze(json.loads(args.config.read_text(encoding="utf-8-sig")), args.results, args.output)
