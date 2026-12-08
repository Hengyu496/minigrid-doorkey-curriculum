"""Rebuild post-hoc paired outcomes, stage counts and early training evidence."""
import argparse
import csv
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

import gymnasium as gym
import minigrid  # Registers DoorKey environments.

from project_paths import ARTIFACTS, CONFIG, REPRODUCED


METHODS = ("baseline", "curriculum")
PAIRED_OUTCOMES = {(True, True): "both_succeeded", (True, False): "baseline_only",
                   (False, True): "curriculum_only", (False, False): "neither_succeeded"}
STAGES = ("no_key", "key_without_open", "open_without_cross", "cross_without_goal", "goal")
EVENTS = ("picked_key", "opened_door", "crossed_door", "success")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def initial_states(env_id, size, start, count):
    """Validate the crossing geometry and fingerprint grid, position and direction."""
    states = {}
    env = gym.make(env_id)
    try:
        for episode_seed in range(start, start + count):
            env.reset(seed=episode_seed)
            state = env.unwrapped
            require((state.width, state.height) == (size, size), "Wrong test size")
            cells = {(x, y): state.grid.get(x, y) for x in range(size) for y in range(size)}
            doorway, = [pos for pos, obj in cells.items() if obj and obj.type == "door"]
            goal, = [pos for pos, obj in cells.items() if obj and obj.type == "goal"]
            key, = [pos for pos, obj in cells.items() if obj and obj.type == "key"]
            door = cells[doorway]
            require(door.is_locked and not door.is_open and
                    key[0] < doorway[0] < goal[0] and state.agent_pos[0] < doorway[0],
                    f"Incompatible initial state at size {size}, seed {episode_seed}")
            wall = [cells[doorway[0], y] for y in range(size) if y != doorway[1]]
            require(all(cell and cell.type == "wall" for cell in wall), "Unverified crossing")
            payload = bytes((size, *map(int, state.agent_pos), int(state.agent_dir)))
            fingerprint = hashlib.sha256(payload + state.grid.encode().tobytes()).hexdigest()
            states[episode_seed] = fingerprint
    finally:
        env.close()
    return states


def read_test(directory, method, seed, size, config, states):
    lookup = {}
    outcomes_by_state = {}
    with (directory / f"test_{size}.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            episode_seed = int(row["episode_seed"])
            require(episode_seed in states and episode_seed not in lookup,
                    f"Unexpected or duplicate episode seed in {directory}")
            require((row["method"], int(row["train_seed"]), int(row["checkpoint"]), row["split"])
                    == (method, seed, config["total_steps"], f"test{size}"),
                    f"Incorrect run assignment in {directory}")
            events = tuple(int(row[field]) for field in EVENTS)
            require(all(flag in (0, 1) for flag in events) and events == tuple(sorted(events, reverse=True)),
                    f"Impossible stage order in {directory}, episode {episode_seed}")
            score = float(row["return"])
            success = events[-1]
            require(success == int(row["terminated"]) == int(score > 0) and
                    (success or int(row["truncated"]) == 1),
                    f"Inconsistent episode end in {directory}, seed {episode_seed}")
            signature = (events, int(row["length"]), score, int(row["terminated"]), int(row["truncated"]))
            prior = outcomes_by_state.setdefault(states[episode_seed], signature)
            require(prior == signature,
                    f"Identical start states produced different outcomes in {directory}, seed {episode_seed}")
            lookup[episode_seed] = STAGES[sum(events)]
    require(set(lookup) == set(states), f"Expected test seed set does not match {directory}")
    return lookup


def count_stages(size, method, seed, counts):
    return {"size": size, "method": method, "train_seed": seed,
            "episodes": sum(counts.values()), **{stage: counts[stage] for stage in STAGES}}


def count_pairs(size, seed, counts):
    return {"size": size, "train_seed": seed, "pairs": sum(counts.values()),
            **{field: counts[field] for field in PAIRED_OUTCOMES.values()}}


def read_supplemental(path, results, config):
    """Match the episode list to its frozen checkpoints through the replay summary."""
    summary = {}
    with path.with_name("frozen_policy_replay.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["method"], int(row["train_seed"]), int(row["size"])
            require(key not in summary, f"Duplicate replay summary for {key}")
            summary[key] = row
    expected = {(method, seed, size) for method in METHODS for seed in config["train_seeds"] for size in (6, 8)}
    require(set(summary) == expected, "Incomplete supplemental replay summary")
    lookup = {key: {} for key in expected}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            size = {"sensitivity6": 6, "sensitivity8": 8}[row["split"]]
            key = row["method"], int(row["train_seed"]), size
            episode = int(row["episode_seed"])
            require(key in lookup and episode not in lookup[key] and
                    int(row["checkpoint"]) == config["total_steps"] and row["env_id"] == config[f"env_{size}"],
                    f"Unexpected supplemental episode {key}, {episode}")
            flags = tuple(int(row[field]) for field in EVENTS)
            require(all(x in (0, 1) for x in flags) and flags == tuple(sorted(flags, reverse=True)),
                    f"Invalid supplemental stage flags for {key}, {episode}")
            lookup[key][episode] = sum(flags)
    paired = {}
    for seed in config["train_seeds"]:
        for method in METHODS:
            model = results / method / f"seed_{seed}/checkpoints/step_{config['total_steps']:07d}.zip"
            digest = hashlib.sha256(model.read_bytes()).hexdigest()
            for size in (6, 8):
                key = method, seed, size
                record, stages = summary[key], lookup[key]
                start, count = int(record["new_seed_start"]), int(record["new_seed_count"])
                require(record["checkpoint_sha256"] == digest and count == config["test_episodes"] and
                        set(stages) == set(range(start, start + count)) and
                        sum(level == len(EVENTS) for level in stages.values()) == int(record["new_list_successes"]),
                        f"Supplemental rows or frozen policy do not match replay summary for {key}")
        for size in (6, 8):
            baseline, curriculum = (lookup[m, seed, size] for m in METHODS)
            require(baseline.keys() == curriculum.keys(), "Supplemental episode IDs do not match between methods")
            paired[size, seed] = [(b, curriculum[e]) for e, b in baseline.items()]
    return paired


def transition_rows(split_prefix, paired, seeds):
    rows = []
    for size in (6, 8):
        combined = [pair for seed in seeds for pair in paired[size, seed]]
        for seed in [*seeds, "all"]:
            episodes = combined if seed == "all" else paired[size, seed]
            for level, (previous, following) in enumerate(zip(("episode_start", *EVENTS[:-1]), EVENTS)):
                reached = Counter((b > level, c > level) for b, c in episodes if b >= level and c >= level)
                both = reached[True, True]
                base_only, curr_only = reached[True, False], reached[False, True]
                rows.append({"split": f"{split_prefix}{size}", "size": size, "train_seed": seed,
                             "previous_stage": previous, "next_stage": following,
                             "all_pairs": len(episodes), "both_reached_previous": sum(reached.values()),
                             "baseline_reached_next": both + base_only, "curriculum_reached_next": both + curr_only,
                             "both_reached_next": both, "baseline_only_next": base_only,
                             "curriculum_only_next": curr_only, "neither_reached_next": reached[False, False]})
    return rows


def audit_tests(config, results, output, supplemental=None):
    episode_pairs, paired_counts, stage_counts, state_counts, sensitivity = [], [], [], [], []
    primary_stages = {}
    development = initial_states(config["env_6"], 6, config["dev_seed_start"], config["dev_episodes"])
    dev_fingerprints = set(development.values())
    for size in (6, 8):
        states = initial_states(config[f"env_{size}"], size, config[f"test_{size}_seed_start"],
                                config["test_episodes"])
        first_seed = {}
        for episode_seed, fingerprint in states.items():
            first_seed.setdefault(fingerprint, episode_seed)
        repeats = Counter(states.values())
        state_counts.append({"size": size, "episode_seeds": len(states),
                             "unique_grid_pose_states": len(repeats),
                             "repeated_initial_states": sum(n > 1 for n in repeats.values()),
                             "largest_multiplicity": max(repeats.values()),
                             "unique_initial_states_also_seen_on_dev6": len(set(repeats) & dev_fingerprints)})
        all_pairs, all_stages = Counter(), {method: Counter() for method in METHODS}
        for seed in config["train_seeds"]:
            by_method = {}
            for method in METHODS:
                directory = results / method / f"seed_{seed}"
                stages = read_test(directory, method, seed, size, config, states)
                by_method[method] = stages
                counts = Counter(stages.values())
                stage_counts.append(count_stages(size, method, seed, counts))
                all_stages[method].update(counts)
            pairs = Counter()
            restricted = Counter()
            primary_stages[size, seed] = []
            for episode_seed, fingerprint in states.items():
                baseline = by_method["baseline"][episode_seed]
                curriculum = by_method["curriculum"][episode_seed]
                primary_stages[size, seed].append((STAGES.index(baseline), STAGES.index(curriculum)))
                category = PAIRED_OUTCOMES[(baseline == "goal", curriculum == "goal")]
                pairs[category] += 1
                matched_dev = fingerprint in dev_fingerprints
                if first_seed[fingerprint] == episode_seed and not matched_dev:
                    restricted[category] += 1
                episode_pairs.append({"size": size, "train_seed": seed, "episode_seed": episode_seed,
                                      "initial_state_sha256": fingerprint,
                                      "first_test_seed_for_state": first_seed[fingerprint],
                                      "initial_state_seen_on_dev6": int(matched_dev), "baseline_stage": baseline,
                                      "curriculum_stage": curriculum, "outcome": category})
            paired_counts.append(count_pairs(size, seed, pairs))
            kept = sum(restricted.values())
            base = restricted["both_succeeded"] + restricted["baseline_only"]
            curr = restricted["both_succeeded"] + restricted["curriculum_only"]
            sensitivity.append({"size": size, "train_seed": seed, "retained_states": kept,
                                "baseline_successes": base, "curriculum_successes": curr,
                                "delta_percentage_points": (curr - base) * 100 / kept})
            all_pairs.update(pairs)
        paired_counts.append(count_pairs(size, "all", all_pairs))
        for method in METHODS:
            stage_counts.append(count_stages(size, method, "all", all_stages[method]))
    save_csv(output / "paired_episodes.csv", episode_pairs)
    save_csv(output / "paired_outcomes.csv", paired_counts)
    save_csv(output / "furthest_stage.csv", stage_counts)
    save_csv(output / "initial_states.csv", state_counts)
    save_csv(output / "unique_state_sensitivity.csv", sensitivity)
    rows = transition_rows("test", primary_stages, config["train_seeds"])
    if supplemental is not None:
        paired = read_supplemental(supplemental, results, config)
        rows.extend(transition_rows("sensitivity", paired, config["train_seeds"]))
    save_csv(output / "common_stage_transitions.csv", rows)


def audit_training(config, results, output):
    """Reconstruct model-wide completion steps using synchronous worker transitions."""
    summaries = []
    n_envs = config["n_envs"]
    for method in METHODS:
        size = 6 if method == "baseline" else 5
        for seed in config["train_seeds"]:
            directory = results / method / f"seed_{seed}"
            metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8-sig"))
            require(metadata["effective_config"] == config and metadata["method"] == method and
                    metadata["seed"] == seed and metadata["actual_switch"] == config["curriculum_switch"],
                    f"Unexpected training metadata for {directory}")
            records = []
            for worker in range(n_envs):
                steps = 0
                path = directory / f"phase1_env{worker}.monitor.csv"
                with path.open(encoding="utf-8-sig", newline="") as handle:
                    header = handle.readline().removeprefix("#")
                    require(json.loads(header)["env_id"] == config[f"env_{size}"], str(path))
                    for row in csv.DictReader(handle):
                        length, reward = int(row["l"]), float(row["r"])
                        require(length > 0 and 0 <= reward <= 1, f"Invalid return or length in {path}")
                        steps += length
                        records.append((n_envs * steps, reward))
                # Only the current unfinished episode can be absent at the phase boundary.
                residual = config["curriculum_switch"] - n_envs * steps
                require(0 <= residual < n_envs * 10 * size ** 2, f"Missing/extra rows in {path}")
            for end in (config["checkpoint_every"], config["curriculum_switch"]):
                returns = [reward for step, reward in records if step <= end]
                successes = sum(r > 0 for r in returns)
                first = min((step for step, r in records if step <= end and r > 0), default=None)
                summaries.append({"method": method, "train_seed": seed, "training_size": size,
                                  "environment_steps": end, "completed_episodes": len(returns),
                                  "positive_reward_episodes": successes,
                                  "positive_fraction_completed": successes / len(returns),
                                  "positive_rewards_per_1000_steps": successes / (end / 1000),
                                  "mean_completed_episode_return": statistics.mean(returns),
                                  "first_positive_reward_global_step": first})
    save_csv(output / "early_training.csv", summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--results", type=Path, default=ARTIFACTS / "results")
    parser.add_argument("--output", type=Path, default=REPRODUCED / "analysis" / "diagnostics")
    parser.add_argument("--supplemental-episodes", type=Path,
                        help="Supplemental episode CSV next to its frozen_policy_replay.csv")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    supplemental = args.supplemental_episodes
    archived = ARTIFACTS / "analysis" / "sensitivity_episodes.csv"
    if supplemental is None and args.results.resolve() == (ARTIFACTS / "results").resolve() and archived.is_file():
        supplemental = archived
    audit_tests(config, args.results, args.output, supplemental)
    audit_training(config, args.results, args.output)


if __name__ == "__main__":
    main()
