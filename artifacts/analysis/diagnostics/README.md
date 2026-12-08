# Final episode pairs and early training rewards

Run `python scripts/diagnose.py` from the project folder after installing its requirements. The script reads the original, one-million-step test CSVs and the eight first-phase Monitor files per run. These descriptive checks were added after training and do not select models or change the primary test.

## Episode matching

`paired_episodes.csv` joins the two methods by test size, training seed and episode seed. It checks that each final checkpoint has exactly the prescribed seed IDs and contains one row per ID. `paired_outcomes.csv` counts the four joint outcomes. Each size has 300 model–episode pairs from three pairs of trained models evaluated on the same 100 episode seeds. The 300 rows per size share policies and initial states. Training uncertainty uses the three paired training seeds.

`initial_states.csv` reports the number of unique starting states, including the grid, objects, agent position and orientation. All states were regenerated with the experiment's MiniGrid version. Distinct seed IDs can produce identical starting states. The sensitivity analysis keeps the lowest-numbered test seed for each exact state and removes states reproduced by a 6×6 development episode. `unique_state_sensitivity.csv` gives the search-independent subset counts by training seed. The membership rule uses initial states alone. Training Monitor data do not identify every initial state encountered during training.

## Furthest stage

`furthest_stage.csv` assigns each episode to one mutually exclusive endpoint. The original evaluation records whether the agent ever carried the key, opened the door, reached the goal side of the partition and reached the goal. The script checks that every initial grid has a locked door in a continuous wall, the key and agent on one side and the goal on the other. In this geometry an agent to the right of the wall has crossed through the doorway. It verifies that the event flags are nested and that final success agrees with positive reward and termination. A timeout after picking up the key and before opening the door is counted only in `key_without_open`.

`common_stage_transitions.csv` counts the next event only in matched episodes where both policies reached the preceding stage. These descriptive subsets can differ in position, heading and time remaining. The default command includes the archived supplemental episodes after checking their model hashes. To use newly replayed episodes, add `--supplemental-episodes reproduced/analysis/sensitivity_episodes.csv`.

## Repeated states in the recorded trajectories

`case_cycles.csv` describes the four episodes in `artifacts/demo/cases.json`. Run `python scripts/check_case_cycles.py` from the project directory to regenerate it. The script replays the archived policy and checks its actions against the step trace. Two physical states match when the encoded grid, agent position, heading and carried object match. Elapsed time is tracked separately because it determines truncation. After a repeat, the script checks whether the same states, local observations, actions and chosen-action probabilities recur for the rest of that episode. A blank cycle field means the episode ended before any physical state repeated.

## Reward exposure in the first training phase

`early_training.csv` summarizes completed training episodes through 50,000 and 200,000 environment steps. Each positive-return episode counts as one success. The eight workers advance synchronously, so a worker's cumulative episode lengths multiplied by eight give the model-wide step at episode completion. Unfinished episodes contribute to the step budget. Successful episodes per 1,000 steps equals `1000 * positive_reward_episodes / environment_steps`. The success fraction among completed episodes equals `positive_reward_episodes / completed_episodes`. For example, baseline seed 0 had 22 successes in 50,000 steps and 144 completed episodes, giving 0.44 successes per 1,000 steps and a 15.3% success fraction.

The baseline trains on 6×6 and the curriculum on 5×5 in this phase. Grid size, native timeout and typical episode length vary together. Greater early reward exposure can be measured directly. Its contribution to the final performance difference cannot be isolated by these two arms.
