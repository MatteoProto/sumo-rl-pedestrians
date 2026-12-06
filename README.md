# Traffic Signal Control with Reinforcement Learning

A traffic signal control project based on SUMO-RL, extended to jointly consider vehicles and pedestrians.

The Grid4 network contains four interconnected intersections: `TL_NW`, `TL_NE`, `TL_SW`, and `TL_SE`. The project compares independent Deep Q-Network (DQN) and Advantage Actor-Critic (A2C) agents with a Fixed-Time reference controller.

The main experiments compare five configurations per algorithm, combining three reward definitions with optional Red Guard supervision.

## Code origins and attribution

This project is developed in the `MatteoProto/sumo-rl-pedestrians` fork, based on [SUMO-RL by Lucas Alegre](https://github.com/LucasAlegre/sumo-rl).

SUMO provides the traffic simulation, including native pedestrian functionality. TraCI connects SUMO to Python. SUMO-RL provides the environment structure and Gymnasium and PettingZoo interfaces.

Project extensions include:

- Vehicle and pedestrian observations, rewards, and evaluation metrics.
- DQN and A2C implementations using PyTorch.
- The Red Guard supervisor and pedestrian crossing clearance management.
- Reproducible accident and roadworks generation.
- A common training, checkpoint evaluation, and reporting pipeline.
- An optional experimental Spillback Guard.

Retain the original software license and attribution.

## Project structure

```text
algorithms/
  base.py
  registry.py
  random_policy.py
  DQN/
    dqn.py
    dqn_controller.py
  A2C/
    a2c.py
    a2c_controller.py

configs/
  DQN/
  A2C/

features/
  road_events.py
  spillback_guard.py

scripts/
  train.py
  evaluate.py
  compare.py
  compare_models.py
  diagnose_wait.py

traffic_experiments/
  config.py
  core/
  environment/
  training/
    runner.py
  testing/
    runner.py
  evaluation/
    checkpoints.py
    metrics.py
    report.py
    cross_model.py

sumo_rl/
  environment/
    env.py
    observations.py
    rewards.py
    traffic_signal.py
    red_guard.py
  nets/grid4/
    grid4.net.xml
    grid4_fixed.net.xml
    vtypes.xml
    routes/
      traffic_normal.rou.xml
      traffic_high.rou.xml

train/
  DQN/train_dqn.py
  A2C/train_a2c.py

dqn_experiments.ipynb
a2c_experiments.ipynb

outputs/
  experiments/
  figures/
```

`algorithms/` contains the learning methods. `traffic_experiments/` contains the common simulation, training, evaluation, and reporting pipeline.

Generated outputs are excluded from Git. Their availability depends on the experiments completed locally.

## Requirements

Run commands from the project root.

The project requires:

- Python and the dependencies listed in `requirements.txt`.
- SUMO, with `SUMO_HOME` configured.
- PyTorch, NumPy, pandas, and Matplotlib.
- Gymnasium, PettingZoo, TraCI, and sumolib.

The local development environment uses Python 3.13.

Example dependency installation inside an activated virtual environment:

```bash
python -m pip install -r requirements.txt
```

DQN configurations use CPU by default. The supplied A2C configurations select CUDA. On a machine without CUDA support, set:

```json
"device": "cpu"
```

in the relevant algorithm configuration before starting the experiment. The controllers do not automatically fall back from CUDA to CPU.

Use the common `scripts.train` and `scripts.evaluate` entry points with explicit experiment paths. The small launchers under `train/` contain hard-coded configuration paths; the launcher name alone does not determine the algorithm.

## Network and traffic demand

The network consists of four intersections arranged in a 2 × 2 grid. Demand includes heterogeneous vehicles and pedestrians.

The current route files define eight vehicle flows and sixteen pedestrian flows over the interval from 0 to 3600 seconds.

| Demand | Normal traffic | High traffic |
| --- | ---: | ---: |
| Vehicles per hour per flow | 260 | 520 |
| Pedestrians per hour per flow | 130 | 260 |
| Total configured vehicle demand per hour | 2080 | 4160 |
| Total configured pedestrian demand per hour | 2080 | 4160 |

Configured demand is distinct from the number of users that enter or complete their routes. Congestion may delay vehicle insertion beyond the simulation horizon.

The simulation ends after 3600 seconds and does not include a final network-clearing phase.

**Reproducibility:** route files are shared inputs. Changing their contents changes subsequent simulations, including evaluations of existing models. A saved configuration containing a route-file path does not preserve the previous contents of that file. Retain the corresponding repository revision and input files when archiving results.

## Main experiment configurations

Each algorithm has five independent-agent configurations:

| Configuration | Reward identifier | Red Guard | Observation size |
| --- | --- | --- | ---: |
| Waiting Time | `diff-waiting-time` | Disabled | 38 |
| Stopped Users | `queue_vehicle_pedestrian` | Disabled | 38 |
| Waiting Time + Red Guard | `diff-waiting-time` | Enabled | 58 |
| Stopped Users + Red Guard | `queue_vehicle_pedestrian` | Enabled | 58 |
| Quadratic Waiting Time | `diff-quadratic-waiting-time` | Disabled | 38 |

The corresponding files are:

```text
configs/DQN/
  dqn_waiting_time.json
  dqn_stopped_users.json
  dqn_waiting_time_guard.json
  dqn_stopped_users_guard.json
  dqn_quadratic_waiting_time.json

configs/A2C/
  a2c_waiting_time.json
  a2c_stopped_users.json
  a2c_waiting_time_guard.json
  a2c_stopped_users_guard.json
  a2c_quadratic_waiting_time.json
```

Each intersection has its own agent and parameters. Agents interact through traffic flows, without joint action selection.

### Observations and actions

The base observation contains:

- 13 components encoding the selected green configuration.
- One minimum-green indicator.
- 24 lane density and queue components.

Red Guard configurations add 20 service timers, producing 58 input components per agent. Timers are normalized by the 120-second service threshold and clipped to `[0, 1]`.

Each agent can request one of 13 signal configurations every 5 seconds. Transition constraints and enabled supervisors determine when and how requests are applied.

### Reward definitions

**Waiting Time** rewards reductions in a local waiting-time measure:

```text
reward = previous_wait_measure - current_wait_measure
```

The measure combines vehicle and pedestrian contributions and divides their sum by 100. Vehicle contributions use accumulated waiting time attributed to the current lane; pedestrian contributions use current waiting time.

**Stopped Users** penalizes stopped vehicles and pedestrians:

```text
reward = -(stopped_vehicles + stopped_pedestrians) / 100
```

Both categories use a speed threshold of 0.1 m/s and unit weights. Identifiers are deduplicated within each intersection.

**Quadratic Waiting Time** uses the difference between successive sums of squared individual waiting contributions, divided by 100. Individual contributions are squared before summation. Its scale is not equivalent to that of Waiting Time.

Total rewards from different definitions are not directly comparable. Model selection should use common traffic metrics.

## Training

The main configurations use:

| Setting | Value |
| --- | --- |
| Agents | Four independent agents |
| Training episodes | 300 |
| Episode duration | 3600 s |
| Decision interval | 5 s |
| Scenario schedule | Four normal episodes, then four high episodes |
| Scenario totals | 152 normal and 148 high episodes |
| Training events | None |
| Base seed | 123 |
| SUMO training seeds | 123–422 |
| Checkpoint interval | Every 20 episodes |

Python, NumPy, and PyTorch are seeded from `training.seed`. Episode `k`, numbered from 1, uses SUMO seed `123 + (k - 1)` with the supplied settings.

### DQN hyperparameters

| Parameter | Value |
| --- | --- |
| Hidden layers | 64, 64 with ReLU |
| Optimizer | Adam |
| Learning rate | 0.0005 |
| Discount factor | 0.99 |
| Replay capacity | 20,000 transitions per agent |
| Batch size | 64 |
| Online update | Every 4 decision steps, once enough transitions are available |
| Target synchronization | Every 500 online updates per network |
| Initial epsilon | 1.0 |
| Epsilon decay | ×0.90 after each episode |
| Minimum epsilon | 0.05 |

Example:

```bash
python -m scripts.train \
  --config configs/DQN/dqn_stopped_users_guard.json
```

### A2C hyperparameters

| Parameter | Value |
| --- | --- |
| Hidden layers | 64, 64 with ReLU |
| Optimizer | Adam |
| Learning rate | 0.0007 |
| Discount factor | 0.99 |
| Rollout length | 5 decision steps |
| Value loss coefficient | 0.5 |
| Entropy coefficient | 0.01 |
| Maximum gradient norm | 0.5 |

Each intersection has a separate actor–critic network. The hidden representation is shared between the actor and critic within that agent.

Example:

```bash
python -m scripts.train \
  --config configs/A2C/a2c_waiting_time.json
```

### Training outputs

The output path is determined by:

```text
experiment.output_dir / experiment.name
```

Normally:

```text
outputs/experiments/<experiment_name>/
  config.json
  training_history.csv
  training_losses.csv
  checkpoints/
    episode_0020/
    ...
    episode_0300/
  models/
```

A complete run produces 15 checkpoints and a final model. Checkpoints are stages of the same training, not independent training runs.

Training refuses to overwrite an existing run directory. Change `experiment.name` when starting a separate experiment.

Per-episode simulation CSVs are controlled by `training.save_sim_csv`; the main configurations disable them. Evaluation cases retain their own simulation CSVs.

Saved checkpoints contain model weights and metadata, not all optimizer, replay-buffer, and random-generator states required for exact training continuation.

## Evaluation without events

Evaluation keeps weights fixed:

- DQN selects the action with the highest Q-value, with epsilon set to zero.
- A2C selects the most probable action without sampling.

The standard evaluation uses scenarios `normal` and `high` and SUMO seeds `42, 43, 44, 45, 46`.

### Final model evaluation

The CLI evaluates the final model saved under `models/`:

```bash
python -m scripts.evaluate \
  --run outputs/experiments/dqn_stopped_users_guard_300 \
  --tag final_without_events \
  --scenarios normal high \
  --seeds 42 43 44 45 46 \
  --controllers model fixed
```

Replace the run path with the actual experiment directory.

This evaluates one learned model in ten cases, plus the requested Fixed-Time cases. It does not scan all checkpoints.

### Complete checkpoint scan

Use the Python API to evaluate all saved checkpoints:

```python
from pathlib import Path
import pandas as pd

from traffic_experiments.evaluation.checkpoints import (
    evaluate_checkpoints,
)

run = Path("outputs/experiments/dqn_stopped_users_guard_300")

aggregate_path = evaluate_checkpoints(
    run,
    tag="checkpoint_scan",
    scenarios=["normal", "high"],
    seeds=[42, 43, 44, 45, 46],
)

metrics = pd.read_csv(aggregate_path)
```

A complete scan evaluates 15 checkpoints in ten cases each: **150 learned-model simulations**, plus Fixed-Time reference evaluations computed or reused when compatible.

Results are stored in:

```text
evaluations/
  checkpoint_scan_episode_0020/
  ...
  checkpoint_scan_episode_0300/
  checkpoint_scan_analysis/
    checkpoints_aggregate.csv
```

A scan can take substantially longer than evaluating only the final model.

### Loading and plotting a completed scan

```python
from traffic_experiments.evaluation.checkpoints import (
    load_checkpoint_metrics,
    plot_checkpoint_metrics,
)

metrics = load_checkpoint_metrics(run)
plot_checkpoint_metrics(metrics, "DQN - Stopped Users + Red Guard")
```

`load_checkpoint_metrics` uses the checkpoint evaluation pipeline. Compatible completed results are reused; missing evaluations may be started.

Use a separate run or evaluation tag when changing experimental conditions. Never mix results generated from different traffic inputs.

## Accidents and roadworks

Event generation is controlled by an event seed, separate from the SUMO simulation seed.

On the current Grid4 network:

- Event seed `0` selects roadworks.
- Event seed `1` selects an accident.
- Zero is a valid event seed and does not disable events.

Roadworks are scheduled from 600 to 2400 seconds, with diversion information activated 60 seconds before closure. Diversions retain the original destination.

The accident requests insertion of a stopped vehicle at 900 seconds, with a 600-second stop. Actual obstruction times must be checked in the generated outputs.

For one selected model:

```python
from traffic_experiments.testing.runner import evaluate

# Set this to the checkpoint selected from the completed scan.
checkpoint = run / "checkpoints" / "episode_0200"

evaluate(
    run,
    tag=f"road_events_{checkpoint.name}",
    scenarios=["normal", "high"],
    seeds=[42, 43, 44, 45, 46],
    event_seeds=[0, 1],
    controllers=["model"],
    model_directory=checkpoint,
)
```

The checkpoint number above is an example, not an automatic selection.

The full event evaluation contains 20 simulations per model:

```text
2 scenarios × 5 SUMO seeds × 2 event seeds
```

Aggregate each scenario and event separately. The two event seeds represent two different perturbations, not two repetitions of each event type.

Generated files include event configuration details, additional XML, diversion logs where applicable, and accident stop information. Compare controllers using matching demand, seeds, event locations, and timing parameters.

Existing evaluation tags cannot be overwritten.

## Fixed-Time reference

RL uses `grid4.net.xml`; Fixed-Time uses `grid4_fixed.net.xml`. The networks retain the same road geometry and connections but use different signal programs.

The Fixed-Time program contains four main phases of 30 seconds, each followed by a 5-second transition:

```text
Cycle duration = 4 × 30 + 4 × 5 = 140 seconds
```

All intersections use the same program with zero initial offset. The plan is not optimized separately for each demand scenario.

Permissive turns must yield. Pedestrian entry closes during the second phase of each axis, leaving 35 seconds before the perpendicular axis opens. This fixed allowance differs from Red Guard's occupancy-based crossing clearance.

Only use Fixed-Time results generated with compatible network, route, timing, and metric definitions. Claims about event performance require corresponding paired event evaluations.

## Red Guard

Red Guard monitors vehicle and pedestrian movements with demand at each intersection.

It tracks time without protected green using a 120-second service target. Protected green resets the relevant timer; permissive green does not. Timers also reset when demand disappears.

The supervisor can replace the requested action with a phase from a service plan. Planning accounts for transition times and estimated pedestrian clearance, using a pedestrian speed of 0.8 m/s.

When a pedestrian green closes, new entries are blocked. New conflicting greens wait until the affected crossings are clear. Compatible greens can be retained; otherwise an all-red interval may be required.

Crossing clearance takes precedence over the estimated service deadline.

The service target is not a guarantee that every individual waits less than 120 seconds. Evaluations of guarded configurations concern the complete policy–supervisor system and include the additional timer observations.

## Experimental Spillback Guard

`features/spillback_guard.py` implements an optional evaluation-only downstream-drain supervisor.

It is distinct from Red Guard and from cooperative learning. It is enabled through:

```text
environment.spillback_guard.enabled
```

The supervisor detects a stopped lane-head vehicle with prolonged waiting and insufficient space on its receiving lane. It requests downstream service to release space and limits competing upstream inflows before requesting service for the waiting vehicle.

Requests still pass through the normal signal and Red Guard logic; they cannot bypass pedestrian clearance or signal transition constraints.

The supplied trial configuration is:

```text
configs/grid4_spillback_trial.json
```

It bounds interventions and applies cooldown periods. Training with this supervisor enabled is explicitly rejected.

Spillback Guard requires dedicated experiments to establish its effects on throughput, waiting times, other movements, and pedestrian service. Its results must remain separate from evaluations without this additional supervisor.

Diagnostics include:

```text
spillback_events.csv
spillback_vehicle_peaks.csv
```

## Additional controller options

The DQN implementation also supports parameter sharing and cooperative reward mixing. These are separate settings.

`algorithm.mode` controls parameter sharing:

- `independent`: separate networks, optimizers, and replay buffers.
- `shared`: shared network parameters and associated learning components.

`algorithm.shared_reward_weight` controls reward mixing:

```text
team_reward = mean(local_rewards)
training_reward_i = (1 - weight) * local_reward_i + weight * team_reward
```

Weights `0`, `0.5`, and `1` select local, mixed, and team-mean rewards.

Reward sharing does not concatenate the observations of the four intersections. Parameter sharing alone does not introduce a team reward.

The five main configurations use independent agents and local rewards. Additional controller options should be evaluated separately rather than treated as part of that comparison.

## Metrics

Evaluation summaries include:

- Time-averaged active-vehicle and active-pedestrian waiting times.
- Time-averaged stopped-user counts.
- Mean vehicle speed.
- Vehicle and pedestrian arrivals.
- Vehicle entry backlog.
- Individual waiting-time P95 and maxima.
- Teleport diagnostics.

Mean waiting times concern users currently present in the network, not total completed-trip delay.

P95 and maxima summarize each user's peak observed current waiting time, including unfinished users. The mean of per-simulation P95 values is not a pooled percentile; the mean of per-simulation maxima is not the absolute worst case.

**Backlog** refers to vehicles waiting to enter the network. Vehicles and pedestrians still travelling inside the network are separate quantities.

Global stopped-user metrics use speed thresholds of 0.1 m/s for vehicles and 0.01 m/s for pedestrians. The local Stopped Users reward uses 0.1 m/s for both categories.

Read waiting times together with arrivals, entry backlog, and remaining users. Low internal waiting times do not establish that all demand was served.

## Comparison reports

For an evaluation tag containing paired `model` and `fixed` cases:

```bash
python -m scripts.compare \
  --run outputs/experiments/dqn_stopped_users_guard_300 \
  --tag final_without_events
```

The command produces:

```text
aggregate.csv
paired_differences.csv
```

Differences are model minus Fixed-Time, paired by scenario, SUMO seed, and event seed.

For compatible experiments:

```bash
python -m scripts.compare_models \
  --runs <run1> <run2> \
  --tag <evaluation_tag>
```

Cross-model comparison requires saved run configurations and matching evaluation cases.

Report variability across simulation seeds separately from variability across independent training runs. Cases used to select checkpoints are validation cases, not an independent final test.

## Citing SUMO-RL

```bibtex
@misc{AlegreSUMORL,
    author = {Lucas N. Alegre},
    title = {{SUMO-RL}},
    year = {2019},
    publisher = {GitHub},
    journal = {GitHub repository},
    howpublished = {\url{https://github.com/LucasAlegre/sumo-rl}},
}
```