# Traffic Signal Control with Reinforcement Learning

A SUMO traffic signal control project that considers both vehicles and pedestrians.
The Grid4 network contains four interconnected intersections: `TL_NW`, `TL_NE`,
`TL_SW`, and `TL_SE`.

The common experiment pipeline supports DQN, A2C, and a random policy. Fixed-Time
is evaluated as a separate reference controller. DQN experiments include local,
fully shared, and mixed rewards, with separate networks for the four agents.
Parameter sharing is also available as a distinct controller setting.

## Code origins and attribution

This project is developed in the `MatteoProto/sumo-rl-pedestrians` fork, based on
[SUMO-RL by Lucas Alegre](https://github.com/LucasAlegre/sumo-rl).
SUMO simulates traffic, including pedestrians; TraCI connects SUMO to Python.
SUMO-RL provides the Gymnasium and PettingZoo interfaces used by the environment.

The base `TrafficSignal` class comes from SUMO-RL. The project team extended the
environment for pedestrian observations, rewards, and metrics, and implemented
the learning algorithms using PyTorch for neural networks and gradients.

The Red Guard supervisor and its pedestrian transition correction are project
extensions developed with assistance. The earlier all-red hold corrected during
testing belonged to the added supervisor, not to the original SUMO-RL class.
Retain the original software license and attribution.

## Main directory structure

```text
algorithms/
  base.py
  registry.py
  random_policy.py
  DQN/
    __init__.py
    dqn.py
    dqn_controller.py
  A2C/
    __init__.py
    a2c.py
    a2c_controller.py
configs/
features/
  road_events.py
  spillback_guard.py
scripts/
  diagnose_wait.py
  train.py
  evaluate.py
  compare.py
  compare_models.py
traffic_experiments/
  config.py
  core/rollout.py
  environment/
    factory.py
    adapters.py
  training/runner.py
  testing/runner.py
  evaluation/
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
    grid4.sumocfg
    vtypes.xml
    routes/
      traffic_normal.rou.xml
      traffic_high.rou.xml
train/
  DQN/train_dqn.py
  A2C/train_a2c.py
outputs/
  experiments/
  grid4/
```

`algorithms/` contains the learning code. `traffic_experiments/` contains the
shared simulation, training, evaluation, and reporting pipeline. JSON files in
`configs/` define individual experiments. The former top-level `training/` and
`evaluate/` directories have been replaced by this structure.

## Runtime and entry points

Run the commands below from the project root, with the project's `.venv` configured,
SUMO installed, and `SUMO_HOME` set. Dependencies include PyTorch, NumPy, pandas,
Gymnasium, PettingZoo, TraCI, and sumolib. The local environment uses Python 3.13;
`requirements.txt` records the project's pinned environment dependencies.

Use the common `scripts` entry points and choose the experiment explicitly with
`--config`. The small launchers under `train/` select a configuration internally.
In particular, `train/A2C/train_a2c.py` currently points to the DQN configuration
`grid4_guard.json`; it must be updated to a dedicated A2C configuration before use.
The registry selects the algorithm from `algorithm.name`, not from the launcher name.

## DQN configurations and training

| Configuration under `configs/` | Networks | Training reward | Red Guard |
| --- | --- | --- | --- |
| `grid4_guard.json` | Separate | Local | Enabled |
| `grid4_cooperative_mixed.json` | Separate | 50% local + 50% team mean | Enabled |
| `grid4_cooperative_shared_reward.json` | Separate | Team mean | Enabled |
| `grid4_independent.json` | Separate | Local | Disabled |
| `grid4_shared.json` | Shared weights | Local | Disabled |
| `grid4_shared_guard.json` | Shared weights | Local | Enabled |

`cross_independent.json` defines a separate single-intersection experiment.
Files ending in `_legacy_eval.json` describe evaluation settings for historical
models; they are not recovered records of the original training configuration.

For DQN, `algorithm.mode` controls parameter sharing: `independent` creates a
network, target network, optimizer, and replay buffer for each agent; `shared`
uses one set of these components across agents.

The separate setting `algorithm.shared_reward_weight` controls reward sharing:

```text
team_reward = mean(local_rewards)
training_reward_i = (1 - weight) * local_reward_i + weight * team_reward
```

Weights `0`, `0.5`, and `1` select local, mixed, and fully shared rewards.
The cooperative DQN experiments use `mode="independent"` to retain four separate
networks while sharing the objective. Parameter sharing alone does not introduce
the team-mean reward. This reward-sharing setting is implemented in the DQN
controller; A2C cooperation requires its own configuration and implementation.

Train independent DQN with Red Guard:

```bash
PYTHONPATH=. ./.venv/bin/python3 -m scripts.train --config configs/grid4_guard.json
```

Train mixed-reward cooperative DQN:

```bash
PYTHONPATH=. ./.venv/bin/python3 -m scripts.train --config configs/grid4_cooperative_mixed.json
```

The guarded Grid4 DQN configurations use the following settings:

| Parameter | Value |
| --- | --- |
| Observation / action dimensions | 58 / 13 per intersection |
| Hidden layers | Two layers of 64 units, ReLU |
| Episodes | 120 from scratch: 60 normal and 60 high |
| Scenario schedule | Four normal episodes followed by four high episodes |
| Episode duration / decision interval | 3600 s / 5 s |
| Minimum green / yellow | 5 s / 2 s |
| Optimizer / learning rate | Adam / 0.0005 |
| Gamma / batch size / replay capacity | 0.99 / 64 / 20,000 |
| Online update | Every 4 joint environment steps |
| Target synchronization | Every 500 online updates per network |
| Epsilon | Starts at 1.0; multiplied by 0.90 per episode; minimum 0.05 |
| Local reward | `-(stopped_vehicles + stopped_pedestrians) / 100` |
| Checkpoint interval | Every 20 episodes |

The local reward counts users moving below 0.1 m/s, deduplicated within each
intersection. Vehicles and pedestrians have equal weights in these configurations.
The guarded observation contains 38 base features and 20 service timers.

The common trainer seeds Python, NumPy, and PyTorch from `training.seed` and uses
`seed + episode_index` for SUMO. The historical scripts used random SUMO seeds;
the new pipeline does not promise identical training trajectories.

New experiments are written to `experiment.output_dir/experiment.name`, normally
under `outputs/experiments/`. Training refuses to overwrite an existing directory.
Outputs include `config.json`, `training_history.csv`, `training_losses.csv`,
per-episode simulation data, checkpoints, and final models. Checkpoints contain
weights and metadata, not the optimizer, replay buffer, and random-generator
states needed for exact training continuation.

A2C uses the same common runner with `algorithm.name="a2c"`. Its dedicated JSON
configuration and hyperparameters must be agreed with the A2C implementation owner.

## Red Guard and pedestrian transitions

The environment factory activates Red Guard after each reset and recomputes the
initial observations. Its implementation is in `sumo_rl/environment/red_guard.py`,
used by `TrafficSignal`.

The supervisor monitors a 120 s target without protected green for movements
with demand. It can replace an agent's requested phase with a service phase.
This is not a guarantee that every individual vehicle or pedestrian waits less
than 120 s.

When a transition closes a pedestrian signal, new entries are stopped. After
yellow, greens common to the old and new configurations can be retained; new
greens wait until the affected crossings clear. Crossing clearance takes priority
over the service target. Results therefore describe the learned policy together
with its configured supervisor.

## Experimental downstream-drain supervisor

`features/spillback_guard.py` provides an optional, evaluation-only coordinated
supervisor. It uses existing DQN weights and is disabled unless
`environment.spillback_guard.enabled` is true. It is distinct from the original
independent policy and from cooperative reward learning.

The trial detects a stopped lane-head vehicle waiting at least 120 s near its
signal, with insufficient room on its receiving lane. It requests a phase at the
next intersection to drain that lane, limits competing inflows at the upstream
intersection, then requests service for the waiting vehicle once space is
available. Requests still pass through the normal TrafficSignal and Red Guard
logic. They cannot bypass yellow times or pedestrian clearance.

The supplied configuration, `configs/grid4_spillback_trial.json`, limits each
intervention to 30 s, with a 15 s cooldown per upstream intersection. The 120 s
value is a trigger, not an individual waiting-time guarantee. This bounded trial
does not handle arbitrary multi-hop gridlock. Training with this option enabled
is explicitly rejected.

```bash
PYTHONPATH=. ./.venv/bin/python3 -m scripts.evaluate --run outputs/grid4/dqn_independent_final --config configs/grid4_spillback_trial.json --tag spillback_normal45_work0 --actions
```

Defaults select normal traffic, SUMO seed 45, event seed 0, and the model only.
Use `--scenarios high` with a different tag to evaluate the same event on high
traffic. Keep these results separate from the original controller evaluations.

In the initial normal/seed-45/roadworks case, two interventions reduced maximum
vehicle wait from 699 s to 157 s and mean active-vehicle wait from 14.39 s to
7.82 s. The corresponding high-traffic trial did not improve aggregate metrics.
These are preliminary case results, not evidence of a general improvement.

Each trial writes `spillback_events.csv` with requested and observed signal
information, and `spillback_vehicle_peaks.csv` with per-vehicle maximum waits.
`actions.csv` continues to record the learned policy's original requested actions;
coordinator requests are recorded separately in the spillback log.

For detailed read-only diagnosis, `scripts/diagnose_wait.py` uses the common
evaluation pipeline and logs waits above its threshold, vehicle IDs, routes,
lanes, leaders, and signals. Its `--help` lists the available options. Keep the
original long-wait diagnosis when reporting the supervisor's motivation.

## Fixed-Time reference

RL training and evaluation use `grid4.net.xml`, with 13 available phase requests.
The factory selects `grid4_fixed.net.xml` when evaluating `--controllers fixed`.
Both files retain the same road geometry and connections.

The updated Fixed-Time program has four main greens of 30 s, each followed by a
5 s transition, at every intersection: a 140 s cycle. Turning movements use
permissive green and must yield. Pedestrian entry closes during the second green
of each axis, leaving 35 s before the transverse axis opens. This static allowance
is distinct from the RL supervisor's occupancy-based crossing clearance.

The new program has passed structural checks and completed paired evaluations
against the historical independent DQN: normal traffic on seeds 42 and 43, high
traffic on seeds 45 and 46, and both traffic levels with SUMO seed 45 and event
seeds 0 (roadworks) and 1 (accident). These cases do not establish exhaustive
coverage or a universal ranking of controllers.
Earlier Fixed-Time results refer to the former program and must not be presented
as measurements of the updated one. Fixed-Time is a reference, not an optimized
signal plan.

## Evaluation

Evaluation keeps model weights fixed. DQN uses greedy actions (`epsilon=0`).
For a model trained by the common runner, the saved `config.json` supplies the
settings:

```bash
PYTHONPATH=. ./.venv/bin/python3 -m scripts.evaluate --run outputs/experiments/grid4_guard --tag baseline4 --scenarios normal high --seeds 42 43 --controllers model fixed
```

Historical DQN models remain in their original directories, with one
`TL_*_dqn_model.pth` file per agent. They can be evaluated directly without
conversion or retraining, using an explicit matching configuration:

```bash
PYTHONPATH=. ./.venv/bin/python3 -m scripts.evaluate --run outputs/grid4/dqn_independent_final --config configs/grid4_independent_legacy_eval.json --tag baseline4 --scenarios high --seeds 45 --controllers model fixed
```

For the historical mixed cooperative model:

```bash
PYTHONPATH=. ./.venv/bin/python3 -m scripts.evaluate --run outputs/grid4/dqn_cooperative_mixed_120 --config configs/grid4_cooperative_mixed_legacy_eval.json --tag baseline4 --scenarios high --seeds 45 --controllers model fixed
```

The loader checks agent files and network dimensions. Matching dimensions do not
prove that observation semantics or environment settings match: verify the supplied
configuration. Historical evaluation configurations retain `diff-waiting-time`
for the logged reward; its totals are not directly comparable to queue-reward
training returns.

Results are saved below the selected run directory:

```text
evaluations/<tag>/
  evaluation_config.json
  summary.csv
  model/<scenario>/seed_<seed>/
  fixed/<scenario>/seed_<seed>/
```

Each case contains `summary.json` and a simulation CSV. RL cases with Red Guard
also contain `simulation_TL_*_guard_events.csv` and
`simulation_TL_*_guard_summary.csv`. `--actions` records requested actions.
An existing evaluation tag cannot be overwritten; select a new tag for a new run.

### Accidents and roadworks

Add `--event-seeds` to select reproducible generated events:

```bash
PYTHONPATH=. ./.venv/bin/python3 -m scripts.evaluate --run outputs/grid4/dqn_independent_final --config configs/grid4_independent_legacy_eval.json --tag baseline4_events --scenarios high --seeds 45 --controllers model fixed --event-seeds 0 1
```

`features/road_events.py` selects both event type and lane. On the current Grid4
network, event seed 0 selects roadworks on `e_TL_SW_TL_NW_2`, from 600 to 2400 s;
event seed 1 selects an accident. Zero is a valid event seed, not a way to disable
events. Without `--event-seeds`, the supplied configurations use no events.

The generator saves the additional XML and `event.json` in each case directory.
Roadworks receive advance diversion information, with legal routes and unchanged
destinations. `event_diversions.csv` records the detours. `event_stops.xml` can be
used to check the actual stop timing of the accident vehicle. Match traffic seeds,
event seeds, and generated event details when comparing controllers.

## Metrics and comparison reports

`summary.csv` reports time-averaged active-user waiting times, stopped-user counts,
vehicle speed, final arrivals, entry backlog, and teleport counts. Waiting-time
means concern users present in the network, not completed-trip delays for the
entire requested demand. Individual maximum and p95 waits summarize the peak
waiting times observed for users during the simulation.

Read waits together with arrivals and backlog: low internal waiting time can
coexist with demand unable to enter. Individual waits and Red Guard service gaps
are different quantities. Variability across SUMO evaluation seeds is not the
same as variability across independently trained models.

For an evaluation tag containing matched `model` and `fixed` cases:

```bash
PYTHONPATH=. ./.venv/bin/python3 -m scripts.compare --run outputs/grid4/dqn_independent_final --tag baseline4
```

This produces `aggregate.csv` and `paired_differences.csv` inside the evaluation
directory. Differences are model minus fixed and are paired by scenario, traffic
seed, and event seed. Inspect backlog in `summary.csv` alongside these reports.

For multiple experiments trained with the common runner, use
`python -m scripts.compare_models --runs <run1> <run2> --tag <tag>`.
The tool expects saved training configurations and matching evaluation case sets;
it currently requires a root `config.json` even for historical runs that have an
evaluation snapshot. Keep historical training provenance separate rather than
inventing a missing training configuration to satisfy this requirement.

Historical independent, cooperative, and roadworks validation cases reproduced
their earlier simulation metrics after the pipeline migration. These checks
validate compatibility for those cases, not a new training or final test campaign.

## Citing the original framework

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
