# Traffic Signal Control with Reinforcement Learning

A SUMO traffic signal control project that considers both vehicles and pedestrians.
The `grid4` network consists of four interconnected intersections: `TL_NW`, `TL_NE`, `TL_SW`, and `TL_SE`.

This documentation covers **Independent DQN** and the **Fixed-Time** reference controller.
A2C and cooperative controllers are outside the scope of this README.

## Code origins and attribution

The project is developed in the `MatteoProto/sumo-rl-pedestrians` fork, based on
[SUMO-RL by Lucas Alegre](https://github.com/LucasAlegre/sumo-rl).
SUMO simulates traffic and natively supports pedestrians; TraCI connects the simulator to Python.
SUMO-RL provides Gymnasium and PettingZoo interfaces.

The base `TrafficSignal` class comes from SUMO-RL. The project team added pedestrian
extensions to observations and the metrics used by the reward function.
The `dqn.py` module implements the Q-network, epsilon-greedy action selection,
replay buffer, and DQN update, using PyTorch for neural networks and gradient computation.

The Red Guard supervisor and its subsequent transition correction are project
extensions developed with assistance. The indiscriminate all-red hold corrected
during testing belonged to the added supervisor, not to the original SUMO-RL class.
Retain the original software license and attribution.

## Main directory structure

```text
sumo_rl/
  environment/
    env.py
    observations.py
    traffic_signal.py
  nets/grid4/
    grid4.net.xml
    grid4.sumocfg
    vtypes.xml
    routes/
      traffic_normal.rou.xml
      traffic_high.rou.xml
    events/
      accident.add.xml
      roadworks.add.xml
training/DQN/independent/
  dqn.py
  train_grid4_mixed.py
evaluate/
  analyze_results.py
  events/road_events.py
  DQN/independent/
    evaluate_grid4.py
    evaluate_fixed_grid4.py
tests/
  test_gymnasium.py
  test_pettingzoo.py
outputs/
  grid4/
    dqn_independent_final/
    dqn_independent_ped10_240/
    dqn_independent_ped12_40/
    dqn_independent_ped12_120/
    fixed_time/
  analysis/
```

`outputs/` stores models, training histories, and evaluations; a separate `results/`
directory is unnecessary. The Gymnasium and PettingZoo tests check the interfaces
on example scenarios and do not replace evaluation on the project's network.

## Runtime environment

The commands below assume that a Python virtual environment named `.venv` is
already configured, SUMO is available, and `SUMO_HOME` is set. Dependencies include
PyTorch, NumPy, Gymnasium, PettingZoo, TraCI, and sumolib.
The analysis script requires Python 3.10 or later and uses only the standard library.

Run all commands from the **project root**, which contains `sumo_rl/`, `training/`,
and `evaluate/`. Scripts resolve relative paths from this directory.
Command-line simulations use `use_gui=False`.

## Independent DQN training

```bash
PYTHONPATH=. ./.venv/bin/python3 training/DQN/independent/train_grid4_mixed.py
```

Current experiment configuration:

| Parameter | Value |
| --- | --- |
| Agents | Four separate networks, without parameter sharing |
| Q-network | 58 inputs, two hidden layers of 64 units, 13 outputs |
| Observations | `RedGuardObservationFunction`: 38 base features and 20 service timers |
| Episodes | 120 from scratch, 60 normal and 60 high |
| Scenario schedule | Four normal episodes followed by four high episodes |
| Episode duration | 3600 simulated seconds |
| Decision interval | 5 s |
| Minimum green / yellow | 5 s / 2 s |
| Optimizer | Adam, learning rate 0.0005 |
| Gamma / batch size / replay buffer | 0.99 / 64 / 20,000 transitions |
| Online network update | Every 4 environment steps |
| Target network synchronization | Every 500 weight updates per agent |
| Epsilon | Initial value 1.0, per-episode decay 0.90, minimum 0.05 |
| Training reward | `-(stopped_vehicles + stopped_pedestrians) / 100` |
| Checkpoints | Network weights saved every 20 episodes |

The trainer uses pedestrian weight 1 and writes new runs to
`outputs/grid4/dqn_independent_ped10_120/`. It stops if that directory
already exists. The local reward counts vehicles and pedestrians moving
below 0.1 m/s with equal weights. Training seeds are random.

The selected model's evaluated weights are stored in
`outputs/grid4/dqn_independent_final/models/`. The evaluation script loads
these weights by default.

| Output directory under `outputs/grid4/` | Contents |
| --- | --- |
| `dqn_independent_final` | Selected 120-episode model, pedestrian weight 1 |
| `dqn_independent_ped10_240` | Completed 240-episode run, pedestrian weight 1, including the episode-40 checkpoint |
| `dqn_independent_ped12_40` | Completed 40-episode run, pedestrian weight 1.2 |
| `dqn_independent_ped12_120` | Completed 120-episode run, pedestrian weight 1.2 |
| `fixed_time` | Fixed-Time evaluation results |

Checkpoints contain weights only, not the full state required to resume training
exactly. Repeating training also requires controlling the random sources used by
SUMO, exploration, network initialization, and replay sampling.

## Supervisor and pedestrian transitions

Use the corrected version of `sumo_rl/environment/traffic_signal.py` for the RL
controllers being compared. The supervisor monitors a 120 s threshold without
protected green for movements with demand. This threshold does not guarantee
that every individual user crosses or starts moving within 120 s.

During a transition, the controller retains green signals that are already active
and shared by the current and target phases. Closing movements remain blocked,
and new green signals are activated after the affected pedestrian crossings clear.
If no green signals can be retained, the junction remains all red. No timeout
releases blocked movements while pedestrians are still present.

In the PettingZoo scripts, activate the guard **after every `env.reset()`**, since
reset recreates the `TrafficSignal` objects:

```python
for signal in env.unwrapped.env.traffic_signals.values():
    signal.configure_red_guard(max_red=120)
```

Then recompute the initial observations, as done in the project's DQN scripts.
When comparing DQN and A2C, agree on the environment version, observations, reward,
constraints, and supervisor configuration. Attribute results to the policy together
with its supervisor. The Fixed-Time script uses `fixed_ts=True` and the static
signal program defined in the network.

## DQN and Fixed-Time evaluation

Set the same `scenario` (`"normal"` or `"high"`) and SUMO `seed` in both
evaluation scripts before comparing the controllers. The DQN script loads the
four selected weights from `dqn_independent_final/models` by default.

Set `use_events = False` in both evaluators for a run without road events.
For an accident or roadworks, set `use_events = True` and use the same
`event_seed` in both scripts. The SUMO seed controls traffic randomness,
while the event seed selects the event type and lane. Before comparing
results, check that both scripts use the same settings.

Commands:

```bash
PYTHONPATH=. ./.venv/bin/python3 evaluate/DQN/independent/evaluate_grid4.py
PYTHONPATH=. ./.venv/bin/python3 evaluate/DQN/independent/evaluate_fixed_grid4.py
```

DQN evaluation uses fixed weights, `epsilon=0`, 58 observations, and the active
supervisor. Comparisons must use the same network, scenario, seed, and duration.
The current Fixed-Time program is a static reference, not an optimized baseline.

Both evaluators select the output directory automatically. Examples for
runs without events:

```text
outputs/grid4/dqn_independent_final/evaluation_normal/seed48/
outputs/grid4/dqn_independent_final/evaluation_high/seed48/
outputs/grid4/fixed_time/evaluation_normal/seed48/
outputs/grid4/fixed_time/evaluation_high/seed48/
```

The main evaluation CSV contains simulation metrics; `evaluation_rewards.csv`
contains each agent's total reward. The `*_guard_summary.csv` files report maximum
monitored service gaps and threshold exceedances. Additional diagnostic CSVs
record lanes, transitions, and supervisor interventions and can be archived separately.
The evaluation reward currently logged is `diff-waiting-time`; its numerical value
should not be compared directly with the queue-based training reward.

With `use_events = True`, both evaluators use the directory pattern
`evaluation_{scenario}_events/seed{seed}_event{event_seed}/`.
`evaluate/events/road_events.py` selects the event type and lane from the event
seed and saves the generated XML and metadata with the results. In the current
generator, event seed 0 selects roadworks and event seed 1 selects an accident.
Roadworks trigger advance detours that preserve vehicle destinations.
The diversion log records the route changes, and the stop log records the
actual timing of the accident vehicle's stop.

## Results analysis

```bash
./.venv/bin/python3 evaluate/analyze_results.py --seeds 48 49
```

The analyzer scans standard evaluations without events. The event results are
stored separately and require their own comparison.

The script creates the following files in `outputs/analysis/`:

- `report.md`: tables and a descriptive summary in Italian.
- `results_by_seed.csv`: metrics for each evaluation.
- `summary.csv`: means and sample standard deviations across seeds.
- `comparisons.csv`: absolute and percentage differences on shared seeds.

To add A2C, cooperative configurations, or a single intersection, update the
`EXPERIMENTS` list at the top of the script. Use distinct network identifiers for
different problems. The script does not start SUMO or modify source CSV files.

Mean waiting time concerns users currently in the network; arrivals and backlog
are final counts. Interpret waiting times, speeds, arrivals, unmet entry demand,
and pedestrian performance together. Variability across evaluation seeds is
not equivalent to variability across independent training runs.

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
