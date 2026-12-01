"""Shared simulation loop for training and testing: NO scenario-specific IDs."""
from __future__ import annotations

import csv
import random
import statistics
from pathlib import Path

import numpy as np

from algorithms.registry import new_controller
from traffic_experiments.environment.adapters import spaces_from_env
from traffic_experiments.environment.factory import create_environment, setup_after_reset
from traffic_experiments.evaluation.metrics import save_episode_metrics, save_guard_diagnostics


def _summary(metrics):
    """Explicitly distinguish time-averaged *current* values from final counters."""
    mean_metrics = {
        "mean_active_vehicle_wait_s": "system_mean_waiting_time",
        "mean_active_pedestrian_wait_s": "system_mean_waiting_time_pedestrians",
        "mean_stopped_vehicles": "system_total_stopped",
        "mean_stopped_pedestrians": "system_total_stopped_pedestrians",
        "mean_vehicle_speed_m_s": "system_mean_speed",
    }
    last_metrics = {
        "arrived_vehicles": "system_total_arrived",
        "arrived_pedestrians": "system_total_arrived_pedestrians",
        "teleported_vehicles": "system_total_teleported",
        "last_backlog_vehicles": "system_total_backlogged",
    }
    return {
        **{name: float(statistics.mean(float(m[field]) for m in metrics if field in m))
           for name, field in mean_metrics.items() if any(field in m for m in metrics)},
        **{name: float(metrics[-1][field]) for name, field in last_metrics.items()
           if metrics and field in metrics[-1]},
    }


def run_episode(cfg: dict, scenario: str, seed: int, prefix: Path,
                controller=None, training=False, fixed=False, event_seed=None,
                model_directory: Path | None = None, record_actions=False):
    """Simulate one episode and return (controller, summary).

    When controller=None and fixed=False construct a new policy with dynamic spaces;
    in evaluation, model_directory loads weights the first time.  Training passes
    the returned controller into the next episode to continue learning.
    """
    prefix = Path(prefix)
    spillback_config = cfg["environment"].get("spillback_guard", {})
    use_spillback = bool(spillback_config.get("enabled", False) and not fixed)
    if training and use_spillback:
        raise ValueError("The spillback supervisor is an evaluation-only trial; do not enable it for training")
    env, event_file = create_environment(cfg, scenario, seed, prefix, fixed=fixed, event_seed=event_seed)
    spillback = None
    cleanup = lambda: None
    action_log = []
    totals = {}
    try:
        state, _ = env.reset()
        state, cleanup = setup_after_reset(env, cfg, event_file, fixed=fixed)
        dims = spaces_from_env(env)
        if not fixed:
            if controller is None:
                controller = new_controller(dims, cfg["algorithm"])
                if model_directory is not None:
                    controller.load(model_directory)
            elif controller.spaces != dims:
                # Shared policy can be deployed on new intersections with compatible spaces.
                if not (getattr(controller, "mode", "independent") == "shared"
                        and set(controller.spaces.values()) == set(dims.values())):
                    raise ValueError(f"Observation/action spaces changed: {controller.spaces} -> {dims}")
                if set(controller.spaces) != set(dims):
                    controller = new_controller(dims, cfg["algorithm"])
                    if model_directory is None:
                        raise ValueError("For deployment to new intersections, supply model_directory")
                    controller.load(model_directory)
        if use_spillback:
            from features.spillback_guard import SpillbackGuard
            spillback = SpillbackGuard(env.unwrapped.env, spillback_config, prefix.parent)
        totals = {a: 0.0 for a in env.possible_agents}
        decisions = 0
        while env.agents:
            actions = {a: (0 if fixed else controller.act(a, state[a], explore=training))
                       for a in env.agents}
            policy_actions = actions
            if spillback is not None:
                actions = spillback.filter_actions(policy_actions)
            next_state, rewards, terminated, truncated, info = env.step(actions)
            if spillback is not None:
                spillback.after_step()
            for agent, reward in rewards.items():
                totals[agent] += float(reward)
            decisions += 1
            if record_actions:
                action_log.extend({"step": decisions, "agent": a, "requested_action": v}
                                  for a, v in policy_actions.items())
            if training and not fixed:
                transitions = {}
                for a, action in actions.items():
                    done = bool(terminated.get(a, False) or truncated.get(a, False))
                    # PettingZoo may omit final observations on truncation.
                    # This is a finite-horizon task: do not bootstrap across episodes.
                    nxt = next_state.get(a, state[a])
                    transitions[a] = (state[a], action, rewards[a], nxt, done)
                controller.observe(transitions)
            state = next_state
        metrics = env.unwrapped.env.metrics
        result = {"scenario": scenario, "seed": int(seed), "event_seed": event_seed,
                  "controller": "fixed" if fixed else cfg["algorithm"]["name"],
                  "guard_enabled": bool(cfg["environment"].get("red_guard", {}).get("enabled", False) and not fixed),
                  "decision_steps": decisions, "reward_total": sum(totals.values()),
                  **_summary(metrics)}
        sim = env.unwrapped.env
        result["spillback_enabled"] = spillback is not None
        if spillback is not None:
            result["spillback_interventions"] = spillback.interventions

        for category, peaks in (
            ("vehicle", sim.max_vehicle_wait_by_id),
            ("pedestrian", sim.max_pedestrian_wait_by_id),
        ):
            values = np.array(list(peaks.values()), dtype=float)

            result[f"{category}_p95_wait_s"] = (
                float(np.percentile(values, 95)) if values.size else 0.0
            )
            result[f"{category}_max_wait_s"] = (
                float(values.max()) if values.size else 0.0
            )
        for agent, value in totals.items():
            result[f"reward_{agent}"] = value
        save_episode_metrics(env, prefix, enabled=not training or cfg["training"].get("save_sim_csv", True))
        if record_actions:
            with (prefix.parent / "actions.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["step", "agent", "requested_action"])
                writer.writeheader()
                writer.writerows(action_log)
        return controller, result
    finally:
        try:
            try:
                save_guard_diagnostics(env, prefix)
            finally:
                if spillback is not None:
                    spillback.close()
        finally:
            try:
                cleanup()
            finally:
                env.close()
