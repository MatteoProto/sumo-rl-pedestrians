"""Creates SUMO scenarios and optional functionality, without importing algorithms."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from traffic_experiments.config import project_path
from traffic_experiments.rewards import resolve_reward


def _observation_class(name: str):
    from sumo_rl.environment.observations import (
        DefaultObservationFunction, RedGuardObservationFunction,
        RedGuardDownstreamObservationFunction,
    )
    return {
        "default": DefaultObservationFunction,
        "guard": RedGuardObservationFunction,
        "downstream": RedGuardDownstreamObservationFunction,
    }[name]


def create_environment(cfg: dict, scenario: str, seed: int, prefix: Path,
                       fixed: bool = False, event_seed: int | None = None):
    """Return (parallel PettingZoo env, post-reset cleanup factory)."""
    from sumo_rl.environment.env import parallel_env
    ecfg = cfg["environment"]
    prefix.parent.mkdir(parents=True, exist_ok=True)
    net_file = project_path(ecfg["net_file"])
    route_file = project_path(ecfg["route_files"][scenario])
    for item in (net_file, route_file):
        if not item.is_file():
            raise FileNotFoundError(f"SUMO input missing: {item}")
    additional_files = [str(project_path(f)) for f in ecfg.get("additional_files", [])]
    event_file = None
    if event_seed is not None:
        # Event generator currently supports a grid4-like network with four TL_ IDs.
        # Refuse misleading runs on unsupported networks instead of silently proceeding.
        if not ecfg.get("event_generator", False):
            raise ValueError("Road events not configured for this scenario")
        from features.road_events import create_event
        event_file = create_event(prefix.parent, event_seed, str(net_file))
        additional_files.append(str(event_file))
    arguments = ["--no-step-log", "true"]
    if additional_files:
        arguments = ["--additional-files", ",".join(additional_files)] + arguments
    if event_file is not None:
        arguments += ["--stop-output", str(prefix.parent / "event_stops.xml"), "--device.rerouting.mode", "8"]

    if any(any(char.isspace() for char in argument) for argument in arguments):
        raise ValueError("SUMO input/output paths may not contain whitespace: the unchanged SUMO-RL core splits additional_sumo_cmd on spaces")

    env = parallel_env(
        net_file=str(net_file), route_file=str(route_file), out_csv_name=str(prefix),
        use_gui=bool(ecfg.get("use_gui", False)), fixed_ts=fixed,
        single_agent=False, sumo_seed=int(seed),
        ts_ids=ecfg.get("ts_ids"),
        num_seconds=int(ecfg.get("num_seconds", 3600)),
        delta_time=int(ecfg.get("delta_time", 5)),
        yellow_time=int(ecfg.get("yellow_time", 2)),
        min_green=int(ecfg.get("min_green", 5)),
        max_green=int(ecfg.get("max_green", 50)),
        observation_class=_observation_class(ecfg.get("observation", "default") if not fixed else "default"),
        reward_fn=resolve_reward(ecfg.get("reward", {"name": "queue"})),
        additional_sumo_cmd=" ".join(arguments),
        sumo_warnings=bool(ecfg.get("sumo_warnings", False)),
    )
    return env, event_file


def setup_after_reset(env, cfg: dict, event_file: str | None = None, fixed: bool = False):
    """Initialize the guard AFTER reset, and install road diversions if requested.

    Return (initial observations, cleanup function).  The PettingZoo reset
    returns observations before the guard has been configured.
    """
    cleanup: Callable[[], Any] = lambda: None
    if event_file:
        from features.road_events import attach_event_diversions
        cleanup = attach_event_diversions(env.unwrapped.env, event_file)
    if not fixed and cfg["environment"].get("red_guard", {}).get("enabled", False):
        guard = cfg["environment"]["red_guard"]
        try:
            for signal in env.unwrapped.env.traffic_signals.values():
                signal.configure_red_guard(
                    max_red=float(guard.get("max_red", 120.0)),
                    pedestrian_clearance_speed=float(guard.get("pedestrian_clearance_speed", 0.8)),
                )
        except Exception:
            cleanup()
            raise
    observations = {agent: env.unwrapped.env.traffic_signals[agent].compute_observation()
                    for agent in env.agents}
    return observations, cleanup


def save_episode_metrics(env, prefix: Path, enabled: bool):
    if enabled:
        env.unwrapped.env.save_csv(str(prefix), 1)


def save_guard_diagnostics(env, prefix: Path):
    for signal in env.unwrapped.env.traffic_signals.values():
        if getattr(signal, "red_guard_enabled", False):
            signal.save_red_guard(str(prefix) + f"_{signal.id}_guard")
