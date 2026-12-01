"""Environment reward implementations and selection from experiment parameters.

Built-in reward functions are provided by TrafficSignal. Custom rewards here
are callable functions accepted by its existing reward_fn interface.
"""
from __future__ import annotations

from typing import Callable


def _stopped_users(ts):
    """Collect stopped user IDs, deduplicated across input lanes and walking areas."""
    vehicle_ids = set()
    pedestrian_edges = set()
    for lane in ts.lanes:
        if ts.lanes_type[lane] == "pedestrian":
            pedestrian_edges.add(ts.sumo.lane.getEdgeID(lane))
        else:
            vehicle_ids.update(ts.sumo.lane.getLastStepVehicleIDs(lane))
    pedestrian_ids = set()
    for edge in pedestrian_edges:
        pedestrian_ids.update(ts.sumo.edge.getLastStepPersonIDs(edge))
    stopped_vehicles = {v for v in vehicle_ids if 0 <= ts.sumo.vehicle.getSpeed(v) < 0.1}
    stopped_pedestrians = {p for p in pedestrian_ids if 0 <= ts.sumo.person.getSpeed(p) < 0.1}
    return stopped_vehicles, stopped_pedestrians


def vehicle_pedestrian_queue_reward(ts, vehicle_weight=1.0, pedestrian_weight=1.0, scale=100.0):
    """Penalize the number of stopped vehicles and pedestrians."""
    vehicles, pedestrians = _stopped_users(ts)
    return -(vehicle_weight * len(vehicles) + pedestrian_weight * len(pedestrians)) / scale


def queue_long_wait_reward(ts, vehicle_weight=1.0, pedestrian_weight=1.0,
                           scale=100.0, long_wait_weight=1.0, wait_reference_s=60.0):
    """Queue reward with an additional convex penalty for currently stopped pedestrians.

    getWaitingTime() is CURRENT uninterrupted waiting time, not the person's total
    historical delay. This reward does NOT enforce a hard deadline.
    """
    vehicles, pedestrians = _stopped_users(ts)
    long_wait = sum((ts.sumo.person.getWaitingTime(p) / wait_reference_s) ** 2 for p in pedestrians)
    return -(vehicle_weight * len(vehicles) + pedestrian_weight * len(pedestrians)
             + long_wait_weight * long_wait) / scale



def resolve_reward(config: dict) -> str | Callable:
    """Return a callable or SUMO-RL built-in reward name."""
    name = config.get("name", "queue_vehicle_pedestrian")
    if name == "queue_vehicle_pedestrian":
        weight_v = float(config.get("vehicle_weight", 1.0))
        weight_p = float(config.get("pedestrian_weight", 1.0))
        scale = float(config.get("scale", 100))
        if scale <= 0 or min(weight_v, weight_p) < 0:
            raise ValueError("Reward scale > 0 and weights >= 0 required")
        def reward(signal):
            return vehicle_pedestrian_queue_reward(signal, weight_v, weight_p, scale)
        return reward
    if name == "queue_long_wait":
        weight_v = float(config.get("vehicle_weight", 1.0))
        weight_p = float(config.get("pedestrian_weight", 1.0))
        scale = float(config.get("scale", 100.0))
        gamma = float(config.get("long_wait_weight", 1.0))
        reference = float(config.get("wait_reference_s", 60.0))
        if min(scale, reference) <= 0 or min(weight_v, weight_p, gamma) < 0:
            raise ValueError("Invalid queue_long_wait weights or scaling")
        def reward(signal):
            return queue_long_wait_reward(signal, weight_v, weight_p, scale, gamma, reference)
        return reward
    if name in {
            "diff-waiting-time",
            "diff-quadratic-waiting-time",
            "queue",
            "average-speed",
            "pressure",
            "co2",
        }:
        return name
    raise ValueError(f"Unknown reward {name!r}; register it in rewards.py")
