"""Observation functions for traffic signals."""

from abc import abstractmethod

import numpy as np
from gymnasium import spaces

from .traffic_signal import TrafficSignal


class ObservationFunction:
    """Abstract base class for observation functions."""

    def __init__(self, ts: TrafficSignal):
        self.ts = ts

    @abstractmethod
    def __call__(self):
        pass

    @abstractmethod
    def observation_space(self):
        pass


class DefaultObservationFunction(ObservationFunction):
    """Default observation function for traffic signals."""

    def __init__(self, ts: TrafficSignal):
        super().__init__(ts)

    def __call__(self) -> np.ndarray:
        phase_id = [1 if self.ts.green_phase == i else 0 for i in range(self.ts.num_green_phases)]
        min_green = [0 if self.ts.time_since_last_phase_change < self.ts.min_green + self.ts.yellow_time else 1]
        density = self.ts.get_lanes_density()
        queue = self.ts.get_lanes_queue()
        return np.array(phase_id + min_green + density + queue, dtype=np.float32)

    def observation_space(self) -> spaces.Box:
        size = self.ts.num_green_phases + 1 + 2 * len(self.ts.lanes)
        return spaces.Box(low=np.zeros(size, dtype=np.float32), high=np.ones(size, dtype=np.float32))


class RedGuardObservationFunction(DefaultObservationFunction):
    """Add normalized demand-without-protected-green timers to the default state.

    One timer per SUMO signal index, including pedestrian movements.
    These are service timers, not individual vehicle or pedestrian waits.
    Observations only read guard data; they never update the supervisor.
    """

    def __init__(self, ts: TrafficSignal):
        super().__init__(ts)
        self.num_movements = len(ts.green_phases[0].state)

    def __call__(self) -> np.ndarray:
        observation = super().__call__()
        timers = np.zeros(self.num_movements, dtype=np.float32)

        # reset() computes observations before configure_red_guard() is called.
        if getattr(self.ts, "red_guard_enabled", False):
            now = float(self.ts.env.sim_step)
            for index, since in self.ts._guard_since.items():
                timers[index] = np.clip(
                    (now - since) / self.ts.guard_max_red, 0.0, 1.0
                )

        return np.concatenate((observation, timers))

    def observation_space(self) -> spaces.Box:
        size = super().observation_space().shape[0] + self.num_movements
        return spaces.Box(low=np.zeros(size, dtype=np.float32), high=np.ones(size, dtype=np.float32))


class _DownstreamObservationMixin:
    """Append vehicle-lane downstream density after any base observation."""

    def __init__(self, ts: TrafficSignal):
        super().__init__(ts)
        self.outgoing_vehicle_lanes = sorted({
            lane for lane in ts.out_lanes if ts.out_lanes_type[lane] == "vehicle"
        })

    def __call__(self) -> np.ndarray:
        observation = super().__call__()
        outgoing_density = np.array([
            np.clip(self.ts.get_lane_density(lane), 0.0, 1.0)
            for lane in self.outgoing_vehicle_lanes
        ], dtype=np.float32)
        return np.concatenate((observation, outgoing_density))

    def observation_space(self) -> spaces.Box:
        size = super().observation_space().shape[0] + len(self.outgoing_vehicle_lanes)
        return spaces.Box(low=np.zeros(size, dtype=np.float32),
                          high=np.ones(size, dtype=np.float32), dtype=np.float32)


class DownstreamObservationFunction(_DownstreamObservationMixin, DefaultObservationFunction):
    """Default observation + downstream density, without Red Guard timers."""


class RedGuardDownstreamObservationFunction(_DownstreamObservationMixin, RedGuardObservationFunction):
    """Default observation + Red Guard timers + downstream density."""
