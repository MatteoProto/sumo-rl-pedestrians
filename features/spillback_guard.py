"""Experimental, bounded downstream-drain requests for evaluation only.

This module returns phase requests. It never writes to TraCI, changes routes,
or bypasses TrafficSignal transitions and Red Guard. It is not a wait guarantee.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path


class SpillbackGuard:
    FIELDS = (
        "time_s", "event", "vehicle_id", "waiting_s", "upstream_tls", "upstream_link",
        "source_lane", "receiving_lane", "space_m", "required_space_m",
        "downstream_tls", "downstream_link", "policy_upstream_action",
        "requested_upstream_action", "policy_downstream_action", "requested_downstream_action",
        "actual_upstream_signal", "actual_downstream_signal",
    )

    def __init__(self, sim, config, directory):
        self.sim = sim
        self.sumo = sim.sumo
        self.threshold = float(config.get("trigger_wait_s", 120.0))
        self.max_duration = float(config.get("max_intervention_s", 30.0))
        self.cooldown = float(config.get("cooldown_s", 15.0))
        self.stopline_distance = float(config.get("stopline_distance_m", 10.0))
        self.margin = float(config.get("space_margin_m", 2.0))
        if not all(math.isfinite(value) for value in (
                self.threshold, self.max_duration, self.cooldown,
                self.stopline_distance, self.margin)):
            raise ValueError("Spillback parameters must be finite")
        if min(self.threshold, self.max_duration, self.stopline_distance) <= 0 or min(self.cooldown, self.margin) < 0:
            raise ValueError("Invalid spillback timing or space parameters")
        if not all(getattr(ts, "red_guard_enabled", False)
                   for ts in sim.traffic_signals.values()):
            raise ValueError("The spillback trial requires Red Guard at every controlled intersection")
        self.links = {tid: self.sumo.trafficlight.getControlledLinks(tid)
                      for tid in sim.traffic_signals}
        self.session = None
        self.last_request = None
        self.next_allowed = {}
        self.interventions = 0
        self.directory = Path(directory)
        self.handle = (self.directory / "spillback_events.csv").open(
            "w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.handle, fieldnames=self.FIELDS)
        self.writer.writeheader()

    def _space(self, lane):
        vehicles = self.sumo.lane.getLastStepVehicleIDs(lane)
        if not vehicles:
            return float(self.sumo.lane.getLength(lane))
        api = self.sumo.vehicle
        return max(0.0, min(api.getLanePosition(v) - api.getLength(v) for v in vehicles))

    def _destination(self, tls_id, index, incoming_lane):
        for incoming, outgoing, _via in self.links[tls_id][index] or ():
            if incoming == incoming_lane:
                return outgoing
        return None

    def _feeders(self, tls_id, lane):
        return {i for i, group in enumerate(self.links[tls_id])
                if any(link[1] == lane for link in group or ())}

    def _phase(self, tls_id, index, receiving_lane=None):
        ts = self.sim.traffic_signals[tls_id]
        feeders = self._feeders(tls_id, receiving_lane) - {index} if receiving_lane else set()
        candidates = [i for i, phase in enumerate(ts.green_phases)
                      if phase.state[index] == "G"
                      and not any(phase.state[k] in "Gg" for k in feeders)]
        return self._least_change(tls_id, candidates)

    def _least_change(self, tls_id, candidates):
        if not candidates:
            return None
        ts = self.sim.traffic_signals[tls_id]
        old = self.sumo.trafficlight.getRedYellowGreenState(tls_id)
        return min(candidates, key=lambda i: (
            i != ts.green_phase,
            sum(a != b for a, b in zip(old, ts.green_phases[i].state)), i))

    def _avoid_lane(self, tls_id, lane, policy_action):
        ts = self.sim.traffic_signals[tls_id]
        feeders = self._feeders(tls_id, lane)
        def permits(index):
            return not any(ts.green_phases[index].state[k] in "Gg" for k in feeders)
        if permits(policy_action):
            return policy_action
        return self._least_change(tls_id, [i for i in range(len(ts.green_phases)) if permits(i)])

    def _downstream(self, lane, upstream_tls, active_agents):
        api = self.sumo.vehicle
        vehicles = self.sumo.lane.getLastStepVehicleIDs(lane)
        if not vehicles:
            return None
        head = max(vehicles, key=api.getLanePosition)
        if api.getStopState(head):
            return None
        for tls_id, index, _distance, _state in api.getNextTLS(head):
            if tls_id == upstream_tls or tls_id not in active_agents:
                continue
            index = int(index)
            destination = self._destination(tls_id, index, lane)
            if destination is None:
                return None
            required = api.getLength(head) + api.getMinGap(head) + self.margin
            # This bounded trial does not attempt to resolve multi-hop gridlock.
            if self._space(destination) < required:
                return None
            if self._phase(tls_id, index) is not None:
                return tls_id, index
        return None

    def _candidate(self, actions):
        api = self.sumo.vehicle
        now = float(self.sim.sim_step)
        eligible = []
        for vehicle in api.getIDList():
            wait = float(api.getWaitingTime(vehicle))
            if wait < self.threshold or api.getSpeed(vehicle) >= 0.1 or api.getStopState(vehicle):
                continue
            lane = api.getLaneID(vehicle)
            lane_vehicles = self.sumo.lane.getLastStepVehicleIDs(lane)
            if not lane_vehicles or max(lane_vehicles, key=api.getLanePosition) != vehicle:
                continue
            signals = api.getNextTLS(vehicle)
            if not signals:
                continue
            tls_id, index, distance, _state = signals[0]
            if tls_id not in actions or distance > self.stopline_distance or now < self.next_allowed.get(tls_id, 0.0):
                continue
            index = int(index)
            receiving = self._destination(tls_id, index, lane)
            if receiving is None:
                continue
            required = api.getLength(vehicle) + api.getMinGap(vehicle) + self.margin
            space = self._space(receiving)
            if space >= required:
                continue
            downstream = self._downstream(receiving, tls_id, actions)
            if downstream is None or self._phase(tls_id, index, receiving) is None:
                continue
            if self._avoid_lane(tls_id, receiving, actions[tls_id]) is None:
                continue
            eligible.append(dict(vehicle_id=vehicle, waiting_s=wait, upstream_tls=tls_id,
                                 upstream_link=index, source_lane=lane, receiving_lane=receiving,
                                 required_space_m=required, space_m=space,
                                 downstream_tls=downstream[0], downstream_link=downstream[1],
                                 started_s=now))
        return min(eligible, key=lambda item: (-item["waiting_s"], item["vehicle_id"])) if eligible else None

    def _log(self, event, context):
        row = {key: value for key, value in context.items() if key in self.FIELDS}
        row.update(time_s=float(self.sim.sim_step), event=event)
        self.writer.writerow(row)
        self.handle.flush()

    def _finish(self, reason):
        self._log(reason, self.session)
        self.next_allowed[self.session["upstream_tls"]] = float(self.sim.sim_step) + self.cooldown
        self.session = None

    def filter_actions(self, actions):
        requested = dict(actions)
        self.last_request = None
        now = float(self.sim.sim_step)
        api = self.sumo.vehicle
        if self.session is not None:
            session = self.session
            if (session["vehicle_id"] not in api.getIDList()
                    or api.getLaneID(session["vehicle_id"]) != session["source_lane"]):
                self._finish("left_source_lane")
            elif now - session["started_s"] >= self.max_duration:
                self._finish("time_limit")
        if self.session is None:
            self.session = self._candidate(actions)
            if self.session is None:
                return requested
            self.interventions += 1
            self._log("started", self.session)
        session = self.session
        upstream = session["upstream_tls"]
        session["waiting_s"] = float(api.getWaitingTime(session["vehicle_id"]))
        session["space_m"] = self._space(session["receiving_lane"])
        downstream = self._downstream(session["receiving_lane"], upstream, actions)
        if downstream is not None:
            session["downstream_tls"], session["downstream_link"] = downstream
            tls_id, index = downstream
            phase = self._phase(tls_id, index)
            if phase is not None:
                requested[tls_id] = phase
        if session["space_m"] >= session["required_space_m"]:
            phase = self._phase(upstream, session["upstream_link"], session["receiving_lane"])
            stage = "release_request"
        else:
            phase = self._avoid_lane(upstream, session["receiving_lane"], actions[upstream])
            stage = "drain_request"
        if phase is not None:
            requested[upstream] = phase
        downstream_tls = session["downstream_tls"]
        context = {
            **session, "policy_upstream_action": actions[upstream],
            "requested_upstream_action": requested[upstream],
            "policy_downstream_action": actions[downstream_tls],
            "requested_downstream_action": requested[downstream_tls],
        }
        self._log(stage, context)
        self.last_request = context
        return requested

    def after_step(self):
        if self.last_request is None:
            return
        context = dict(self.last_request)
        for side in ("upstream", "downstream"):
            state = self.sumo.trafficlight.getRedYellowGreenState(context[f"{side}_tls"])
            context[f"actual_{side}_signal"] = state[context[f"{side}_link"]]
        self._log("after_step", context)

    def close(self):
        try:
            if self.session is not None:
                self._log("episode_end", self.session)
            with (self.directory / "spillback_vehicle_peaks.csv").open(
                    "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["vehicle_id", "max_wait_s"])
                writer.writerows(sorted(self.sim.max_vehicle_wait_by_id.items(),
                                       key=lambda item: (-item[1], item[0])))
        finally:
            self.handle.close()
