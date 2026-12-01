"""Read-only vehicle-wait diagnostics using the existing evaluation pipeline.

No changes to policies, rewards, signal scheduling, or event diversions.
Only getters are used by the observer, once after each normal SUMO step.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from traffic_experiments.core import rollout
from traffic_experiments.testing.runner import evaluate


FIELDS = (
    "time_s", "vehicle_id", "waiting_s", "speed_m_s", "road_id", "lane_id",
    "lane_position_m", "vehicle_class", "allowed_speed_m_s", "stop_state",
    "route_index", "route_next_edge", "remaining_route", "best_lanes",
    "lane_allowed", "lane_disallowed", "lane_links", "leader_id", "leader_gap_m",
    "leader_road", "leader_lane", "leader_speed_m_s", "leader_waiting_s",
    "next_tls_id", "next_tls_index", "next_tls_distance_m", "next_tls_signal",
    "tls_full_state", "tls_phase_index", "guard_enabled", "guard_requested_action",
    "guard_applied_action",
)


class WaitObserver:
    def __init__(self, sim, directory, threshold):
        self.sim = sim
        self.directory = Path(directory)
        self.threshold = threshold
        self.peak_context = {}
        self.handle = (self.directory / "vehicle_long_waits.csv").open(
            "w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.handle, fieldnames=FIELDS)
        self.writer.writeheader()

    def sample(self):
        sim = self.sim
        api = sim.sumo.vehicle
        active = sorted(api.getIDList())
        for vehicle in active:
            # The environment already updates these peaks every simulation step.
            if sim.max_vehicle_wait_by_id.get(vehicle, 0.0) < self.threshold:
                continue
            wait = float(api.getWaitingTime(vehicle))
            if wait < self.threshold:
                continue
            row = self.snapshot(vehicle, wait)
            self.writer.writerow(row)
            if wait > self.peak_context.get(vehicle, {}).get("waiting_s", -1.0):
                self.peak_context[vehicle] = row
        self.handle.flush()

    def snapshot(self, vehicle, wait):
        sim = self.sim
        sumo = sim.sumo
        api = sumo.vehicle
        route = tuple(api.getRoute(vehicle))
        index = int(api.getRouteIndex(vehicle))
        lane = api.getLaneID(vehicle)
        row = dict.fromkeys(FIELDS, "")
        row.update(
            time_s=float(sim.sim_step), vehicle_id=vehicle, waiting_s=wait,
            speed_m_s=float(api.getSpeed(vehicle)), road_id=api.getRoadID(vehicle),
            lane_id=lane, lane_position_m=float(api.getLanePosition(vehicle)),
            vehicle_class=api.getVehicleClass(vehicle),
            allowed_speed_m_s=float(api.getAllowedSpeed(vehicle)),
            stop_state=int(api.getStopState(vehicle)), route_index=index,
            route_next_edge=route[index + 1] if 0 <= index < len(route) - 1 else "",
            remaining_route=json.dumps(route[max(index, 0):]),
            best_lanes=json.dumps(api.getBestLanes(vehicle)),
        )
        if lane:
            row.update(
                lane_allowed=json.dumps(sumo.lane.getAllowed(lane)),
                lane_disallowed=json.dumps(sumo.lane.getDisallowed(lane)),
                lane_links=json.dumps(sumo.lane.getLinks(lane, extended=True)),
            )
        leader = api.getLeader(vehicle, 100.0)
        if leader and leader[0]:
            lead_id, gap = leader
            row.update(
                leader_id=lead_id, leader_gap_m=float(gap),
                leader_road=api.getRoadID(lead_id), leader_lane=api.getLaneID(lead_id),
                leader_speed_m_s=float(api.getSpeed(lead_id)),
                leader_waiting_s=float(api.getWaitingTime(lead_id)),
            )
        signals = api.getNextTLS(vehicle)
        if signals:
            tls_id, link_index, distance, signal = signals[0]
            row.update(
                next_tls_id=tls_id, next_tls_index=int(link_index),
                next_tls_distance_m=float(distance), next_tls_signal=signal,
                tls_full_state=sumo.trafficlight.getRedYellowGreenState(tls_id),
                tls_phase_index=int(sumo.trafficlight.getPhase(tls_id)),
            )
            ts = sim.traffic_signals.get(tls_id)
            if ts is not None:
                # Last normal TrafficSignal update; the observer never ticks it.
                row.update(
                    guard_enabled=bool(getattr(ts, "red_guard_enabled", False)),
                    guard_requested_action=getattr(ts, "guard_last_requested_action", ""),
                    guard_applied_action=getattr(ts, "guard_last_applied_action", ""),
                )
        return row

    def close(self):
        try:
            with (self.directory / "vehicle_wait_peaks.csv").open(
                    "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=FIELDS)
                writer.writeheader()
                for vehicle, peak in sorted(self.sim.max_vehicle_wait_by_id.items(),
                                            key=lambda item: (-item[1], item[0])):
                    row = self.peak_context.get(vehicle, {})
                    writer.writerow({**row, "vehicle_id": vehicle, "waiting_s": peak})
            top = max(self.sim.max_vehicle_wait_by_id,
                      key=self.sim.max_vehicle_wait_by_id.get, default=None)
            report = {
                "threshold_s": self.threshold,
                "vehicle_max_wait_s": self.sim.max_vehicle_wait_by_id.get(top, 0.0),
                "vehicle_id": top,
                "peak_context": self.peak_context.get(top, {}),
                "note": "Snapshot fields are recorded at waits >= threshold; empty context below it.",
            }
            (self.directory / "wait_diagnosis.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8")
        finally:
            self.handle.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--scenario", default="normal", choices=("normal", "high"))
    parser.add_argument("--seed", type=int, default=45)
    parser.add_argument("--event-seed", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=60.0)
    parser.add_argument("--tag", default="diagnose_normal45_work0")
    args = parser.parse_args()
    if not 0 < args.threshold < float("inf"):
        parser.error("--threshold must be positive and finite")
    normal_setup = rollout.setup_after_reset

    def setup_with_observer(env, cfg, event_file=None, fixed=False):
        state, normal_cleanup = normal_setup(env, cfg, event_file, fixed=fixed)
        observer = None
        try:
            if event_file is None:
                raise ValueError("This diagnostic requires a generated event")
            sim = env.unwrapped.env
            observer = WaitObserver(sim, Path(event_file).parent, args.threshold)
            # Preserve the event/diversion wrapper installed by normal_setup.
            normal_step = sim._sumo_step

            def observed_step():
                normal_step()
                observer.sample()

            sim._sumo_step = observed_step
        except Exception:
            if observer is not None:
                observer.handle.close()
            normal_cleanup()
            raise

        def cleanup():
            sim._sumo_step = normal_step
            try:
                observer.close()
            finally:
                normal_cleanup()

        return state, cleanup

    rollout.setup_after_reset = setup_with_observer
    try:
        result = evaluate(
            args.run, tag=args.tag, evaluation_config=args.config,
            scenarios=[args.scenario], seeds=[args.seed], controllers=["model"],
            event_seeds=[args.event_seed], record_actions=True,
        )
    finally:
        rollout.setup_after_reset = normal_setup
    case = result / "model" / args.scenario / f"seed_{args.seed}_event_{args.event_seed}"
    report = json.loads((case / "wait_diagnosis.json").read_text())
    print(f"Longest observed wait: {report['vehicle_max_wait_s']} s; vehicle: {report['vehicle_id']}")
    print(f"Peak lane: {report['peak_context'].get('lane_id', '')}")
    print(f"Diagnostics: {result}")


if __name__ == "__main__":
    main()
