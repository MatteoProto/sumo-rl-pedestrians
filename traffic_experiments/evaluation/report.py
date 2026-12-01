"""Compare saved model and fixed time by *paired* seed, scenario, and event."""
from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path

SUMMARY_METRICS = (
    "mean_active_vehicle_wait_s", "mean_active_pedestrian_wait_s",
    "mean_stopped_vehicles", "mean_stopped_pedestrians", "mean_vehicle_speed_m_s",
    "arrived_vehicles", "arrived_pedestrians", "teleported_vehicles",
    "reward_total", "vehicle_p95_wait_s",
    "vehicle_max_wait_s",
    "pedestrian_p95_wait_s",
    "pedestrian_max_wait_s",
)


def compare(run_directory: str | Path, *, tag="default") -> tuple[Path, Path]:
    path = Path(run_directory).resolve() / "evaluations" / tag / "summary.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("No evaluation data")
    groups = defaultdict(list)
    paired = defaultdict(dict)
    for row in rows:
        groups[row["scenario"], row["controller"]].append(row)
        key = (row["scenario"], row["seed"], row["event_seed"])
        if row["controller"] in paired[key]:
            raise ValueError(f"Duplicate result for {key}: {row['controller']}")
        paired[key][row["controller"]] = row
    aggregate = []
    for (scenario, controller), records in sorted(groups.items()):
        result = {"scenario": scenario, "controller": controller, "n": len(records)}
        for metric in SUMMARY_METRICS:
            if metric not in records[0]:
                continue
            values = [float(r[metric]) for r in records]
            result[f"{metric}_mean"] = statistics.mean(values)
            result[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        aggregate.append(result)
    differences = []
    for (scenario, seed, event_seed), controllers in sorted(paired.items()):
        if not {"model", "fixed"} <= set(controllers):
            continue
        model, fixed = controllers["model"], controllers["fixed"]
        item = {"scenario": scenario, "seed": seed, "event_seed": event_seed}
        for metric in SUMMARY_METRICS:
            if metric in model and metric in fixed:
                item[f"model_minus_fixed_{metric}"] = float(model[metric]) - float(fixed[metric])
        differences.append(item)
    if not differences:
        raise ValueError("No matched model/fixed pairs; use the same seeds, scenarios and events")
    output = path.parent
    def write(name, data):
        target = output / name
        with target.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
        return target
    return write("aggregate.csv", aggregate), write("paired_differences.csv", differences)
