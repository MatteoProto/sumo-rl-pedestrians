"""Compare any number of trained experiments on the same scenario/seed/event cases."""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

from .report import SUMMARY_METRICS


def compare_models(run_directories, *, tag="default", output_file=None) -> Path:
    """Collect comparable model-only test cases across different algorithms.

    Refuse mismatched networks, routes, horizons, evaluation case sets.
    Reward totals are omitted if the reward definitions differ.
    """
    dirs = [Path(path).resolve() for path in run_directories]
    if len(dirs) < 2:
        raise ValueError("Select at least two model runs")
    configs, by_run = [], {}
    for directory in dirs:
        cfg = json.loads((directory / "config.json").read_text())
        eval_snapshot = directory / "evaluations" / tag / "evaluation_config.json"
        if eval_snapshot.is_file():
            cfg = json.loads(eval_snapshot.read_text())
        configs.append(cfg)
        report = directory / "evaluations" / tag / "summary.csv"
        with report.open(newline="", encoding="utf-8") as handle:
            rows = [r for r in csv.DictReader(handle) if r["controller"] == "model"]
        if not rows:
            raise ValueError(f"No model evaluations in {report}")
        keyed = {(r["scenario"], r["seed"], r["event_seed"]): r for r in rows}
        if len(keyed) != len(rows):
            raise ValueError(f"Duplicate scenario/seed/event in {report}")
        by_run[directory.name] = keyed
    # Event data and route files must describe the same underlying traffic problem.
    first = configs[0]["environment"]
    stable_fields = ("net_file", "route_files", "num_seconds", "delta_time", "yellow_time", "min_green")
    for cfg in configs[1:]:
        if any(cfg["environment"].get(k) != first.get(k) for k in stable_fields):
            raise ValueError("Cannot compare models evaluated on different SUMO networks or timing configurations")
    identities = [set(values) for values in by_run.values()]
    if any(x != identities[0] for x in identities[1:]):
        raise ValueError("All runs must use identical scenario/seed/event combinations")
    rewards_equal = all(cfg["environment"].get("reward") == first.get("reward") for cfg in configs[1:])
    metrics = [m for m in SUMMARY_METRICS if rewards_equal or m != "reward_total"]
    results = []
    for name, keyed in by_run.items():
        for scenario in sorted({key[0] for key in keyed}):
            selected = [r for key, r in keyed.items() if key[0] == scenario]
            result = {"model_run": name, "scenario": scenario, "n": len(selected)}
            for field in metrics:
                if all(field in record and record[field] not in (None, "") for record in selected):
                    values = [float(record[field]) for record in selected]
                    result[f"{field}_mean"] = statistics.mean(values)
                    result[f"{field}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
            results.append(result)
    destination = Path(output_file) if output_file else dirs[0].parent / f"comparison_models_{tag}.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({k for r in results for k in r}))
        writer.writeheader()
        writer.writerows(results)
    return destination
