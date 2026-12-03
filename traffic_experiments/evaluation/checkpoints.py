from __future__ import annotations

import csv
import hashlib
import json
import os
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

from traffic_experiments.config import project_path, read_config
from traffic_experiments.evaluation.report import SUMMARY_METRICS
from traffic_experiments.core.rollout import run_episode
from traffic_experiments.testing.runner import evaluate


_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
        15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
        19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074,
        23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056,
        27: 2.052, 28: 2.048, 29: 2.045}

_METRIC_LABELS = {
    "mean_active_vehicle_wait_s": "Mean vehicle wait (s)",
    "mean_active_pedestrian_wait_s": "Mean pedestrian wait (s)",
    "mean_stopped_vehicles": "Stopped vehicles",
    "mean_stopped_pedestrians": "Stopped pedestrians",
    "mean_vehicle_speed_m_s": "Mean vehicle speed (m/s)",
    "arrived_vehicles": "Arrived vehicles",
    "arrived_pedestrians": "Arrived pedestrians",
    "teleported_vehicles": "Teleported vehicles",
    "reward_total": "Total reward",
    "vehicle_p95_wait_s": "Vehicle wait P95 (s)",
    "vehicle_max_wait_s": "Maximum vehicle wait (s)",
    "pedestrian_p95_wait_s": "Pedestrian wait P95 (s)",
    "pedestrian_max_wait_s": "Maximum pedestrian wait (s)",
}


def _rows(directory):
    with (directory / "summary.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _statistics(values):
    count = len(values)
    mean = statistics.mean(values)
    standard_deviation = statistics.stdev(values) if count > 1 else 0.0
    half_width = (_T95.get(count - 1, 1.96) * standard_deviation / math.sqrt(count)
                  if count > 1 else float("nan"))
    return mean, standard_deviation, mean - half_width, mean + half_width


def _cases(rows, scenarios, seeds, controller):
    expected = {(scenario, str(seed)) for scenario in scenarios for seed in seeds}
    received = [(row["scenario"], row["seed"]) for row in rows
                if row["controller"] == controller and row.get("event_seed", "") in ("", "None")]
    if len(received) != len(expected) or set(received) != expected:
        raise ValueError(f"Incomplete or incompatible {controller} evaluation results")
    return {(row["scenario"], row["seed"]): row for row in rows
            if row["controller"] == controller and row.get("event_seed", "") in ("", "None")}



def _fixed_cache_key(config):
    environment = config["environment"]
    keys = (
        "net_file", "route_files", "additional_files", "num_seconds",
        "delta_time", "yellow_time", "min_green", "max_green", "ts_ids",
        "use_gui", "sumo_warnings",
    )
    setup = {key: environment.get(key) for key in keys}
    network = project_path(environment["net_file"])
    files = [network.with_name(network.name.replace(".net.xml", "_fixed.net.xml"))]
    files.extend(project_path(path) for path in environment["route_files"].values())
    files.extend(project_path(path) for path in environment.get("additional_files", []))
    setup["file_hashes"] = {
        str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
    }
    setup["backend"] = os.getenv("LIBSUMO_AS_TRACI", "")
    return hashlib.sha256(json.dumps(setup, sort_keys=True).encode()).hexdigest()[:20]


def _fixed_cases(run, config, scenarios, seeds, tag):
    cache = run.parent / "_fixed_baseline" / _fixed_cache_key(config)
    old_results = run / "evaluations" / f"{tag}_fixed"
    previous = {}
    if (old_results / "summary.csv").is_file():
        previous = _cases(_rows(old_results), scenarios, seeds, "fixed")
    results = {}
    for scenario in scenarios:
        for seed in seeds:
            case = (scenario, str(seed))
            directory = cache / scenario / f"seed_{seed}"
            summary = directory / "summary.json"
            if summary.is_file():
                result = json.loads(summary.read_text(encoding="utf-8"))
            elif case in previous:
                result = previous[case]
            else:
                directory.mkdir(parents=True, exist_ok=True)
                _, result = run_episode(
                    config, scenario, seed, directory / "simulation",
                    training=False, fixed=True, event_seed=None,
                )
                result["controller"] = "fixed"
            if not summary.is_file():
                directory.mkdir(parents=True, exist_ok=True)
                temporary = directory / "summary.tmp.json"
                temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                temporary.replace(summary)
            results[case] = result
    return results


def evaluate_checkpoints(run_directory, *, tag="checkpoint_scan", scenarios=None, seeds=None):
    run = Path(run_directory).resolve()
    config = read_config(run / "config.json")
    scenarios = list(scenarios if scenarios is not None else config["evaluation"]["scenarios"])
    seeds = [int(value) for value in (seeds if seeds is not None else config["evaluation"]["seeds"])]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
        raise ValueError("Invalid checkpoint evaluation tag")
    if not scenarios or not seeds:
        raise ValueError("Scenarios and seeds must not be empty")

    checkpoints = sorted(
        (path for path in (run / "checkpoints").glob("episode_*")
         if path.is_dir() and re.fullmatch(r"episode_\d+", path.name)
         and (path / "weights.pt").is_file()),
        key=lambda path: int(path.name.split("_")[-1]),
    )
    if not checkpoints:
        raise FileNotFoundError(f"No saved checkpoints in {run / 'checkpoints'}")

    destination = run / "evaluations" / f"{tag}_analysis"
    target = destination / "checkpoints_aggregate.csv"
    settings = {"scenarios": scenarios, "seeds": seeds,
                "checkpoints": [path.name for path in checkpoints]}
    settings_path = destination / "scan_config.json"
    if target.is_file():
        if not settings_path.is_file() or json.loads(settings_path.read_text(encoding="utf-8")) != settings:
            raise ValueError("Cached checkpoint analysis has different settings; choose another tag")
        return target

    fixed = _fixed_cases(run, config, scenarios, seeds, tag)

    results = []
    for checkpoint in checkpoints:
        episode = int(checkpoint.name.split("_")[-1])
        model_directory = run / "evaluations" / f"{tag}_{checkpoint.name}"
        if not (model_directory / "summary.csv").is_file():
            if model_directory.exists():
                raise FileExistsError(f"Incomplete checkpoint evaluation: {model_directory}")
            evaluate(run, tag=f"{tag}_{checkpoint.name}", scenarios=scenarios,
                     seeds=seeds, controllers=["model"], event_seeds=[None],
                     model_directory=checkpoint)
        models = _cases(_rows(model_directory), scenarios, seeds, "model")
        for scenario in scenarios:
            keys = [(scenario, str(seed)) for seed in seeds]
            for metric in SUMMARY_METRICS:
                if metric == "reward_total":
                    model_values = [float(models[key][metric]) for key in keys
                                    if models[key].get(metric) not in (None, "")]
                    if not model_values:
                        continue
                    mean, std, low, high = _statistics(model_values)
                    fixed_mean = delta = delta_low = delta_high = float("nan")
                else:
                    pairs = [(float(models[key][metric]), float(fixed[key][metric]))
                             for key in keys if models[key].get(metric) not in (None, "")
                             and fixed[key].get(metric) not in (None, "")]
                    if not pairs:
                        continue
                    model_values = [model for model, _ in pairs]
                    fixed_values = [baseline for _, baseline in pairs]
                    differences = [model - baseline for model, baseline in pairs]
                    mean, std, low, high = _statistics(model_values)
                    delta, _, delta_low, delta_high = _statistics(differences)
                    fixed_mean = statistics.mean(fixed_values)
                results.append({
                    "episode": episode, "scenario": scenario, "metric": metric,
                    "n": len(model_values), "model_mean": mean, "model_std": std,
                    "model_ci95_low": low, "model_ci95_high": high,
                    "fixed_mean": fixed_mean,
                    "model_minus_fixed_mean": delta,
                    "difference_ci95_low": delta_low,
                    "difference_ci95_high": delta_high,
                })

    destination.mkdir(parents=True, exist_ok=True)
    temporary = destination / "checkpoints_aggregate.tmp.csv"
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)
    return target


def load_checkpoint_metrics(run_directory, *, tag="checkpoint_scan"):
    import pandas as pd

    target = evaluate_checkpoints(run_directory, tag=tag)
    return pd.read_csv(target)


def plot_checkpoint_metrics(data, title):
    import matplotlib.pyplot as plt

    metrics = [metric for metric in SUMMARY_METRICS if metric in set(data["metric"])]
    if not metrics:
        raise ValueError("No checkpoint metrics available")
    columns = 3
    rows = math.ceil(len(metrics) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(18, 3.8 * rows), squeeze=False,
                                constrained_layout=True)
    for axis, metric in zip(axes.flat, metrics):
        selection = data[data["metric"] == metric]
        for scenario, values in selection.groupby("scenario", sort=True):
            values = values.sort_values("episode")
            episodes = values["episode"].to_numpy(dtype=float)
            means = values["model_mean"].to_numpy(dtype=float)
            lows = values["model_ci95_low"].to_numpy(dtype=float)
            highs = values["model_ci95_high"].to_numpy(dtype=float)
            color = axis.plot(episodes, means, marker="o", markersize=3,
                              label=f"{scenario} - model")[0].get_color()
            axis.fill_between(episodes, lows, highs, alpha=0.16, color=color)
            baseline = float(values["fixed_mean"].iloc[0])
            if math.isfinite(baseline):
                axis.axhline(baseline, color=color, linestyle="--",
                             alpha=0.7, label=f"{scenario} - fixed-time")
        axis.set(xlabel="Training episodes", ylabel=_METRIC_LABELS.get(metric, metric),
                 title=_METRIC_LABELS.get(metric, metric))
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    for axis in list(axes.flat)[len(metrics):]:
        axis.set_visible(False)
    figure.suptitle(title, fontsize=16)
    plt.show()
    return figure
