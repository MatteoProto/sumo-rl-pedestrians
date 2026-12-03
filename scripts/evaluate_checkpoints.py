import argparse
import csv
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

from traffic_experiments.evaluation.report import SUMMARY_METRICS
from traffic_experiments.testing.runner import evaluate


T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
       6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def stats(values):
    n = len(values)
    mean = statistics.mean(values)
    std = statistics.stdev(values) if n > 1 else 0.0
    half = T95.get(n - 1, 1.96) * std / math.sqrt(n) if n > 1 else float("nan")
    return mean, std, mean - half, mean + half


def read_rows(path):
    with (path / "summary.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def key(row):
    return row["scenario"], row["seed"], row["event_seed"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--tag", default="checkpoint_scan")
    parser.add_argument("--scenarios", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        parser.error("--tag must contain only letters, numbers, underscores, or hyphens")

    run = Path(args.run).resolve()
    checkpoints = sorted(
        (p for p in (run / "checkpoints").glob("episode_*")
         if p.is_dir() and re.fullmatch(r"episode_\d+", p.name)),
        key=lambda p: int(p.name.split("_")[-1]),
    )
    if not checkpoints:
        parser.error("No checkpoints found in the selected experiment")

    fixed_dir = evaluate(run, tag=f"{args.tag}_fixed", scenarios=args.scenarios,
                         seeds=args.seeds, controllers=["fixed"], event_seeds=[None])
    fixed = {key(row): row for row in read_rows(fixed_dir)}
    results = []

    for checkpoint in checkpoints:
        episode = int(checkpoint.name.split("_")[-1])
        folder = evaluate(run, tag=f"{args.tag}_{checkpoint.name}",
                          scenarios=args.scenarios, seeds=args.seeds,
                          controllers=["model"], event_seeds=[None],
                          model_directory=checkpoint)
        grouped = defaultdict(list)
        for model in read_rows(folder):
            corresponding = fixed.get(key(model))
            if corresponding is None:
                raise ValueError(f"Missing Fixed-Time test matching {key(model)}")
            grouped[model["scenario"]].append((model, corresponding))

        for scenario, pairs in sorted(grouped.items()):
            for metric in SUMMARY_METRICS:
                valid = [(float(m[metric]), float(f[metric])) for m, f in pairs
                         if m.get(metric) not in (None, "") and f.get(metric) not in (None, "")]
                if not valid:
                    continue
                values = [m for m, _ in valid]
                differences = [m - f for m, f in valid]
                mean, std, low, high = stats(values)
                delta, _, delta_low, delta_high = stats(differences)
                results.append({
                    "episode": episode, "scenario": scenario, "metric": metric,
                    "n": len(valid), "model_mean": mean, "model_std": std,
                    "model_ci95_low": low, "model_ci95_high": high,
                    "fixed_mean": statistics.mean(f for _, f in valid),
                    "model_minus_fixed_mean": delta,
                    "difference_ci95_low": delta_low,
                    "difference_ci95_high": delta_high,
                })

    destination = run / "evaluations" / f"{args.tag}_analysis"
    destination.mkdir(parents=True, exist_ok=False)
    target = destination / "checkpoints_aggregate.csv"
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print("Aggregated metrics:", target)

    if args.plots:
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise SystemExit("Plots require: pip install matplotlib") from exc
        for metric in ("mean_active_vehicle_wait_s", "mean_active_pedestrian_wait_s",
                       "pedestrian_p95_wait_s", "arrived_vehicles", "arrived_pedestrians"):
            fig, ax = plt.subplots()
            for scenario in sorted({r["scenario"] for r in results}):
                rows = sorted((r for r in results if r["metric"] == metric
                               and r["scenario"] == scenario), key=lambda r: r["episode"])
                if not rows:
                    continue
                ax.plot([r["episode"] for r in rows],
                        [r["model_mean"] for r in rows], marker="o", label=scenario)
                ax.axhline(rows[0]["fixed_mean"], linestyle="--", alpha=0.5)
            ax.set(xlabel="Training episodes", ylabel=metric, title=metric)
            ax.legend()
            fig.tight_layout()
            fig.savefig(destination / f"{metric}.png", dpi=150)
            plt.close(fig)


if __name__ == "__main__":
    main()
