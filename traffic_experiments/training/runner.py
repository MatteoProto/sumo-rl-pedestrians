"""Generic experiment training entry point; reusable from notebooks."""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

from traffic_experiments.config import read_config, fresh_run_directory, configuration_snapshot
from traffic_experiments.testing.rollout import run_episode


def train(config_file: str | Path | dict) -> Path:
    cfg = read_config(config_file)
    directory = fresh_run_directory(cfg)
    configuration_snapshot(cfg, directory / "config.json")
    try:
        import numpy as np
        import torch
        seed = int(cfg["training"].get("seed", 123))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        schedule = cfg["training"].get("scenarios", list(cfg["environment"]["route_files"]))
        if not schedule:
            raise ValueError("training.scenarios must contain at least one route variant")
        episodes = int(cfg["training"]["episodes"])
        checkpoint_every = int(cfg["training"].get("checkpoint_every", 20))
        controller = None
        results = []
        for n in range(episodes):
            scenario = schedule[n % len(schedule)]
            prefix = directory / "training" / f"episode_{n+1:04d}_{scenario}" / "simulation"
            controller, summary = run_episode(
                cfg, scenario, seed + n, prefix, controller=controller, training=True)
            controller.end_episode()
            results.append({"episode": n + 1, "epsilon": getattr(controller, "epsilon", ""), **summary})
            if checkpoint_every and (n + 1) % checkpoint_every == 0:
                controller.save(directory / "checkpoints" / f"episode_{n+1:04d}")
            print(f"Episode {n+1}/{episodes}: {scenario} reward={summary['reward_total']:.2f}")
        controller.save(directory / "models")
        with (directory / "training_history.csv").open("w", newline="", encoding="utf-8") as handle:
            fields = sorted({key for row in results for key in row})
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(results)
        if getattr(controller, "losses", None):
            with (directory / "training_losses.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["step", "policy", "loss"])
                writer.writeheader()
                writer.writerows(controller.losses)
        return directory
    except Exception:
        # Keep config and partial diagnostics after a failed SUMO run.
        raise
