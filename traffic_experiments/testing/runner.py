"""Evaluate a SAVED model, plus comparable SUMO fixed-time baseline."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from traffic_experiments.config import read_config, configuration_snapshot
from traffic_experiments.core.rollout import run_episode


def evaluate(run_directory: str | Path, *, tag="default",
             evaluation_config=None, scenarios=None, seeds=None,
             controllers=None, event_seeds=None, guard_enabled=None,
             record_actions=False, model_directory=None) -> Path:
    """Evaluation defaults are read from the exact saved training config.

    Override guard_enabled only for intentional ablations. These runs change
    the policy's observation distribution when guard timers were used in training.
    """
    directory = Path(run_directory).resolve()
    selected_model_dir = (
    Path(model_directory).resolve()
        if model_directory is not None
        else directory / "models"
    )

    if model_directory is not None and not (selected_model_dir / "weights.pt").is_file():
        raise FileNotFoundError(f"Checkpoint non trovato: {selected_model_dir}")
    saved_config = directory / "config.json"
    if saved_config.is_file():
        cfg = read_config(saved_config) if evaluation_config is None else read_config(evaluation_config)
        # Preserve the existing checks for experiments using the modular format.
        if evaluation_config is not None:
            training_cfg = read_config(saved_config)
            if cfg["algorithm"] != training_cfg["algorithm"]:
                raise ValueError("Deployment config must preserve the training algorithm settings")
    else:
        # Original DQN experiments saved separate .pth files, without config.json.
        if evaluation_config is None:
            raise FileNotFoundError(
                f"No saved training configuration: {saved_config}. "
                "For a legacy DQN experiment, supply its evaluation settings with --config."
            )
        cfg = read_config(evaluation_config)
        if cfg["algorithm"].get("name") != "dqn" or cfg["algorithm"].get("mode", "independent") != "independent":
            raise ValueError("Experiments without config.json must be legacy DQN with separate agent networks")
        models = directory / "models"
        if (models / "model.json").exists() or (models / "weights.pt").exists():
            raise FileNotFoundError("Modular checkpoints require their saved training config.json")
        if not models.is_dir() or not any(models.glob("*_dqn_model.pth")):
            raise FileNotFoundError(f"No legacy DQN models found in {models}")
    eval_cfg = cfg["evaluation"]
    scenarios = list(scenarios if scenarios is not None else eval_cfg["scenarios"])
    seeds = [int(x) for x in (seeds if seeds is not None else eval_cfg["seeds"])]
    controllers = list(controllers if controllers is not None else eval_cfg.get("controllers", ["model", "fixed"]))
    event_seeds = list(event_seeds if event_seeds is not None else eval_cfg.get("event_seeds", [None]))
    if any(x not in ("model", "fixed") for x in controllers):
        raise ValueError("Controllers must be 'model' and/or 'fixed'")
    if not set(scenarios) <= set(cfg["environment"]["route_files"]):
        raise ValueError("Unknown evaluation scenario")
    if guard_enabled is not None:
        cfg["environment"].setdefault("red_guard", {})["enabled"] = bool(guard_enabled)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
        raise ValueError("Evaluation tag must contain letters, digits, underscore or hyphen")
    out_root = directory / "evaluations" / tag
    if out_root.exists():
        raise FileExistsError(f"Evaluation folder exists: {out_root}; archive/rename it before rerunning")
    out_root.mkdir(parents=True)
    configuration_snapshot(cfg, out_root / "evaluation_config.json")
    results = []
    for scenario in scenarios:
        for seed in seeds:
            for event_seed in event_seeds:
                suffix = f"seed_{seed}" + (f"_event_{event_seed}" if event_seed is not None else "")
                for selected in controllers:
                    prefix = out_root / selected / scenario / suffix / "simulation"
                    prefix.parent.mkdir(parents=True, exist_ok=False)
                    _controller, result = run_episode(
                        cfg, scenario, seed, prefix,
                        training=False, fixed=(selected == "fixed"),
                        event_seed=event_seed,
                        model_directory=selected_model_dir if selected == "model" else None,
                        record_actions=record_actions,
                    )
                    result["controller"] = selected
                    results.append(result)
                    (prefix.parent / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
                    print(f"{selected} {scenario} seed={seed} event={event_seed}: reward={result['reward_total']:.2f}")
    with (out_root / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = sorted({key for r in results for key in r})
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    return out_root
