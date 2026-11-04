"""JSON experiments, schema checks, and stable paths (no SUMO imports)."""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read_config(path: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Load a configuration; paths inside it are relative to project root."""
    if isinstance(path, dict):
        result = copy.deepcopy(path)
    else:
        file = Path(path)
        if not file.exists():
            file = project_path(file)
        with file.open(encoding="utf-8") as handle:
            result = json.load(handle)
    validate_config(result)
    return result


def validate_config(config: dict[str, Any]) -> None:
    for section in ("experiment", "environment", "algorithm", "training", "evaluation"):
        if section not in config or not isinstance(config[section], dict):
            raise ValueError(f"Missing config section: {section}")
    exp = config["experiment"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", exp.get("name", "")):
        raise ValueError("experiment.name must contain only letters, digits, '_' or '-'")
    env = config["environment"]
    if not env.get("net_file") or not env.get("route_files"):
        raise ValueError("environment.net_file and environment.route_files are required")
    if env.get("observation", "default") not in ("default", "guard", "downstream"):
        raise ValueError("Unknown observation; use default, guard, downstream")
    if config["algorithm"].get("mode", "independent") not in ("independent", "shared"):
        raise ValueError("algorithm.mode must be independent or shared")
    guard = env.get("red_guard", {})
    if guard.get("enabled", False) and env.get("observation") is None:
        raise ValueError("Choose an explicit observation class")
    if guard.get("enabled", False) and guard.get("max_red", 120) <= 0:
        raise ValueError("red_guard.max_red must be > 0")
    for key in ("episodes",):
        if config["training"].get(key, 0) <= 0:
            raise ValueError(f"training.{key} must be > 0")
    if not config["evaluation"].get("seeds") or not config["evaluation"].get("scenarios"):
        raise ValueError("evaluation.seeds and evaluation.scenarios must not be empty")
    scenarios = config["evaluation"]["scenarios"] + config["training"].get("scenarios", [])
    if any(scenario not in env["route_files"] for scenario in scenarios):
        raise ValueError("Unknown scenario in evaluation/training schedule")
    if any(x not in ("model", "fixed") for x in config["evaluation"].get("controllers", ["model", "fixed"])):
        raise ValueError("evaluation.controllers supports model and fixed")


def project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def configuration_snapshot(config: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def fresh_run_directory(config: dict) -> Path:
    root = project_path(config["experiment"].get("output_dir", "outputs/experiments"))
    path = root / config["experiment"]["name"]
    # Refuse accidental replacement of a trained model.
    path.mkdir(parents=True, exist_ok=False)
    return path
