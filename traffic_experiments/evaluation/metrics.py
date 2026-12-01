"""Record simulation metrics and Red Guard diagnostics. No control decisions."""
from __future__ import annotations

import csv
from pathlib import Path


GUARD_EVENT_COLUMNS = (
    "time_s", "tls_id", "event", "link_index",
    "demand_without_protected_green_s", "requested_action", "applied_action",
)
GUARD_SUMMARY_COLUMNS = (
    "tls_id", "link_index", "max_demand_without_protected_green_s",
    "target_s", "target_exceeded",
)


def save_episode_metrics(env, prefix: Path, enabled: bool):
    if enabled:
        env.unwrapped.env.save_csv(str(prefix), 1)


def _write_csv(path: Path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def save_guard_diagnostics(env, prefix: Path):
    for signal in env.unwrapped.env.traffic_signals.values():
        if not getattr(signal, "red_guard_enabled", False):
            continue
        data = signal.guard_diagnostics()
        base = Path(f"{prefix}_{signal.id}_guard")
        _write_csv(Path(f"{base}_events.csv"), GUARD_EVENT_COLUMNS, data["events"])
        _write_csv(Path(f"{base}_summary.csv"), GUARD_SUMMARY_COLUMNS, data["summary"])
