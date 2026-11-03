"""Analizza valutazioni SUMO-RL di algoritmi diversi, senza avviare SUMO.

Eseguire dalla radice del progetto:
    python evaluate/analyze_results.py --seeds 48 49

Per aggiungere A2C o Cooperative MARL basta aggiungere una voce a EXPERIMENTS.
Usare lo stesso valore di 'network' soltanto per reti e domanda confrontabili.
Richiede soltanto la libreria standard di Python (3.10 o successivo).
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import re
import statistics
import sys


# Percorsi relativi alla radice del progetto. I CSV sorgente restano invariati.
EXPERIMENTS = [
    {
        "name": "DQN Independent + Red Guard",
        "algorithm": "DQN",
        "configuration": "independent",
        "network": "grid4",
        "folder": "outputs/grid4/dqn_independent_final",
        "guard_signals": 4,
    },
    {
        "name": "Fixed-Time",
        "algorithm": "Fixed-Time",
        "configuration": "fixed",
        "network": "grid4",
        "folder": "outputs/grid4/fixed_time",
        "guard_signals": 0,
    },
    # Esempio: aggiungere una voce con algorithm="A2C" e configuration="cooperative".
    # Per un singolo incrocio usare un'altra network, es. "single_intersection".
]


@dataclass(frozen=True)
class Metric:
    key: str
    column: str
    label: str
    unit: str
    aggregation: str


METRICS = (
    Metric("vehicle_wait_s", "system_mean_waiting_time", "Attesa media veicoli", "s", "mean"),
    Metric("stopped_vehicles", "system_total_stopped", "Veicoli fermi medi", "veicoli", "mean"),
    Metric("speed_m_s", "system_mean_speed", "Velocità media", "m/s", "mean"),
    Metric("arrivals", "system_total_arrived", "Veicoli arrivati", "veicoli", "last"),
    Metric("backlog", "system_total_backlogged", "Veicoli in attesa di ingresso, finali", "veicoli", "last"),
    Metric("pedestrian_wait_s", "system_mean_waiting_time_pedestrians", "Attesa media pedoni", "s", "mean"),
    Metric("pedestrian_arrivals", "system_total_arrived_pedestrians", "Pedoni arrivati", "pedoni", "last"),
    Metric("teleports", "system_total_teleported", "Teleport", "veicoli", "last"),
)
REQUIRED = {"step", *(metric.column for metric in METRICS[:4])}
CORE = METRICS[:6]


class AnalysisError(ValueError):
    """Dati ambigui o non confrontabili: non produrre conclusioni automatiche."""


@dataclass
class Run:
    experiment: dict
    scenario: str
    seed: int
    source: Path
    times: tuple[float, ...]
    values: dict[str, float | None]
    requested_vehicles: float | None
    guard_max_s: float | None
    guard_exceeded: int | None
    notes: list[str]


def read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        fields = list(reader.fieldnames or [])
        if len(fields) != len(set(fields)):
            raise AnalysisError(f"Intestazioni duplicate in {path}")
        return fields, list(reader)


def number(value, description: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise AnalysisError(f"{description}: valore numerico mancante o non valido ({value!r}).") from None
    if not math.isfinite(result) or result < 0:
        raise AnalysisError(f"{description}: valore negativo o non finito ({value!r}).")
    return result


def column(rows: list[dict], name: str, path: Path) -> list[float]:
    return [number(row.get(name), f"{path.name}, riga {index}, colonna {name}")
            for index, row in enumerate(rows, start=2)]


def read_guard(folder: Path, expected: int) -> tuple[float | None, int | None, list[str]]:
    if expected == 0:
        return None, None, []
    paths = sorted(folder.glob("*_guard_summary.csv"))
    if len(paths) != expected:
        return None, None, [f"Guard: trovati {len(paths)} riepiloghi, attesi {expected}; verifica incompleta."]
    peaks, exceeded, signals, movements = [], 0, set(), set()
    required = {"tls_id", "link_index", "max_demand_without_protected_green_s", "target_s", "target_exceeded"}
    for path in paths:
        fields, rows = read_csv(path)
        if not required <= set(fields) or not rows:
            raise AnalysisError(f"Riepilogo guard vuoto o con colonne mancanti: {path}")
        file_signals = {row["tls_id"] for row in rows}
        if len(file_signals) != 1 or file_signals & signals:
            raise AnalysisError(f"Riepilogo guard duplicato o con semafori ambigui: {path}")
        signals.update(file_signals)
        for row in rows:
            identity = row["tls_id"], row["link_index"]
            if identity in movements:
                raise AnalysisError(f"Movimento guard duplicato: {path}, {identity}")
            movements.add(identity)
            peak = number(row["max_demand_without_protected_green_s"], str(path))
            target = number(row["target_s"], str(path))
            flag = row["target_exceeded"].strip().lower()
            if flag not in {"true", "false", "1", "0"}:
                raise AnalysisError(f"Flag guard non valido in {path}: {flag!r}")
            breached = flag in {"true", "1"}
            if breached != (peak > target):
                raise AnalysisError(f"Picco e flag guard non coerenti: {path}, {identity}")
            peaks.append(peak)
            exceeded += breached
    return max(peaks), exceeded, []


def load_run(path: Path, experiment: dict, scenario: str, seed: int) -> Run:
    fields, rows = read_csv(path)
    if not REQUIRED <= set(fields) or len(rows) < 2:
        raise AnalysisError(f"CSV di valutazione vuoto o privo di colonne obbligatorie: {path}")
    times = tuple(column(rows, "step", path))
    gaps = [b - a for a, b in zip(times, times[1:])]
    if any(gap <= 0 for gap in gaps):
        raise AnalysisError(f"Tempi duplicati o non crescenti in {path}")
    if not all(math.isclose(gap, gaps[0], rel_tol=1e-9, abs_tol=1e-8) for gap in gaps):
        raise AnalysisError(f"Campionamento irregolare in {path}: serve una media temporale specifica.")
    values, notes = {}, []
    for metric in METRICS:
        if metric.column not in fields:
            values[metric.key] = None
            notes.append(f"Metrica non disponibile: {metric.label}.")
            continue
        series = column(rows, metric.column, path)
        if metric.aggregation == "last" and metric.key != "backlog":
            if any(b < a for a, b in zip(series, series[1:])):
                raise AnalysisError(f"Contatore cumulativo decrescente ({metric.column}): {path}")
        values[metric.key] = statistics.mean(series) if metric.aggregation == "mean" else series[-1]
    requested = None
    if "system_total_departed" in fields and values["backlog"] is not None:
        # In questi CSV SUMO-RL: inseriti + ancora in attesa di inserimento.
        requested = column(rows, "system_total_departed", path)[-1] + values["backlog"]
    guard_max, guard_exceeded, guard_notes = read_guard(path.parent, experiment.get("guard_signals", 0))
    return Run(experiment, scenario, seed, path.resolve(), times, values, requested,
               guard_max, guard_exceeded, notes + guard_notes)


def collect_runs(project: Path, experiments: list[dict], seeds=None, scenarios=None) -> list[Run]:
    runs, identities, names = [], set(), set()
    for experiment in experiments:
        name = experiment["name"]
        if not name or name in names:
            raise AnalysisError(f"Nome esperimento duplicato o vuoto: {name!r}")
        names.add(name)
        folder = project / experiment["folder"]
        if not folder.is_dir():
            raise AnalysisError(f"Cartella esperimento non trovata: {folder}")
        found = 0
        # Non include simulations/, vecchi diagnostici o checkpoint implicitamente.
        for prefix in ("evaluation_", "test_"):
            for parent in sorted(folder.glob(prefix + "*")):
                if not parent.is_dir():
                    continue
                scenario = parent.name[len(prefix):]
                if scenarios and scenario not in scenarios:
                    continue
                for seed_folder in sorted(parent.glob("seed*")):
                    match = re.fullmatch(r"seed(\d+)", seed_folder.name)
                    if not match or not seed_folder.is_dir():
                        continue
                    seed = int(match.group(1))
                    if seeds and seed not in seeds:
                        continue
                    candidates = []
                    for path in sorted(seed_folder.glob("*.csv")):
                        with path.open(encoding="utf-8-sig", newline="") as file:
                            fields = set(csv.DictReader(file).fieldnames or [])
                        if REQUIRED <= fields:
                            candidates.append(path)
                    if len(candidates) != 1:
                        raise AnalysisError(f"Atteso un solo CSV generale in {seed_folder}; trovati {len(candidates)}.")
                    identity = name, experiment["network"], scenario, seed
                    if identity in identities:
                        raise AnalysisError(f"Valutazione duplicata: {identity}. Controlla evaluation_/test_.")
                    identities.add(identity)
                    runs.append(load_run(candidates[0], experiment, scenario, seed))
                    found += 1
        if not found:
            raise AnalysisError(f"Nessuna valutazione per i filtri scelti in {folder}")
    return sorted(runs, key=lambda run: (run.experiment["network"], run.scenario,
                                        run.experiment["name"], run.seed))


def stats(runs: list[Run], key: str) -> tuple[float | None, float | None, int]:
    values = [run.values[key] for run in runs if run.values[key] is not None]
    # Non presentare come completa una media ottenuta da un sottoinsieme implicito.
    if len(values) != len(runs) or not values:
        return None, None, len(values)
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None, len(values)


def delta(candidate: float | None, baseline: float | None) -> tuple[float | None, float | None]:
    if candidate is None or baseline is None:
        return None, None
    difference = candidate - baseline
    return difference, 100 * difference / baseline if baseline else None


def paired_runs(candidate: list[Run], baseline: list[Run]) -> tuple[list[Run], list[Run], list[str]]:
    left, right = {r.seed: r for r in candidate}, {r.seed: r for r in baseline}
    common = sorted(left.keys() & right.keys())
    notes = []
    if left.keys() != right.keys():
        notes.append(f"Seed esclusi dal confronto perché non condivisi: {sorted(left.keys() ^ right.keys())}.")
    if not common:
        return [], [], notes + ["Nessun seed condiviso: confronto non disponibile."]
    for seed in common:
        a, b = left[seed], right[seed]
        if a.experiment["network"] != b.experiment["network"] or a.scenario != b.scenario:
            raise AnalysisError("Confronto tra reti o scenari diversi.")
        if len(a.times) != len(b.times) or any(not math.isclose(x, y, abs_tol=1e-8, rel_tol=0)
                                            for x, y in zip(a.times, b.times)):
            raise AnalysisError(f"Durata/campionamento diversi: {a.source} e {b.source}")
        if a.requested_vehicles is not None and b.requested_vehicles is not None:
            if not math.isclose(a.requested_vehicles, b.requested_vehicles, abs_tol=1e-8, rel_tol=0):
                raise AnalysisError(f"Domanda veicolare diversa sul seed {seed}: "
                                    f"{a.requested_vehicles:g} contro {b.requested_vehicles:g}. "
                                    "Controlla lo scenario e i file route.")
    return [left[s] for s in common], [right[s] for s in common], notes


def fmt(value: float | None, decimals=2) -> str:
    return "n.d." if value is None else f"{value:.{decimals}f}".replace(".", ",")


def mean_sd(runs: list[Run], key: str) -> str:
    average, sd, _ = stats(runs, key)
    if average is None:
        return "n.d."
    if sd is None:
        return f"{fmt(average)} (SD n.d.)"
    # Evita di rappresentare come nulla una variabilità positiva molto piccola.
    sd_text = f"{sd:.2g}".replace(".", ",") if 0 < sd < 0.005 else fmt(sd)
    return f"{fmt(average)} ± {sd_text}"


def markdown_table(headers: list[str], rows: list[list]) -> list[str]:
    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    return ["| " + " | ".join(map(cell, headers)) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(map(cell, row)) + " |" for row in rows), ""]


def build_report(runs: list[Run], baseline_name: str) -> tuple[str, list[dict], list[dict], list[dict]]:
    by_seed, summaries, comparisons = [], [], []
    lines = ["# Confronto delle valutazioni SUMO-RL", "",
             "Le tabelle descrivono le valutazioni disponibili; non inferiscono le cause dei cambiamenti.", "",
             "## Metodo", "",
             "- Medie sui campioni equidistanti del CSV, incluso il campione iniziale se presente.",
             "- Arrivi, backlog e teleport: valore finale del relativo contatore, non somma delle righe.",
             "- Media e deviazione standard campionaria (SD) tra seed della simulazione; con un solo seed la SD è indisponibile.",
             "- Ogni confronto usa soltanto seed condivisi, sulla stessa rete e scenario e con gli stessi tempi di campionamento.",
             "- Le percentuali aggregate sono differenze tra le medie abbinate, divise per la media del riferimento.",
             "- Se il riferimento è zero, la percentuale è n.d.; resta disponibile la differenza assoluta.",
             "- L'attesa media riguarda gli utenti presenti, non il ritardo dell'intero viaggio di tutta la domanda.",
             "- Ripetizioni della valutazione dello stesso modello non sono training indipendenti.",
             "- Algoritmo/rete/configurazione derivano da EXPERIMENTS; scenario e seed dai nomi delle cartelle. "
             "La verifica della domanda è un controllo aggiuntivo e non certifica l'identità dei file route o dei vincoli.", ""]
    groups = {}
    for run in runs:
        key = run.experiment["network"], run.scenario
        groups.setdefault(key, {}).setdefault(run.experiment["name"], []).append(run)
        by_seed.append({"experiment": run.experiment["name"], "algorithm": run.experiment["algorithm"],
                        "configuration": run.experiment["configuration"], "network": key[0], "scenario": key[1],
                        "seed": run.seed, "samples": len(run.times), "start_s": run.times[0],
                        "end_s": run.times[-1], **run.values, "guard_max_s": run.guard_max_s,
                        "guard_exceeded_movements": run.guard_exceeded, "source_csv": str(run.source),
                        "notes": " ".join(run.notes)})
    for (network, scenario), experiments in sorted(groups.items()):
        lines += [f"## Rete {network} — scenario {scenario}", "", "### Valori per seed", ""]
        rows = []
        for name, selected in experiments.items():
            for run in selected:
                rows.append([name, run.seed, *(fmt(run.values[m.key], 0 if m.key in {"arrivals", "backlog"} else 2) for m in CORE)])
                for note in run.notes:
                    lines.append(f"Nota {name}, seed {run.seed}: {note}")
            for metric in METRICS:
                average, sd, n = stats(selected, metric.key)
                summaries.append({"experiment": name, "algorithm": selected[0].experiment["algorithm"],
                                  "configuration": selected[0].experiment["configuration"],
                                  "network": network, "scenario": scenario, "seeds": ";".join(str(r.seed) for r in selected),
                                  "metric": metric.key, "unit": metric.unit, "mean": average, "sample_sd": sd,
                                  "available_runs": n, "total_runs": len(selected)})
        lines.append("")
        lines += markdown_table(["Controllore", "Seed", "Attesa veicoli (s)", "Fermi medi", "Velocità (m/s)",
                                 "Arrivi", "Backlog finale", "Attesa pedoni (s)"], rows)
        lines += ["### Medie tra seed disponibili", "", "Questa tabella usa tutti i seed elencati per ogni controllore. "
                  "Il confronto successivo usa soltanto quelli condivisi.", ""]
        lines += markdown_table(["Controllore", "Seed", *(m.label + f" ({m.unit})" for m in CORE)],
                                 [[name, ", ".join(str(r.seed) for r in selected),
                                   *(mean_sd(selected, m.key) for m in CORE)] for name, selected in experiments.items()])
        for name, selected in experiments.items():
            expected_guard = selected[0].experiment.get("guard_signals", 0)
            if expected_guard:
                complete = [r for r in selected if r.guard_max_s is not None]
                if len(complete) == len(selected):
                    lines += [f"Guard — {name}: massimo intervallo monitorato tra questi seed "
                              f"{fmt(max(r.guard_max_s for r in complete))} s; "
                              f"movimenti con superamento, sommati tra seed: {sum(r.guard_exceeded for r in complete)}. "
                              "Il tempo monitorato non è l'attesa individuale.", ""]
                else:
                    lines += [f"Guard — {name}: riepiloghi incompleti; nessuna conclusione sul rispetto delle soglie.", ""]
            teleports = [r.values["teleports"] for r in selected]
            if all(value is not None for value in teleports):
                lines += [f"Teleport — {name}: {sum(teleports):g} complessivi nelle {len(selected)} valutazioni.", ""]
        baseline = experiments.get(baseline_name)
        if baseline is None:
            lines += [f"Riferimento '{baseline_name}' assente per questa rete/scenario: nessun confronto.", ""]
            continue
        for name, selected in experiments.items():
            if name == baseline_name:
                continue
            candidate, reference, notes = paired_runs(selected, baseline)
            lines += [f"### {name} rispetto a {baseline_name}", "", *notes, ""]
            if not candidate:
                continue
            seed_list = ", ".join(str(r.seed) for r in candidate)
            lines += [f"Seed condivisi: **{seed_list}**. Valori: media ± SD campionaria.", ""]
            table = []
            for metric in METRICS:
                ca, cs, _ = stats(candidate, metric.key)
                ba, bs, _ = stats(reference, metric.key)
                difference, percentage = delta(ca, ba)
                for a, b in zip(candidate, reference):
                    diff, pct = delta(a.values[metric.key], b.values[metric.key])
                    comparisons.append({"network": network, "scenario": scenario, "candidate": name,
                                        "baseline": baseline_name, "scope": "seed", "seeds": str(a.seed),
                                        "n_seeds": 1, "metric": metric.key, "unit": metric.unit,
                                        "candidate_mean": a.values[metric.key], "baseline_mean": b.values[metric.key],
                                        "candidate_sd": None, "baseline_sd": None,
                                        "difference": diff, "percent_change": pct})
                comparisons.append({"network": network, "scenario": scenario, "candidate": name,
                                    "baseline": baseline_name, "scope": "paired_mean", "seeds": seed_list,
                                    "n_seeds": len(candidate), "metric": metric.key, "unit": metric.unit,
                                    "candidate_mean": ca, "baseline_mean": ba, "candidate_sd": cs, "baseline_sd": bs,
                                    "difference": difference, "percent_change": percentage})
                table.append([metric.label + f" ({metric.unit})", mean_sd(reference, metric.key),
                              mean_sd(candidate, metric.key), fmt(difference), fmt(percentage, 1) + "%" if percentage is not None else "n.d."])
            lines += markdown_table(["Metrica", baseline_name, name, "Differenza assoluta", "Variazione"], table)
            for key, label, unit in [("vehicle_wait_s", "L'attesa media veicolare", "s"),
                                     ("arrivals", "Il numero medio di veicoli arrivati", "veicoli"),
                                     ("backlog", "Il backlog finale medio", "veicoli"),
                                     ("pedestrian_wait_s", "L'attesa media pedonale", "s")]:
                a, _, _ = stats(candidate, key)
                b, _, _ = stats(reference, key)
                difference, percentage = delta(a, b)
                if difference is None:
                    continue
                direction = "aumenta" if difference > 0 else "diminuisce" if difference < 0 else "resta invariato"
                change = f" ({fmt(percentage, 1)}%)" if percentage is not None else " (percentuale n.d.: riferimento zero)"
                lines.append(f"- {label} passa da {fmt(b)} a {fmt(a)} {unit}: {direction}{change}.")
            lines += ["", "Il confronto descrive questi casi e questo riferimento; non attribuisce le differenze "
                      "a una causa specifica e non assegna un vincitore globale tra metriche diverse.", ""]
    lines += ["## CSV sorgente", ""]
    lines += [f"- {r.experiment['name']}, {r.experiment['network']}, {r.scenario}, seed {r.seed}: "
              f"[{r.source.name}](<{r.source}>)" for r in runs]
    return "\n".join(lines) + "\n", by_seed, summaries, comparisons


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", type=Path, default=Path.cwd(), help="Radice progetto (predefinita: cartella corrente).")
    parser.add_argument("--seeds", type=int, nargs="+", help="Es. --seeds 48 49; omettere per tutti i seed disponibili.")
    parser.add_argument("--scenarios", nargs="+", help="Es. --scenarios normal high; omettere per tutti gli scenari.")
    parser.add_argument("--baseline", default="Fixed-Time", help="Nome esatto del riferimento in EXPERIMENTS.")
    parser.add_argument("--output", type=Path, default=Path("outputs/analysis"), help="Cartella dei quattro file prodotti.")
    args = parser.parse_args(argv)
    project = args.project_root.resolve()
    output = args.output.resolve() if args.output.is_absolute() else (project / args.output).resolve()
    try:
        runs = collect_runs(project, EXPERIMENTS, args.seeds, args.scenarios)
        report, per_seed, summary, comparisons = build_report(runs, args.baseline)
        destinations = {output / name for name in ("results_by_seed.csv", "summary.csv", "comparisons.csv", "report.md")}
        if destinations & {run.source for run in runs}:
            raise AnalysisError("La cartella di output sovrascriverebbe un CSV sorgente; scegli un altro --output.")
        output.mkdir(parents=True, exist_ok=True)
        write_csv(output / "results_by_seed.csv", per_seed)
        write_csv(output / "summary.csv", summary)
        write_csv(output / "comparisons.csv", comparisons)
        (output / "report.md").write_text(report, encoding="utf-8")
    except (AnalysisError, OSError, KeyError, csv.Error) as error:
        print(f"Analisi interrotta: {error}", file=sys.stderr)
        return 1
    print(f"Analizzate {len(runs)} valutazioni. Risultati in: {output}")
    print("Creati: report.md, results_by_seed.csv, summary.csv, comparisons.csv")
    print("I CSV sorgente sono stati soltanto letti; nessuna simulazione è stata avviata.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
