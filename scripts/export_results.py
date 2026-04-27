"""scripts/export_results.py — Export Optuna study results to JSON for the dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import json
import typer
import optuna
from rich.console import Console

app = typer.Typer()
console = Console()


@app.command()
def main(
    study_name: str = typer.Option(..., help="Name of the Optuna study to export"),
    storage: str = typer.Option("sqlite:///results/optuna.db", help="Optuna storage URI"),
    out: str = typer.Option("results/results.json", help="Output JSON file path"),
):
    """Export an Optuna study to a JSON file for the React dashboard."""
    study = optuna.load_study(study_name=study_name, storage=storage)

    trials_data = []
    for t in study.trials:
        entry = {
            "trial_number": t.number,
            "state": t.state.name,
            "value": t.value,
            "params": t.params,
            "duration_seconds": (t.duration.total_seconds() if t.duration else None),
            "intermediate_values": t.intermediate_values,
        }
        trials_data.append(entry)

    best = study.best_trial
    output = {
        "study_name": study_name,
        "direction": study.direction.name,
        "n_trials": len(study.trials),
        "best_trial": {
            "number": best.number,
            "value": best.value,
            "params": best.params,
        },
        "trials": trials_data,
    }

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    console.print(f"[green]✓ Exported {len(trials_data)} trials to {out_path}[/green]")


if __name__ == "__main__":
    app()
