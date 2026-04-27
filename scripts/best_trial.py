"""scripts/best_trial.py — Print a summary of the best trial."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import typer
import optuna
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

app = typer.Typer()
console = Console()


@app.command()
def main(
    study_name: str = typer.Option(..., help="Optuna study name"),
    storage: str = typer.Option("sqlite:///results/optuna.db", help="Optuna storage URI"),
    top_n: int = typer.Option(5, help="Show top N trials"),
):
    """Print the best hyperparameter configuration found by the search."""
    study = optuna.load_study(study_name=study_name, storage=storage)

    best = study.best_trial
    console.print(Panel(
        f"[bold]Study:[/bold] {study_name}\n"
        f"[bold]Total trials:[/bold] {len(study.trials)}\n"
        f"[bold]Best trial:[/bold] #{best.number}\n"
        f"[bold]Best value:[/bold] {best.value:.6f}",
        title="🏆 Best Trial",
        border_style="green",
    ))

    # Best params table
    table = Table(title="Best Hyperparameters", show_header=True, header_style="bold cyan")
    table.add_column("Parameter", style="yellow")
    table.add_column("Value", style="white")
    for k, v in best.params.items():
        table.add_row(k, str(v))
    console.print(table)

    # Top N table
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    completed.sort(key=lambda t: t.value or float("inf"))

    top_table = Table(title=f"Top {top_n} Trials", show_header=True, header_style="bold magenta")
    top_table.add_column("Rank", style="dim")
    top_table.add_column("Trial #")
    top_table.add_column("Value", style="green")
    for param_key in (completed[0].params.keys() if completed else []):
        top_table.add_column(param_key, style="cyan")

    for i, t in enumerate(completed[:top_n]):
        top_table.add_row(
            str(i + 1),
            str(t.number),
            f"{t.value:.4f}",
            *[str(t.params.get(k, "-")) for k in (completed[0].params.keys() if completed else [])],
        )
    console.print(top_table)

    # Print as Python dict for easy copy-paste
    console.print("\n[bold]Copy-paste config:[/bold]")
    console.print_json(
        __import__("json").dumps(best.params, indent=2)
    )


if __name__ == "__main__":
    app()
