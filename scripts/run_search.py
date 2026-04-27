"""scripts/run_search.py — Main entrypoint for hyperparameter search."""

from __future__ import annotations

import sys
from pathlib import Path

# Make sure project root is on path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import optuna
import typer
import yaml
from omegaconf import OmegaConf
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from search import load_search_space, suggest_hyperparams, build_sampler, build_pruner, create_or_load_study
from trainer import TrainerConfig, LoRATrainer, FullFinetuneTrainer
from tracker import setup_mlflow, log_best_trial

app = typer.Typer(pretty_exceptions_show_locals=False)
console = Console()


def load_config(method: str) -> dict:
    base = OmegaConf.load(ROOT / "configs" / "base_config.yaml")
    return OmegaConf.to_container(base, resolve=True)


def make_trainer(method: str, config: TrainerConfig):
    if method == "lora":
        return LoRATrainer(config)
    elif method == "full":
        return FullFinetuneTrainer(config)
    else:
        raise ValueError(f"Unknown method '{method}'. Choose 'lora' or 'full'.")


@app.command()
def main(
    method: str = typer.Option("lora", help="Fine-tuning method: lora | full"),
    trials: int = typer.Option(None, help="Number of trials (overrides config)"),
    study_name: str = typer.Option(None, help="Optuna study name (overrides config)"),
    storage: str = typer.Option(None, help="Optuna storage URI (overrides config)"),
    prune: bool = typer.Option(False, help="Enable trial pruning"),
    config_path: str = typer.Option(None, help="Path to a custom base_config.yaml"),
    sampler: str = typer.Option(None, help="Optuna sampler: tpe | random | cmaes | grid"),
):
    """
    Run hyperparameter search for LLM fine-tuning.

    Examples:
        python scripts/run_search.py --method lora --trials 20
        python scripts/run_search.py --method full --trials 10 --prune
        python scripts/run_search.py --method lora --study-name resume_run --storage sqlite:///results/optuna.db
    """
    # ── Load config ─────────────────────────────────────────────────────────
    cfg_path = config_path or (ROOT / "configs" / "base_config.yaml")
    cfg = OmegaConf.to_container(OmegaConf.load(cfg_path), resolve=True)

    # CLI overrides
    if trials is not None:
        cfg["n_trials"] = trials
    if study_name is not None:
        cfg["study_name"] = study_name
    if storage is not None:
        cfg["storage"] = storage
    if sampler is not None:
        cfg["sampler"] = sampler
    cfg["method"] = method

    # ── Search space ────────────────────────────────────────────────────────
    space_file = ROOT / "configs" / (
        "lora_search_space.yaml" if method == "lora" else "full_ft_search_space.yaml"
    )
    search_space = load_search_space(space_file)

    # ── Optuna study ────────────────────────────────────────────────────────
    opt_sampler = build_sampler(cfg["sampler"], seed=cfg["seed"])
    opt_pruner = build_pruner(cfg["pruner"] if prune else "none")

    study = create_or_load_study(
        study_name=cfg["study_name"],
        direction=cfg["direction"],
        storage=cfg.get("storage"),
        sampler=opt_sampler,
        pruner=opt_pruner,
    )

    # ── MLflow ──────────────────────────────────────────────────────────────
    setup_mlflow(cfg["mlflow_uri"], cfg["mlflow_experiment"])

    # ── Objective ───────────────────────────────────────────────────────────
    def objective(trial: optuna.Trial) -> float:
        trial_params = suggest_hyperparams(trial, search_space)

        console.print(Panel(
            f"[bold cyan]Trial {trial.number}[/bold cyan]\n" +
            "\n".join(f"  [yellow]{k}[/yellow] = {v}" for k, v in trial_params.items()),
            title="Starting Trial",
            border_style="cyan",
        ))

        trainer_config = TrainerConfig(
            **{k: v for k, v in cfg.items() if hasattr(TrainerConfig, k) and k not in ("trial_id", "trial_params")},
            trial_id=trial.number,
            trial_params=trial_params,
        )

        import mlflow
        with mlflow.start_run(run_name=f"trial_{trial.number:04d}"):
            mlflow.log_params({**{k: str(v) for k, v in cfg.items()}, **trial_params})
            mlflow.set_tag("trial_number", trial.number)
            mlflow.set_tag("method", method)

            try:
                trainer = make_trainer(method, trainer_config)
                metric = trainer.run(trial=trial)
                mlflow.log_metric(cfg["metric"], metric)
                mlflow.set_tag("trial_state", "completed")
                console.print(f"[green]✓ Trial {trial.number} finished — {cfg['metric']} = {metric:.4f}[/green]")
                return metric

            except optuna.TrialPruned:
                mlflow.set_tag("trial_state", "pruned")
                console.print(f"[yellow]⚡ Trial {trial.number} pruned[/yellow]")
                raise

            except Exception as e:
                mlflow.set_tag("trial_state", "failed")
                console.print(f"[red]✗ Trial {trial.number} failed: {e}[/red]")
                raise

    # ── Run study ───────────────────────────────────────────────────────────
    console.print(Panel(
        f"[bold]Method:[/bold] {method}\n"
        f"[bold]Model:[/bold] {cfg['model_name']}\n"
        f"[bold]Trials:[/bold] {cfg['n_trials']}\n"
        f"[bold]Sampler:[/bold] {cfg['sampler']}\n"
        f"[bold]Pruner:[/bold] {cfg['pruner'] if prune else 'none'}\n"
        f"[bold]Study:[/bold] {cfg['study_name']}\n"
        f"[bold]Optimizing:[/bold] {cfg['direction']} {cfg['metric']}",
        title="🔬 HPSearch",
        border_style="bold magenta",
    ))

    study.optimize(
        objective,
        n_trials=cfg["n_trials"],
        catch=(Exception,),
        show_progress_bar=True,
    )

    # ── Summary ─────────────────────────────────────────────────────────────
    best = study.best_trial
    log_best_trial(study, cfg["metric"])

    table = Table(title="🏆 Best Trial", show_header=True, header_style="bold green")
    table.add_column("Hyperparameter", style="cyan")
    table.add_column("Value", style="yellow")
    table.add_row("Trial #", str(best.number))
    table.add_row(cfg["metric"], f"{best.value:.4f}")
    for k, v in best.params.items():
        table.add_row(k, str(v))
    console.print(table)

    # Export results JSON
    export_path = ROOT / "results" / "results.json"
    export_path.parent.mkdir(exist_ok=True)
    import json, pandas as pd
    df = study.trials_dataframe()
    df.to_json(export_path, orient="records", indent=2)
    console.print(f"\n[dim]Results exported to {export_path}[/dim]")
    console.print("[dim]Launch dashboard: cd dashboard && npm run dev[/dim]")


if __name__ == "__main__":
    app()
