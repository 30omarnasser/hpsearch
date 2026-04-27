"""tracker/mlflow_tracker.py — MLflow experiment logging integration."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import mlflow
import optuna


def setup_mlflow(tracking_uri: str, experiment_name: str) -> None:
    """Initialize MLflow with the given tracking server and experiment."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


@contextmanager
def trial_run(trial: optuna.Trial, base_config: dict[str, Any], trial_params: dict[str, Any]):
    """
    Context manager: wraps a single Optuna trial in an MLflow run.

    Usage:
        with trial_run(trial, base_config, trial_params) as run:
            metric = trainer.run(trial)
            log_metric(run, "eval_loss", metric)
    """
    run_name = f"trial_{trial.number:04d}"
    with mlflow.start_run(run_name=run_name) as run:
        # Log all hyperparams
        mlflow.log_params({**base_config, **trial_params})
        mlflow.set_tag("trial_number", trial.number)
        mlflow.set_tag("trial_state", "running")
        yield run
        mlflow.set_tag("trial_state", "completed")


def log_metric(run: mlflow.ActiveRun, key: str, value: float, step: int = 0) -> None:
    """Log a single metric to the active MLflow run."""
    with mlflow.start_run(run_id=run.info.run_id):
        mlflow.log_metric(key, value, step=step)


def log_trial_result(
    trial: optuna.Trial,
    metric_name: str,
    metric_value: float,
    trial_params: dict[str, Any],
    state: str = "completed",
) -> None:
    """
    Log the final result of a trial. Call this outside the trial_run context
    if you need to update an existing run (e.g., on pruning).
    """
    with mlflow.start_run(run_name=f"trial_{trial.number:04d}", nested=False) as run:
        mlflow.log_params(trial_params)
        mlflow.log_metric(metric_name, metric_value)
        mlflow.set_tag("trial_state", state)
        mlflow.set_tag("trial_number", trial.number)


def log_best_trial(study: optuna.Study, metric_name: str) -> None:
    """Log a summary run with the best trial's hyperparams and metric."""
    best = study.best_trial
    with mlflow.start_run(run_name="BEST_TRIAL") as run:
        mlflow.log_params(best.params)
        mlflow.log_metric(metric_name, best.value)
        mlflow.set_tag("trial_number", best.number)
        mlflow.set_tag("is_best", "true")
