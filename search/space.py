"""search/space.py — Parse YAML search space definitions and suggest values via Optuna."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import yaml
import optuna


def load_search_space(path: str | Path) -> dict[str, dict]:
    """Load a search space YAML file and return the raw spec dict."""
    with open(path) as f:
        return yaml.safe_load(f)


def _eval_condition(condition: str, params: dict[str, Any]) -> bool:
    """
    Evaluate a simple condition string like "quantize == True"
    against already-sampled params.
    """
    try:
        # Replace param names with their values
        expr = condition
        for key, val in params.items():
            expr = expr.replace(key, repr(val))
        return bool(ast.literal_eval(expr))
    except Exception:
        return True  # If condition can't be parsed, include the param


def suggest_hyperparams(
    trial: optuna.Trial,
    search_space: dict[str, dict],
) -> dict[str, Any]:
    """
    Given an Optuna trial and a parsed search space spec, suggest all
    hyperparameters for this trial. Handles conditional params.

    Returns a flat dict of {param_name: value}.
    """
    params: dict[str, Any] = {}

    for name, spec in search_space.items():
        # Check condition — skip param if condition on previous params not met
        condition = spec.get("condition")
        if condition and not _eval_condition(condition, params):
            continue

        kind = spec["type"]

        if kind == "float":
            params[name] = trial.suggest_float(
                name,
                low=spec["low"],
                high=spec["high"],
                step=spec.get("step"),
                log=spec.get("log", False),
            )

        elif kind == "int":
            params[name] = trial.suggest_int(
                name,
                low=spec["low"],
                high=spec["high"],
                step=spec.get("step", 1),
                log=spec.get("log", False),
            )

        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])

        else:
            raise ValueError(f"Unknown search space type '{kind}' for param '{name}'")

    return params
