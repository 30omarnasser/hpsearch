"""search/sampler.py — Build Optuna samplers and create/load studies."""

from __future__ import annotations

import optuna
from optuna.samplers import (
    TPESampler,
    RandomSampler,
    CmaEsSampler,
    GridSampler,
)


def build_sampler(name: str, seed: int = 42, search_space: dict | None = None) -> optuna.samplers.BaseSampler:
    """
    Build an Optuna sampler by name.

    Args:
        name:         "tpe" | "random" | "cmaes" | "grid"
        seed:         Random seed for reproducibility.
        search_space: Required only for GridSampler — the full search space dict.

    Returns:
        An Optuna BaseSampler instance.
    """
    name = name.lower()

    if name == "tpe":
        return TPESampler(seed=seed, multivariate=True, group=True)

    elif name == "random":
        return RandomSampler(seed=seed)

    elif name == "cmaes":
        return CmaEsSampler(seed=seed)

    elif name == "grid":
        if search_space is None:
            raise ValueError("GridSampler requires a search_space dict.")
        # Build grid from categorical choices only (GridSampler needs explicit grid)
        grid: dict[str, list] = {}
        for name_, spec in search_space.items():
            if spec["type"] == "categorical":
                grid[name_] = spec["choices"]
            elif spec["type"] == "int":
                grid[name_] = list(range(spec["low"], spec["high"] + 1, spec.get("step", 1)))
            # Float grids not supported — will warn
        return GridSampler(grid)

    else:
        raise ValueError(f"Unknown sampler '{name}'. Choose from: tpe, random, cmaes, grid")


def create_or_load_study(
    study_name: str,
    direction: str,
    storage: str | None,
    sampler: optuna.samplers.BaseSampler,
    pruner: optuna.pruners.BasePruner,
) -> optuna.Study:
    """
    Create a new Optuna study or resume an existing one (if storage is set).

    Args:
        study_name: Unique study identifier.
        direction:  "minimize" or "maximize".
        storage:    SQLite/PostgreSQL URI or None for in-memory.
        sampler:    Optuna sampler instance.
        pruner:     Optuna pruner instance.

    Returns:
        optuna.Study
    """
    return optuna.create_study(
        study_name=study_name,
        direction=direction,
        storage=storage,
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,  # Resume if study already exists in storage
    )
