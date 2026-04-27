"""search/pruner.py — Build Optuna pruners for early stopping of bad trials."""

from __future__ import annotations

import optuna
from optuna.pruners import (
    MedianPruner,
    HyperbandPruner,
    NopPruner,
    PercentilePruner,
)


def build_pruner(name: str, n_warmup_steps: int = 5) -> optuna.pruners.BasePruner:
    """
    Build an Optuna pruner by name.

    Pruners kill a trial early if it's clearly underperforming,
    saving compute for more promising hyperparameter configurations.

    Args:
        name:           "median" | "hyperband" | "percentile" | "none"
        n_warmup_steps: How many eval steps to run before pruning is considered.

    Returns:
        An Optuna BasePruner instance.
    """
    name = name.lower()

    if name == "median":
        # Prune if trial's intermediate value is worse than median of completed trials
        return MedianPruner(n_startup_trials=5, n_warmup_steps=n_warmup_steps)

    elif name == "hyperband":
        # Successive halving — great for large trial counts
        return HyperbandPruner(min_resource=n_warmup_steps, max_resource=100, reduction_factor=3)

    elif name == "percentile":
        # Prune bottom X% of trials
        return PercentilePruner(percentile=25.0, n_startup_trials=5, n_warmup_steps=n_warmup_steps)

    elif name == "none":
        return NopPruner()

    else:
        raise ValueError(f"Unknown pruner '{name}'. Choose from: median, hyperband, percentile, none")
