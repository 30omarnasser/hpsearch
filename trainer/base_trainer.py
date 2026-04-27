"""trainer/base_trainer.py — Abstract interface that all trainers must implement."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import optuna


@dataclass
class TrainerConfig:
    """
    Merged config = base_config.yaml values + trial hyperparams.
    Passed into every trainer.
    """
    # Model
    model_name: str = "mistralai/Mistral-7B-v0.1"
    tokenizer_name: str | None = None

    # Data
    dataset_path: str = "tatsu-lab/alpaca"
    dataset_split: str = "train"
    eval_split: str | None = "validation"
    eval_size: float = 0.1
    text_column: str = "text"
    prompt_template: str | None = None
    max_seq_length: int = 512

    # Training
    learning_rate: float = 2e-4
    num_epochs: int = 3
    max_steps: int = -1
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    lr_scheduler_type: str = "cosine"
    optimizer: str = "adamw_torch"
    max_grad_norm: float = 1.0
    fp16: bool = False
    bf16: bool = True
    gradient_checkpointing: bool = True
    seed: int = 42
    dataloader_num_workers: int = 4

    # Output
    output_dir: str = "results/trials"
    logging_steps: int = 10
    eval_steps: int = 100

    # Trial-specific (set by orchestrator)
    trial_id: int = 0
    trial_params: dict[str, Any] = field(default_factory=dict)

    @property
    def trial_output_dir(self) -> Path:
        return Path(self.output_dir) / f"trial_{self.trial_id:04d}"


class BaseTrainer(ABC):
    """
    Abstract base class for fine-tuning trainers.

    Subclass this to implement LoRA, QLoRA, or full fine-tuning.
    The `train()` method must return the primary metric value (e.g. eval_loss).
    """

    def __init__(self, config: TrainerConfig):
        self.config = config

    @abstractmethod
    def setup_model(self) -> None:
        """Load and configure the model (with quantization, adapters, etc.)."""
        ...

    @abstractmethod
    def setup_data(self) -> None:
        """Load and tokenize the dataset."""
        ...

    @abstractmethod
    def train(self, trial: optuna.Trial | None = None) -> float:
        """
        Run training.

        Args:
            trial: Optuna trial for intermediate reporting + pruning.
                   Pass None when running a standalone (non-search) train.

        Returns:
            float: The metric value to optimize (e.g. eval_loss).
        """
        ...

    def run(self, trial: optuna.Trial | None = None) -> float:
        """Full pipeline: setup → train → return metric."""
        self.setup_model()
        self.setup_data()
        return self.train(trial=trial)
