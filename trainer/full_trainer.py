"""trainer/full_trainer.py — Full fine-tuning trainer (no adapter)."""

from __future__ import annotations

import os

import optuna
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    TrainerCallback,
    DataCollatorForLanguageModeling,
    Trainer,
)

from .base_trainer import BaseTrainer, TrainerConfig
from .utils import load_data, build_prompt_formatter, tokenize_dataset


class OptunaPruningCallback(TrainerCallback):
    """Report eval metrics to Optuna and prune bad trials early."""

    def __init__(self, trial: optuna.Trial, metric: str = "eval_loss"):
        self.trial = trial
        self.metric = metric
        self._step = 0

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics is None:
            return
        value = metrics.get(self.metric)
        if value is None:
            return
        self._step += 1
        self.trial.report(value, step=self._step)
        if self.trial.should_prune():
            raise optuna.TrialPruned(f"Pruned at eval step {self._step} (metric={value:.4f})")


class FullFinetuneTrainer(BaseTrainer):
    """
    Trainer for standard full fine-tuning using HuggingFace Trainer.

    Trial hyperparams consumed from config.trial_params:
        learning_rate, lr_scheduler_type, warmup_ratio,
        gradient_accumulation_steps, weight_decay, optimizer,
        adam_beta1, adam_beta2, adam_epsilon, max_grad_norm
    """

    def __init__(self, config: TrainerConfig):
        super().__init__(config)
        self.model = None
        self.tokenizer = None
        self.train_dataset = None
        self.eval_dataset = None

    # ── Setup ──────────────────────────────────────────────────────────────

    def setup_model(self) -> None:
        tok_name = self.config.tokenizer_name or self.config.model_name

        self.tokenizer = AutoTokenizer.from_pretrained(tok_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if self.config.bf16 else torch.float16,
        )

        if self.config.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()

    def setup_data(self) -> None:
        formatter = build_prompt_formatter(
            self.config.text_column, self.config.prompt_template
        )
        train_raw, eval_raw = load_data(
            self.config.dataset_path,
            self.config.dataset_split,
            self.config.eval_split,
            self.config.eval_size,
            self.config.seed,
        )
        train_formatted = train_raw.map(formatter)
        eval_formatted = eval_raw.map(formatter)

        self.train_dataset = tokenize_dataset(
            train_formatted, self.tokenizer,
            self.config.max_seq_length, num_workers=self.config.dataloader_num_workers
        )
        self.eval_dataset = tokenize_dataset(
            eval_formatted, self.tokenizer,
            self.config.max_seq_length, num_workers=self.config.dataloader_num_workers
        )

    # ── Train ──────────────────────────────────────────────────────────────

    def train(self, trial: optuna.Trial | None = None) -> float:
        p = self.config.trial_params
        output_dir = str(self.config.trial_output_dir)
        os.makedirs(output_dir, exist_ok=True)

        # Adam optimizer kwargs
        optim_kwargs = {}
        if "adam_beta1" in p or "adam_beta2" in p:
            optim_kwargs["adam_beta1"] = p.get("adam_beta1", 0.9)
            optim_kwargs["adam_beta2"] = p.get("adam_beta2", 0.999)
        if "adam_epsilon" in p:
            optim_kwargs["adam_epsilon"] = p.get("adam_epsilon", 1e-8)

        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=self.config.num_epochs,
            max_steps=self.config.max_steps,
            per_device_train_batch_size=self.config.per_device_train_batch_size,
            per_device_eval_batch_size=self.config.per_device_eval_batch_size,
            gradient_accumulation_steps=p.get("gradient_accumulation_steps", self.config.gradient_accumulation_steps),
            learning_rate=p.get("learning_rate", self.config.learning_rate),
            warmup_ratio=p.get("warmup_ratio", self.config.warmup_ratio),
            weight_decay=p.get("weight_decay", self.config.weight_decay),
            lr_scheduler_type=p.get("lr_scheduler_type", "cosine"),
            optim=p.get("optimizer", "adamw_torch"),
            max_grad_norm=p.get("max_grad_norm", self.config.max_grad_norm),
            fp16=self.config.fp16,
            bf16=self.config.bf16,
            gradient_checkpointing=self.config.gradient_checkpointing,
            evaluation_strategy="steps",
            eval_steps=self.config.eval_steps,
            logging_steps=self.config.logging_steps,
            save_strategy="no",
            seed=self.config.seed,
            report_to="none",
            dataloader_num_workers=self.config.dataloader_num_workers,
            **optim_kwargs,
        )

        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer, mlm=False
        )

        callbacks = []
        if trial is not None:
            callbacks.append(OptunaPruningCallback(trial, metric="eval_loss"))

        trainer = Trainer(
            model=self.model,
            tokenizer=self.tokenizer,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            data_collator=data_collator,
            callbacks=callbacks,
        )

        trainer.train()
        metrics = trainer.evaluate()
        return metrics.get("eval_loss", float("inf"))
