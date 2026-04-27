"""trainer/lora_trainer.py — LoRA and QLoRA fine-tuning trainer."""

from __future__ import annotations

import os
from typing import Any

import optuna
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    TrainerCallback,
)
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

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


class LoRATrainer(BaseTrainer):
    """
    Trainer for LoRA and QLoRA fine-tuning using PEFT + SFTTrainer.

    Trial hyperparams consumed from config.trial_params:
        learning_rate, lora_r, lora_alpha, lora_dropout,
        lora_target_modules, gradient_accumulation_steps,
        quantize, bnb_4bit_quant_type, bnb_4bit_compute_dtype, use_nested_quant
    """

    def __init__(self, config: TrainerConfig):
        super().__init__(config)
        self.model = None
        self.tokenizer = None
        self.train_dataset = None
        self.eval_dataset = None

    # ── Setup ──────────────────────────────────────────────────────────────

    def setup_model(self) -> None:
        p = self.config.trial_params
        tok_name = self.config.tokenizer_name or self.config.model_name

        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tok_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Optional QLoRA quantization
        quantize = p.get("quantize", False)
        bnb_config = None
        if quantize:
            compute_dtype_str = p.get("bnb_4bit_compute_dtype", "bfloat16")
            compute_dtype = torch.bfloat16 if compute_dtype_str == "bfloat16" else torch.float16
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=p.get("bnb_4bit_quant_type", "nf4"),
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=p.get("use_nested_quant", False),
            )

        # Load base model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if self.config.bf16 else torch.float16,
        )

        if quantize:
            self.model = prepare_model_for_kbit_training(
                self.model,
                use_gradient_checkpointing=self.config.gradient_checkpointing,
            )

        # LoRA adapter
        target_modules_str = p.get("lora_target_modules", "q_proj,v_proj")
        target_modules = [m.strip() for m in target_modules_str.split(",")]

        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=p.get("lora_r", 16),
            lora_alpha=p.get("lora_alpha", 32),
            lora_dropout=p.get("lora_dropout", 0.05),
            target_modules=target_modules,
            bias="none",
        )
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()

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
        self.train_dataset = train_raw.map(formatter)
        self.eval_dataset = eval_raw.map(formatter)

    # ── Train ──────────────────────────────────────────────────────────────

    def train(self, trial: optuna.Trial | None = None) -> float:
        p = self.config.trial_params
        output_dir = str(self.config.trial_output_dir)
        os.makedirs(output_dir, exist_ok=True)

        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=self.config.num_epochs,
            max_steps=self.config.max_steps,
            per_device_train_batch_size=self.config.per_device_train_batch_size,
            per_device_eval_batch_size=self.config.per_device_eval_batch_size,
            gradient_accumulation_steps=p.get("gradient_accumulation_steps", self.config.gradient_accumulation_steps),
            learning_rate=p.get("learning_rate", self.config.learning_rate),
            warmup_ratio=self.config.warmup_ratio,
            weight_decay=self.config.weight_decay,
            lr_scheduler_type=p.get("lr_scheduler_type", "cosine"),
            optim=p.get("optimizer", "adamw_torch"),
            max_grad_norm=self.config.max_grad_norm,
            fp16=self.config.fp16,
            bf16=self.config.bf16,
            gradient_checkpointing=self.config.gradient_checkpointing,
            evaluation_strategy="steps",
            eval_steps=self.config.eval_steps,
            logging_steps=self.config.logging_steps,
            save_strategy="no",  # Don't save every trial; save best separately
            seed=self.config.seed,
            report_to="none",  # MLflow handled separately
            dataloader_num_workers=self.config.dataloader_num_workers,
        )

        callbacks = []
        if trial is not None:
            callbacks.append(OptunaPruningCallback(trial, metric="eval_loss"))

        trainer = SFTTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            dataset_text_field="text",
            max_seq_length=self.config.max_seq_length,
            callbacks=callbacks,
        )

        trainer.train()
        metrics = trainer.evaluate()
        return metrics.get("eval_loss", float("inf"))
