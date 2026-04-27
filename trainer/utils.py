"""trainer/utils.py — Dataset loading, tokenization, prompt formatting helpers."""

from __future__ import annotations

from typing import Callable

from datasets import load_dataset, Dataset, DatasetDict
from transformers import PreTrainedTokenizer


def load_data(
    dataset_path: str,
    dataset_split: str,
    eval_split: str | None,
    eval_size: float,
    seed: int,
) -> tuple[Dataset, Dataset]:
    """
    Load train + eval splits.

    Returns:
        (train_dataset, eval_dataset)
    """
    if dataset_path.endswith(".jsonl") or dataset_path.endswith(".json"):
        raw = load_dataset("json", data_files=dataset_path)
        ds = raw["train"]
    else:
        raw = load_dataset(dataset_path)
        ds = raw[dataset_split]

    if eval_split and eval_split in raw:
        return ds, raw[eval_split]

    # Auto-split
    split = ds.train_test_split(test_size=eval_size, seed=seed)
    return split["train"], split["test"]


def build_prompt_formatter(
    text_column: str,
    prompt_template: str | None,
) -> Callable[[dict], dict]:
    """
    Return a function that converts a dataset row into {"text": "..."}.

    If prompt_template is given, it's a Python f-string–style template
    where column names appear as {column_name}.
    Example: "### Instruction:\n{instruction}\n\n### Response:\n{output}"
    """
    if prompt_template is None:
        def formatter(row: dict) -> dict:
            return {"text": row[text_column]}
    else:
        def formatter(row: dict) -> dict:
            return {"text": prompt_template.format_map(row)}

    return formatter


def tokenize_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    max_seq_length: int,
    text_column: str = "text",
    num_workers: int = 4,
) -> Dataset:
    """
    Tokenize a dataset in-place. Adds `input_ids`, `attention_mask`, `labels`.
    """
    def tokenize(batch):
        out = tokenizer(
            batch[text_column],
            truncation=True,
            max_length=max_seq_length,
            padding=False,
        )
        out["labels"] = out["input_ids"].copy()
        return out

    tokenized = dataset.map(
        tokenize,
        batched=True,
        remove_columns=dataset.column_names,
        num_proc=num_workers,
        desc="Tokenizing",
    )
    return tokenized


def compute_perplexity(eval_loss: float) -> float:
    import math
    return math.exp(eval_loss)
