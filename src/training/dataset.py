"""
SafeRAG - Training Dataset

Loads QA pairs from JSON, applies chat template formatting, and creates
PyTorch Datasets for HuggingFace Trainer fine-tuning.

Supports:
  - Single-turn and multi-turn QA pairs (QAPair format)
  - Chat template application (Qwen, LLaMA, etc.)
  - Train/validation split
  - Tokenization with truncation and padding

Usage:
    dataset = FineTuneDataset.from_qa_file(
        "data/processed/qa_pairs.json",
        tokenizer=tokenizer,
        max_length=4096,
    )
"""

from __future__ import annotations

import json
import random
import logging
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset

logger = logging.getLogger("saferag.training.dataset")


# ---------------------------------------------------------------------------
# Dataset class
# ---------------------------------------------------------------------------

class FineTuneDataset(Dataset):
    """
    PyTorch Dataset for SFT fine-tuning on QA pairs.

    Each item returns tokenized inputs with labels, suitable for
    causal LM training with HuggingFace Trainer.

    Usage:
        ds = FineTuneDataset(qa_pairs, tokenizer, max_length=4096)
        dataloader = DataLoader(ds, batch_size=4)
    """

    def __init__(
        self,
        qa_pairs: list[dict],
        tokenizer,
        max_length: int = 4096,
        system_prompt: str = "",
        use_chat_template: bool = True,
    ):
        self.qa_pairs = qa_pairs
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.system_prompt = system_prompt
        self.use_chat_template = use_chat_template

    def __len__(self) -> int:
        return len(self.qa_pairs)

    def __getitem__(self, idx: int) -> dict:
        qa = self.qa_pairs[idx]
        messages = list(qa.get("messages", []))

        # Prepend system prompt if provided
        if self.system_prompt:
            messages = [{"role": "system", "content": self.system_prompt}] + messages

        if self.use_chat_template and hasattr(self.tokenizer, "apply_chat_template"):
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        else:
            text = _manual_chat_format(messages)

        # Tokenize
        tokenized = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors=None,  # return python lists
        )

        input_ids = tokenized["input_ids"]
        attention_mask = tokenized["attention_mask"]

        # Labels: same as input_ids for causal LM (loss on all tokens)
        # We mask the user/system parts so loss is only computed on assistant tokens
        labels = list(input_ids)

        if self.use_chat_template and self.system_prompt:
            labels = _mask_non_assistant_tokens(
                input_ids, labels, messages, self.tokenizer
            )

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    @classmethod
    def from_qa_file(
        cls,
        filepath: str | Path,
        tokenizer,
        max_length: int = 4096,
        system_prompt: str = "",
        use_chat_template: bool = True,
        max_samples: int | None = None,
    ) -> "FineTuneDataset":
        """
        Load QA pairs from a JSON file and create a dataset.

        Args:
            filepath: Path to JSON file with QA pairs.
            tokenizer: HuggingFace tokenizer.
            max_length: Maximum token length for truncation.
            system_prompt: System prompt to prepend to all examples.
            use_chat_template: Whether to use tokenizer's chat_template.
            max_samples: Cap on number of samples (None = use all).
        """
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Handle different JSON formats
        if isinstance(data, list):
            qa_pairs = data
        elif isinstance(data, dict) and "messages" in data:
            qa_pairs = [data]
        elif isinstance(data, dict):
            # Try to find the list of QA pairs
            for key in ["qa_pairs", "data", "samples", "train"]:
                if key in data:
                    qa_pairs = data[key]
                    break
            else:
                qa_pairs = [data]
        else:
            raise ValueError(f"Unexpected data format in {filepath}: {type(data)}")

        if max_samples and len(qa_pairs) > max_samples:
            qa_pairs = random.sample(qa_pairs, max_samples)

        logger.info("Loaded %d QA pairs from %s", len(qa_pairs), filepath)

        return cls(
            qa_pairs=qa_pairs,
            tokenizer=tokenizer,
            max_length=max_length,
            system_prompt=system_prompt,
            use_chat_template=use_chat_template,
        )

    @classmethod
    def from_qa_pairs(
        cls,
        qa_pairs: list,  # list of QAPair objects
        tokenizer,
        max_length: int = 4096,
        system_prompt: str = "",
        use_chat_template: bool = True,
        max_samples: int | None = None,
    ) -> "FineTuneDataset":
        """Create dataset from a list of QAPair objects (from qa_generator)."""
        data = [qa.to_dict() for qa in qa_pairs]
        if max_samples and len(data) > max_samples:
            data = random.sample(data, max_samples)
        return cls(
            qa_pairs=data,
            tokenizer=tokenizer,
            max_length=max_length,
            system_prompt=system_prompt,
            use_chat_template=use_chat_template,
        )


# ---------------------------------------------------------------------------
# Data Collator
# ---------------------------------------------------------------------------

class ChatDataCollator:
    """
    Dynamic padding collator for chat datasets.
    Pads input_ids, attention_mask, and labels to the longest sequence in the batch.
    """

    def __init__(self, tokenizer, pad_to_multiple_of: int | None = None):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of
        self.pad_token_id = tokenizer.pad_token_id or 0

    def __call__(self, batch: list[dict]) -> dict:
        input_ids = [item["input_ids"] for item in batch]
        attention_mask = [item["attention_mask"] for item in batch]
        labels = [item["labels"] for item in batch]

        # Pad to max length in batch
        max_len = max(len(ids) for ids in input_ids)

        if self.pad_to_multiple_of:
            max_len = ((max_len + self.pad_to_multiple_of - 1)
                        // self.pad_to_multiple_of * self.pad_to_multiple_of)

        padded_input_ids = []
        padded_attention_mask = []
        padded_labels = []

        for i in range(len(batch)):
            pad_len = max_len - len(input_ids[i])
            padded_input_ids.append(
                input_ids[i] + [self.pad_token_id] * pad_len
            )
            padded_attention_mask.append(
                attention_mask[i] + [0] * pad_len
            )
            # Labels: pad with -100 so loss is ignored on padding
            padded_labels.append(
                labels[i] + [-100] * pad_len
            )

        return {
            "input_ids": torch.tensor(padded_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(padded_attention_mask, dtype=torch.long),
            "labels": torch.tensor(padded_labels, dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Train/Val split
# ---------------------------------------------------------------------------

def split_dataset(
    dataset: FineTuneDataset,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[FineTuneDataset, FineTuneDataset]:
    """
    Split a FineTuneDataset into train and validation sets.

    Returns (train_dataset, val_dataset).
    """
    n = len(dataset)
    n_val = max(1, int(n * val_ratio))
    indices = list(range(n))
    random.seed(seed)
    random.shuffle(indices)

    val_indices = set(indices[:n_val])
    train_indices = indices[n_val:]

    train_pairs = [dataset.qa_pairs[i] for i in train_indices]
    val_pairs = [dataset.qa_pairs[i] for i in val_indices]

    train_ds = FineTuneDataset(
        qa_pairs=train_pairs,
        tokenizer=dataset.tokenizer,
        max_length=dataset.max_length,
        system_prompt=dataset.system_prompt,
        use_chat_template=dataset.use_chat_template,
    )
    val_ds = FineTuneDataset(
        qa_pairs=val_pairs,
        tokenizer=dataset.tokenizer,
        max_length=dataset.max_length,
        system_prompt=dataset.system_prompt,
        use_chat_template=dataset.use_chat_template,
    )

    logger.info("Split: train=%d, val=%d", len(train_ds), len(val_ds))
    return train_ds, val_ds


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _manual_chat_format(messages: list[dict]) -> str:
    """Manual chat formatting for tokenizers without chat_template."""
    parts = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            parts.append(f"<|system|>\n{content}</s>")
        elif role == "user":
            parts.append(f"<|user|>\n{content}</s>")
        elif role == "assistant":
            parts.append(f"<|assistant|>\n{content}</s>")
    return "\n".join(parts)


def _mask_non_assistant_tokens(
    input_ids: list[int],
    labels: list[int],
    messages: list[dict],
    tokenizer,
) -> list[int]:
    """
    Mask non-assistant tokens in labels so loss is only computed on
    the assistant's responses. Uses the chat template to locate
    assistant turn boundaries.
    """
    # Build individual turn strings to find assistant boundaries
    assistant_texts = []
    for msg in messages:
        if msg["role"] == "assistant":
            # Format this single assistant turn
            turn = tokenizer.apply_chat_template(
                [msg], tokenize=False, add_generation_prompt=False
            ) if hasattr(tokenizer, "apply_chat_template") else msg["content"]
            assistant_texts.append(turn)

    if not assistant_texts:
        return labels

    # Simple approach: tokenize the full text, find spans matching
    # assistant tokens, and mask everything else
    masked = [-100] * len(labels)

    # For each assistant turn, find its token span
    full_text = tokenizer.decode(input_ids, skip_special_tokens=False)

    for atext in assistant_texts:
        atext_tokens = tokenizer.encode(atext, add_special_tokens=False)
        # Find this token sequence in input_ids (approximate)
        for i in range(len(input_ids) - len(atext_tokens) + 1):
            if input_ids[i:i + len(atext_tokens)] == atext_tokens:
                for j in range(i, i + len(atext_tokens)):
                    masked[j] = labels[j]
                break
        else:
            # Fallback: token match failed — use all labels as-is
            return list(labels)

    return masked
