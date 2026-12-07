"""
SafeRAG - Training Orchestrator

End-to-end fine-tuning pipeline: loads config, prepares data, configures
LoRA/QLoRA, and runs SFT training with HuggingFace Trainer.

Usage:
    trainer = SafeRAGTrainer.from_yaml("configs/train_config.yaml")
    trainer.train()

    # Or programmatically:
    trainer = SafeRAGTrainer(model_loader, train_ds, val_ds, lora_builder)
    trainer.train()
"""

from __future__ import annotations

import os
import json
import logging
import math
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger("saferag.training.trainer")


# ---------------------------------------------------------------------------
# Training configuration
# ---------------------------------------------------------------------------

@dataclass
class TrainingConfig:
    """Full training configuration for SafeRAG fine-tuning."""

    # Mode
    mode: str = "lora"   # full / lora / qlora

    # Paths
    train_file: str = "data/processed/qa_pairs.json"
    val_file: str | None = None
    output_dir: str = "checkpoints/saferag_lora"

    # Data
    max_seq_length: int = 4096
    max_samples: int | None = None
    val_split_ratio: float = 0.1
    chat_template: bool = True

    # Training hyperparameters
    num_epochs: int = 4
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2.0e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # Mixed precision
    fp16: bool = True
    bf16: bool = False

    # Logging & saving
    logging_steps: int = 10
    eval_steps: int = 100
    save_steps: int = 200
    save_total_limit: int = 3
    metric_for_best_model: str = "eval_loss"
    load_best_model_at_end: bool = True

    # Misc
    seed: int = 42
    dataloader_num_workers: int = 0
    resume_from_checkpoint: str | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainingConfig":
        """Load training configuration from YAML."""
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        train_cfg = data.get("training", {})
        data_cfg = data.get("data", {})
        model_cfg = data.get("model", {})

        return cls(
            mode=data.get("mode", "lora"),
            train_file=data_cfg.get("train_file", "data/processed/qa_pairs.json"),
            val_file=data_cfg.get("val_file"),
            output_dir=train_cfg.get("output_dir", "checkpoints/saferag_lora"),
            max_seq_length=data_cfg.get("max_seq_length", 4096),
            max_samples=data_cfg.get("max_samples"),
            val_split_ratio=data_cfg.get("val_split_ratio", 0.1),
            chat_template=data_cfg.get("chat_template", True),
            num_epochs=train_cfg.get("num_epochs", 4),
            per_device_train_batch_size=train_cfg.get("per_device_train_batch_size", 4),
            per_device_eval_batch_size=train_cfg.get("per_device_eval_batch_size", 4),
            gradient_accumulation_steps=train_cfg.get("gradient_accumulation_steps", 4),
            learning_rate=train_cfg.get("learning_rate", 2.0e-4),
            lr_scheduler_type=train_cfg.get("lr_scheduler_type", "cosine"),
            warmup_ratio=train_cfg.get("warmup_ratio", 0.1),
            weight_decay=train_cfg.get("weight_decay", 0.01),
            max_grad_norm=train_cfg.get("max_grad_norm", 1.0),
            fp16=train_cfg.get("fp16", True),
            bf16=train_cfg.get("bf16", False),
            logging_steps=train_cfg.get("logging_steps", 10),
            eval_steps=train_cfg.get("eval_steps", 100),
            save_steps=train_cfg.get("save_steps", 200),
            save_total_limit=train_cfg.get("save_total_limit", 3),
            metric_for_best_model=train_cfg.get("metric_for_best_model", "eval_loss"),
            load_best_model_at_end=train_cfg.get("load_best_model_at_end", True),
            seed=train_cfg.get("seed", 42),
            dataloader_num_workers=train_cfg.get("dataloader_num_workers", 0),
        )


# ---------------------------------------------------------------------------
# Training callback for logging & early stopping
# ---------------------------------------------------------------------------

class SafeRAGCallback:
    """
    Callback that logs training progress, computes eval perplexity,
    and tracks best model.

    Usage:
        callback = SafeRAGCallback(tokenizer)
        # Pass to Trainer as a custom callback
    """

    def __init__(self, tokenizer=None, early_stopping_patience: int = 5):
        self.tokenizer = tokenizer
        self.early_stopping_patience = early_stopping_patience
        self.best_metric = float("inf")
        self.best_step = 0
        self.no_improvement_count = 0
        self.should_stop = False
        self.train_start_time: float | None = None

    def on_train_begin(self, total_steps: int):
        self.train_start_time = time.time()
        logger.info("Training started. Total steps: %d", total_steps)

    def on_log(self, logs: dict):
        """Log training metrics."""
        step = logs.get("step", 0)
        loss = logs.get("loss", float("nan"))
        lr = logs.get("learning_rate", 0)

        elapsed = time.time() - (self.train_start_time or time.time())
        ppl = math.exp(min(loss, 20.0)) if not math.isnan(loss) else float("nan")

        logger.info(
            "Step %d | Loss: %.4f | PPL: %.1f | LR: %.2e | Elapsed: %.0fs",
            step, loss, ppl, lr, elapsed,
        )

    def on_evaluate(self, logs: dict):
        """Check for improvement and early stopping."""
        eval_loss = logs.get("eval_loss", float("inf"))
        step = logs.get("step", 0)

        if eval_loss < self.best_metric:
            self.best_metric = eval_loss
            self.best_step = step
            self.no_improvement_count = 0
            logger.info("New best eval_loss: %.4f at step %d", eval_loss, step)
        else:
            self.no_improvement_count += 1
            if self.no_improvement_count >= self.early_stopping_patience:
                self.should_stop = True
                logger.warning(
                    "Early stopping triggered after %d steps without improvement",
                    self.no_improvement_count,
                )

    def on_train_end(self):
        elapsed = time.time() - (self.train_start_time or time.time())
        logger.info(
            "Training finished. Best eval_loss: %.4f at step %d. Total time: %.0fs",
            self.best_metric, self.best_step, elapsed,
        )


# ---------------------------------------------------------------------------
# Main Trainer
# ---------------------------------------------------------------------------

class SafeRAGTrainer:
    """
    End-to-end fine-tuning orchestrator for SafeRAG.

    Usage:
        # From YAML config:
        trainer = SafeRAGTrainer.from_yaml("configs/train_config.yaml")
        trainer.train()

        # Programmatic:
        trainer = SafeRAGTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            config=TrainingConfig(),
            lora_builder=LoRAConfigBuilder.preset("Qwen2"),
        )
        trainer.train()
        trainer.save("checkpoints/final")
    """

    def __init__(
        self,
        model=None,
        tokenizer=None,
        train_dataset=None,
        eval_dataset=None,
        config: TrainingConfig | None = None,
        lora_builder=None,
        model_loader=None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.config = config or TrainingConfig()
        self.lora_builder = lora_builder
        self.model_loader = model_loader

        self._trainer = None        # HuggingFace Trainer instance
        self._training_args = None
        self._callback = SafeRAGCallback(tokenizer)
        self._trained = False

    # ========================================================================
    # Factory
    # ========================================================================

    @classmethod
    def from_yaml(
        cls,
        train_config_path: str | Path = "configs/train_config.yaml",
        model_config_path: str | Path = "configs/model_config.yaml",
        mode_override: str | None = None,
    ) -> "SafeRAGTrainer":
        """
        Build a complete training pipeline from YAML config files.

        Args:
            train_config_path: Path to train_config.yaml.
            model_config_path: Path to model_config.yaml.
            mode_override: Override training mode (lora/qlora/full).

        Returns:
            Configured SafeRAGTrainer ready to call .train().
        """
        # Parse configs
        import yaml

        with open(train_config_path, "r", encoding="utf-8") as f:
            train_data = yaml.safe_load(f)

        train_cfg = TrainingConfig.from_yaml(train_config_path)

        # --- Load model ---
        from src.model.loader import ModelLoader, ModelConfig

        mode = mode_override or train_cfg.mode
        if mode_override:
            train_cfg.mode = mode_override
        model_cfg = ModelConfig.from_yaml(model_config_path)
        loader = ModelLoader(config=model_cfg)

        if mode == "qlora":
            # Load only tokenizer — model will be loaded with 4-bit later
            loader.config.base_path = model_cfg.base_path
            loader.load_tokenizer_only = True
            _, tokenizer = loader.load()
            model = None
            loader.load_tokenizer_only = False
        else:
            model, tokenizer = loader.load()

        # --- Build LoRA config ---
        from src.training.lora_config import LoRAConfigBuilder

        lora_builder = LoRAConfigBuilder.from_yaml(train_config_path)
        if mode == "qlora":
            lora_builder.config.use_qlora = True

        # --- Load datasets ---
        from src.training.dataset import FineTuneDataset, split_dataset

        system_prompt = ""
        chat_template_cfg = train_data.get("data", {}).get("chat_template", True)

        if train_cfg.val_file and Path(train_cfg.val_file).exists():
            train_ds = FineTuneDataset.from_qa_file(
                train_cfg.train_file,
                tokenizer=tokenizer,
                max_length=train_cfg.max_seq_length,
                system_prompt=system_prompt,
                use_chat_template=chat_template_cfg,
                max_samples=train_cfg.max_samples,
            )
            val_ds = FineTuneDataset.from_qa_file(
                train_cfg.val_file,
                tokenizer=tokenizer,
                max_length=train_cfg.max_seq_length,
                system_prompt=system_prompt,
                use_chat_template=chat_template_cfg,
            )
        else:
            full_ds = FineTuneDataset.from_qa_file(
                train_cfg.train_file,
                tokenizer=tokenizer,
                max_length=train_cfg.max_seq_length,
                system_prompt=system_prompt,
                use_chat_template=chat_template_cfg,
                max_samples=train_cfg.max_samples,
            )
            train_ds, val_ds = split_dataset(full_ds, val_ratio=train_cfg.val_split_ratio)

        return cls(
            model=model,
            tokenizer=tokenizer,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            config=train_cfg,
            lora_builder=lora_builder,
            model_loader=loader,
        )

    # ========================================================================
    # Training
    # ========================================================================

    def train(self) -> "SafeRAGTrainer":
        """
        Run the training loop.

        Returns self for chaining (e.g., trainer.train().save()).
        """
        if self._trained:
            logger.warning("Model already trained. Create a new trainer or call reset().")
            return self

        cfg = self.config

        # --- Prepare model with LoRA ---
        model = self.model
        if cfg.mode in ("lora", "qlora"):
            from peft import get_peft_model

            # Apply QLoRA quantization kwargs if needed
            if cfg.mode == "qlora":
                qlora_kwargs = self.lora_builder.build_qlora_kwargs() if self.lora_builder else {}
                if qlora_kwargs and self.model_loader:
                    # Re-load with QLoRA quantization
                    logger.info("Re-loading model with QLoRA quantization...")
                    import torch
                    from transformers import AutoModelForCausalLM

                    model_path = self.model_loader.config.base_path
                    model = AutoModelForCausalLM.from_pretrained(
                        model_path,
                        trust_remote_code=True,
                        torch_dtype=torch.float16,
                        device_map="auto",
                        **qlora_kwargs,
                    )

            # Apply LoRA
            lora_config = self.lora_builder.build(model) if self.lora_builder else None
            if lora_config is not None:
                logger.info("Applying LoRA to model...")
                model = get_peft_model(model, lora_config)
                model.print_trainable_parameters()

        # --- Build TrainingArguments ---
        from transformers import TrainingArguments

        output_dir = Path(cfg.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        training_args = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=cfg.num_epochs,
            per_device_train_batch_size=cfg.per_device_train_batch_size,
            per_device_eval_batch_size=cfg.per_device_eval_batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            learning_rate=cfg.learning_rate,
            lr_scheduler_type=cfg.lr_scheduler_type,
            warmup_ratio=cfg.warmup_ratio,
            weight_decay=cfg.weight_decay,
            max_grad_norm=cfg.max_grad_norm,
            logging_steps=cfg.logging_steps,
            eval_strategy="steps",
            eval_steps=cfg.eval_steps,
            save_steps=cfg.save_steps,
            save_total_limit=cfg.save_total_limit,
            metric_for_best_model=cfg.metric_for_best_model,
            load_best_model_at_end=cfg.load_best_model_at_end,
            fp16=cfg.fp16,
            bf16=cfg.bf16,
            dataloader_num_workers=cfg.dataloader_num_workers,
            seed=cfg.seed,
            report_to="none",   # disable wandb/tensorboard unless configured
            remove_unused_columns=False,
            # Resume if checkpoint exists
            resume_from_checkpoint=cfg.resume_from_checkpoint or (
                str(output_dir) if _has_checkpoint(output_dir) else None
            ),
        )

        self._training_args = training_args

        # --- Data collator ---
        from src.training.dataset import ChatDataCollator
        data_collator = ChatDataCollator(tokenizer=self.tokenizer)

        # --- Build Trainer ---
        from transformers import Trainer

        self._trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            data_collator=data_collator,
            processing_class=self.tokenizer,
            callbacks=[_HFCallbackAdapter(self._callback)],
        )

        # --- Train ---
        logger.info("Starting training: mode=%s, epochs=%d, train_samples=%d, val_samples=%d",
                      cfg.mode, cfg.num_epochs, len(self.train_dataset), len(self.eval_dataset))

        self._callback.on_train_begin(_estimate_total_steps(training_args, self.train_dataset))
        train_result = self._trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
        self._callback.on_train_end()

        # Save the final LoRA adapter
        if cfg.mode in ("lora", "qlora"):
            final_path = output_dir / "final_adapter"
            model.save_pretrained(str(final_path))
            logger.info("LoRA adapter saved to %s", final_path)

        # --- Post-training ---
        self.model = model
        self._trained = True

        # Log final metrics
        logger.info("Training complete. Final metrics: %s",
                      json.dumps(train_result.metrics, indent=2, default=str))

        return self

    # ========================================================================
    # Save / Load / Eval
    # ========================================================================

    def save(self, path: str | Path, save_model: bool = True):
        """Save the trained model / adapter and tokenizer."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        if save_model and self.model is not None:
            self.model.save_pretrained(str(path))
            logger.info("Model saved to %s", path)

        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(str(path))
            logger.info("Tokenizer saved to %s", path)

        # Save training config for reproducibility
        config_path = path / "train_config.json"
        config_dict = {k: v for k, v in self.config.__dict__.items()
                       if not k.startswith("_")}
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config_dict, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path, base_model_loader=None) -> "SafeRAGTrainer":
        """Load a trained model from checkpoint."""
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        path = Path(path)

        if base_model_loader is not None:
            model = base_model_loader.model
            tokenizer = base_model_loader.tokenizer
        else:
            # Attempt to load directly
            tokenizer = AutoTokenizer.from_pretrained(str(path), trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                str(path), trust_remote_code=True, device_map="auto"
            )

        # If it's a LoRA adapter, wrap with PeftModel
        adapter_config = path / "adapter_config.json"
        if adapter_config.exists():
            model = PeftModel.from_pretrained(model, str(path))

        return cls(model=model, tokenizer=tokenizer)

    def evaluate(self, eval_dataset=None) -> dict:
        """Run evaluation on the eval dataset."""
        if self._trainer is None:
            raise RuntimeError("Trainer not initialized. Call train() first.")

        ds = eval_dataset or self.eval_dataset
        if ds is None:
            raise ValueError("No eval dataset provided.")

        metrics = self._trainer.evaluate(eval_dataset=ds)
        ppl = math.exp(min(metrics.get("eval_loss", float("inf")), 20.0))
        metrics["eval_perplexity"] = ppl

        logger.info("Evaluation: loss=%.4f, perplexity=%.1f",
                      metrics.get("eval_loss", float("nan")), ppl)
        return metrics

    def reset(self):
        """Reset trained state for re-training."""
        self._trained = False
        self._trainer = None
        self._training_args = None
        self._callback = SafeRAGCallback(self.tokenizer)

    # ========================================================================
    # Properties
    # ========================================================================

    @property
    def is_trained(self) -> bool:
        return self._trained

    @property
    def trainer(self):
        """Access the underlying HuggingFace Trainer."""
        return self._trainer


# ---------------------------------------------------------------------------
# HuggingFace callback adapter
# ---------------------------------------------------------------------------

class _HFCallbackAdapter:
    """Adapts SafeRAGCallback to HuggingFace TrainerCallback interface."""

    def __init__(self, callback: SafeRAGCallback):
        self._callback = callback

    def __getattr__(self, name):
        """Return a no-op for any callback method we don't explicitly override."""
        if name == "_callback":
            raise AttributeError(name)
        return lambda *args, **kwargs: None

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            self._callback.on_log({
                "step": state.global_step,
                "loss": logs.get("loss", float("nan")),
                "learning_rate": logs.get("learning_rate", 0),
            })

    def on_evaluate(self, args, state, control, logs=None, **kwargs):
        if logs:
            self._callback.on_evaluate({
                "eval_loss": logs.get("eval_loss", float("inf")),
                "step": state.global_step,
            })
            if self._callback.should_stop:
                control.should_training_stop = True


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _has_checkpoint(output_dir: Path) -> bool:
    """Check if the output directory contains a valid checkpoint."""
    return (output_dir / "checkpoint-1").exists() or (output_dir / "trainer_state.json").exists()


def _estimate_total_steps(training_args, dataset) -> int:
    """Estimate total training steps for logging."""
    if dataset is None:
        return 0
    batch_size = (training_args.per_device_train_batch_size *
                  max(training_args.gradient_accumulation_steps, 1))
    steps_per_epoch = len(dataset) // batch_size
    return steps_per_epoch * int(training_args.num_train_epochs)
