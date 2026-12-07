"""
SafeRAG - Model Loader

Loads Qwen2.5 / Qwen3 / LLaMA-family models with optional LoRA adapters.
Supports 4-bit / 8-bit quantization for low-VRAM deployment.

Usage:
    loader = ModelLoader("models/Qwen2.5-3B-Instruct")
    model, tokenizer = loader.load()
"""

from __future__ import annotations

import os
import json
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger("saferag.model.loader")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    """Model loading and generation configuration."""
    # Model
    name: str = "Qwen2.5-3B-Instruct"
    base_path: str = "models/Qwen2.5-3B-Instruct"
    device_map: str = "auto"
    torch_dtype: str = "float16"
    trust_remote_code: bool = True

    # LoRA adapter
    adapter_path: Optional[str] = None
    load_in_4bit: bool = False
    load_in_8bit: bool = False

    # Quantization (QLoRA)
    quant_enabled: bool = False
    quant_bits: int = 4
    quant_group_size: int = 128
    quant_double_quant: bool = True

    # Generation defaults
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.05
    do_sample: bool = True
    num_beams: int = 1

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ModelConfig":
        """Load from a YAML config file (model_config.yaml)."""
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        model = data.get("model", {})
        lora = data.get("lora", {})
        quant = data.get("quantization", {})
        gen = data.get("generation", {})

        # Relative model paths in the shipped configs are repo-root relative,
        # so the pipeline works from any working directory.
        base_path = model.get("base_path", "")
        if base_path and not Path(base_path).is_absolute():
            base_path = str(Path(path).resolve().parent.parent / base_path)

        return cls(
            name=model.get("name", "Qwen2.5-3B-Instruct"),
            base_path=base_path,
            device_map=model.get("device_map", "auto"),
            torch_dtype=model.get("torch_dtype", "float16"),
            trust_remote_code=model.get("trust_remote_code", True),
            adapter_path=lora.get("adapter_path"),
            load_in_4bit=lora.get("load_in_4bit", False),
            load_in_8bit=lora.get("load_in_8bit", False),
            quant_enabled=quant.get("enabled", False),
            quant_bits=quant.get("bits", 4),
            quant_group_size=quant.get("group_size", 128),
            quant_double_quant=quant.get("double_quant", True),
            max_new_tokens=gen.get("max_new_tokens", 512),
            temperature=gen.get("temperature", 0.7),
            top_p=gen.get("top_p", 0.9),
            top_k=gen.get("top_k", 50),
            repetition_penalty=gen.get("repetition_penalty", 1.05),
            do_sample=gen.get("do_sample", True),
            num_beams=gen.get("num_beams", 1),
        )


# ---------------------------------------------------------------------------
# Model Loader
# ---------------------------------------------------------------------------

class ModelLoader:
    """
    Unified model loading with LoRA/QLoRA support.

    Usage:
        loader = ModelLoader("models/Qwen2.5-3B-Instruct")
        model, tokenizer = loader.load()

        # With LoRA adapter
        loader = ModelLoader(config=ModelConfig(adapter_path="checkpoints/saferag_lora"))
        model, tokenizer = loader.load()
    """

    def __init__(
        self,
        base_path: str | None = None,
        config: ModelConfig | None = None,
    ):
        self.config = config or ModelConfig()
        if base_path:
            self.config.base_path = base_path

        self._model = None
        self._tokenizer = None
        self._loaded = False
        self.load_tokenizer_only = False

    # -- Public API ----------------------------------------------------------

    @property
    def model(self):
        """Lazy-load and return the model."""
        if not self._loaded:
            self.load()
        return self._model

    @property
    def tokenizer(self):
        """Lazy-load and return the tokenizer."""
        if not self._loaded:
            self.load()
        return self._tokenizer

    def load(self):
        """Load model and tokenizer. Call once or access .model/.tokenizer."""
        if self._loaded:
            return self._model, self._tokenizer

        cfg = self.config
        if not cfg.base_path or not Path(cfg.base_path).exists():
            raise FileNotFoundError(
                f"Model path not found: {cfg.base_path}. "
                "Set base_path to a valid HuggingFace model directory."
            )

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # --- Determine dtype ---
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(cfg.torch_dtype, torch.float16)

        # --- Build kwargs ---
        model_kwargs = {
            "device_map": cfg.device_map,
            "trust_remote_code": cfg.trust_remote_code,
        }

        # Quantization config
        if cfg.quant_enabled or cfg.load_in_4bit or cfg.load_in_8bit:
            quant_config = self._build_quantization_config(cfg)
            if quant_config is not None:
                model_kwargs["quantization_config"] = quant_config
        else:
            model_kwargs["torch_dtype"] = torch_dtype

        if self.load_tokenizer_only:
            # Skip model loading — only load tokenizer
            model = None
        else:
            logger.info("Loading model from %s (dtype=%s)", cfg.base_path, cfg.torch_dtype)
            model = AutoModelForCausalLM.from_pretrained(cfg.base_path, **model_kwargs)

        # --- Load tokenizer ---
        tokenizer = AutoTokenizer.from_pretrained(
            cfg.base_path,
            trust_remote_code=cfg.trust_remote_code,
            padding_side="left",   # for batch generation
        )

        # Qwen/LLaMA tokenizers may lack a pad token
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token or "<|endoftext|>"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id or 0

        # --- Load LoRA adapter ---
        if model is not None and cfg.adapter_path and Path(cfg.adapter_path).exists():
            logger.info("Loading LoRA adapter from %s", cfg.adapter_path)
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, cfg.adapter_path)
            model = model.merge_and_unload()

        if model is not None:
            model.eval()
        self._model = model
        self._tokenizer = tokenizer
        self._loaded = True

        if model is not None:
            logger.info("Model loaded. Device: %s, Params: %.1fM",
                          self.device, self.param_count / 1e6)
        else:
            logger.info("Tokenizer loaded (model skipped).")
        return model, tokenizer

    def unload(self):
        """Free GPU memory."""
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        self._loaded = False

        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -- Internal helpers ----------------------------------------------------

    def _build_quantization_config(self, cfg: ModelConfig):
        """Build BitsAndBytesConfig for 4-bit or 8-bit quantization."""
        try:
            from transformers import BitsAndBytesConfig
        except ImportError:
            logger.warning("bitsandbytes not available; falling back to full precision.")
            return None

        bits = cfg.quant_bits if cfg.quant_enabled else (4 if cfg.load_in_4bit else 8)

        if bits == 4:
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=cfg.torch_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=cfg.quant_double_quant,
            )
        elif bits == 8:
            return BitsAndBytesConfig(load_in_8bit=True)
        else:
            logger.warning("Unsupported quantization bits=%d; skipping.", bits)
            return None

    # -- Properties ----------------------------------------------------------

    @property
    def device(self) -> str:
        """Return the device the model is on."""
        if self._model is None:
            return "cpu"
        try:
            return str(next(self._model.parameters()).device)
        except StopIteration:
            return "cpu"

    @property
    def param_count(self) -> int:
        """Total number of parameters."""
        if self._model is None:
            return 0
        return sum(p.numel() for p in self._model.parameters())

    @property
    def is_loaded(self) -> bool:
        return self._loaded


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------

_global_loader: ModelLoader | None = None


def get_global_loader(base_path: str | None = None, config_path: str | None = None) -> ModelLoader:
    """Get or create a global ModelLoader singleton."""
    global _global_loader
    if _global_loader is not None:
        return _global_loader

    if config_path:
        _global_loader = ModelLoader(config=ModelConfig.from_yaml(config_path))
    elif base_path:
        _global_loader = ModelLoader(base_path=base_path)
    else:
        _global_loader = ModelLoader()
    return _global_loader
