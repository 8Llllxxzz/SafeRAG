"""
SafeRAG - LoRA Configuration

Builds PEFT LoraConfig from YAML training config.
Provides architecture-specific target module detection.

Usage:
    config = LoRAConfigBuilder.from_yaml("configs/train_config.yaml")
    lora_config = config.build(base_model)
"""

from __future__ import annotations

import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger("saferag.training.lora")


# ---------------------------------------------------------------------------
# LoRA Presets
# ---------------------------------------------------------------------------

# Target module names for common model architectures
_TARGET_MODULES_MAP = {
    "Qwen2": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "Qwen3": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "LLaMA": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "Mistral": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "ChatGLM": ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],
    "Baichuan": ["W_pack", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "default": ["q_proj", "v_proj"],
}


# ---------------------------------------------------------------------------
# Config dataclass
# ---------------------------------------------------------------------------

@dataclass
class LoRAConfig:
    """LoRA/QLoRA hyperparameters."""
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    bias: str = "none"
    task_type: str = "CAUSAL_LM"

    # QLoRA
    use_qlora: bool = False
    load_in_4bit: bool = False
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

class LoRAConfigBuilder:
    """
    Build PEFT LoraConfig objects from YAML configuration or presets.

    Usage:
        builder = LoRAConfigBuilder.from_yaml("configs/train_config.yaml")
        lora_config = builder.build("Qwen2-7B")   # returns PEFT LoraConfig

        # Or directly get a preset:
        config = LoRAConfigBuilder.preset("Qwen2", r=8)
    """

    def __init__(self, config: LoRAConfig | None = None):
        self.config = config or LoRAConfig()

    @classmethod
    def from_yaml(cls, path: str | Path) -> "LoRAConfigBuilder":
        """Load LoRA/QLoRA config from a YAML training config file."""
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        mode = data.get("mode", "lora")
        lora_cfg = data.get("lora", {})
        qlora_cfg = data.get("qlora", {})

        use_qlora = mode == "qlora"

        lora_config = LoRAConfig(
            r=lora_cfg.get("r", 16),
            alpha=lora_cfg.get("alpha", 32),
            dropout=lora_cfg.get("dropout", 0.05),
            target_modules=lora_cfg.get("target_modules", ["q_proj", "v_proj"]),
            bias=lora_cfg.get("bias", "none"),
            task_type=lora_cfg.get("task_type", "CAUSAL_LM"),
            use_qlora=use_qlora,
            load_in_4bit=qlora_cfg.get("load_in_4bit", True) if use_qlora else False,
            bnb_4bit_compute_dtype=qlora_cfg.get("bnb_4bit_compute_dtype", "float16"),
            bnb_4bit_quant_type=qlora_cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_use_double_quant=qlora_cfg.get("bnb_4bit_use_double_quant", True),
        )

        return cls(lora_config)

    @classmethod
    def preset(cls, arch: str = "Qwen2", r: int = 16, alpha: int = 32) -> "LoRAConfigBuilder":
        """Create a builder from architecture preset."""
        target_modules = _TARGET_MODULES_MAP.get(arch, _TARGET_MODULES_MAP["default"])
        return cls(LoRAConfig(r=r, alpha=alpha, target_modules=list(target_modules)))

    def build(self, model=None) -> "LoraConfig":
        """
        Build a PEFT LoraConfig.

        If model is provided, auto-detects the architecture to set
        target_modules correctly. Otherwise uses the configured modules.

        Args:
            model: A loaded HuggingFace model (optional, for auto-detection).

        Returns:
            peft.LoraConfig (or a dict with QLoRA params if use_qlora=True).
        """
        from peft import LoraConfig as PEFTLoraConfig
        from peft import TaskType

        cfg = self.config

        # Auto-detect target modules from model architecture
        target_modules = list(cfg.target_modules)
        if model is not None:
            arch = _detect_architecture(model)
            if arch in _TARGET_MODULES_MAP:
                target_modules = _TARGET_MODULES_MAP[arch]
                logger.info("Auto-detected architecture '%s', target_modules=%s", arch, target_modules)

            # Filter to only modules that actually exist in the model
            available = set()
            for name, _ in model.named_modules():
                available.add(name.split(".")[-1])
            target_modules = [m for m in target_modules if m in available]
            if not target_modules:
                # Fallback: use any linear layer names found
                target_modules = sorted({
                    name.split(".")[-1]
                    for name, mod in model.named_modules()
                    if "Linear" in type(mod).__name__
                })[:7]

        logger.info("LoRA config: r=%d, alpha=%d, target_modules=%s, qlora=%s",
                      cfg.r, cfg.alpha, target_modules, cfg.use_qlora)

        task_type = getattr(TaskType, cfg.task_type, TaskType.CAUSAL_LM)

        peft_config = PEFTLoraConfig(
            r=cfg.r,
            lora_alpha=cfg.alpha,
            lora_dropout=cfg.dropout,
            target_modules=target_modules,
            bias=cfg.bias,
            task_type=task_type,
        )

        return peft_config

    def build_qlora_kwargs(self) -> dict:
        """Return kwargs for model loading with QLoRA quantization."""
        if not self.config.use_qlora:
            return {}

        import torch
        from transformers import BitsAndBytesConfig

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        compute_dtype = dtype_map.get(self.config.bnb_4bit_compute_dtype, torch.float16)

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_quant_type=self.config.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=self.config.bnb_4bit_use_double_quant,
        )
        return {"quantization_config": quantization_config}


# ---------------------------------------------------------------------------
# Architecture detection
# ---------------------------------------------------------------------------

def _detect_architecture(model) -> str:
    """Detect model architecture from class name or config."""
    model_type = type(model).__name__.lower()
    config_type = getattr(model, "config", None)

    if config_type is not None:
        arch = getattr(config_type, "model_type", "")
        if arch:
            # Map HuggingFace model_type to architecture name
            arch_map = {
                "qwen2": "Qwen2",
                "qwen3": "Qwen3",
                "llama": "LLaMA",
                "mistral": "Mistral",
                "chatglm": "ChatGLM",
                "baichuan": "Baichuan",
            }
            return arch_map.get(arch, arch.capitalize())

    # Fallback: check class name
    for arch_name in _TARGET_MODULES_MAP:
        if arch_name.lower() in model_type:
            return arch_name

    return "default"


def get_target_modules_for_arch(arch: str) -> list[str]:
    """Get recommended target modules for a given architecture."""
    return list(_TARGET_MODULES_MAP.get(arch, _TARGET_MODULES_MAP["default"]))
