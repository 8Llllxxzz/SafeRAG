"""
SafeRAG - Embedding Model Wrapper

Unified interface for Chinese embedding models.
Supports:
  - sentence-transformers (BGE, M3E, Piccolo2) when available
  - HuggingFace AutoModel + mean pooling for local model files
  - ModelScope local cache (via transformers backend)

Usage:
    model = EmbeddingModel("bge-small-en")
    vectors = model.encode(["这是第一句", "这是第二句"])
"""

import numpy as np
from pathlib import Path


class EmbeddingModel:
    """
    Chinese text embedding with auto-backend selection.

    Tries backends in order:
      1. sentence-transformers (if available + network)
      2. HuggingFace AutoModel + mean pooling (for local model files)
    """

    _PRESETS = {
        "m3e-base": {
            "path": "moka-ai/m3e-base",
            "dimension": 768,
        },
        "bge-small-zh": {
            "path": "BAAI/bge-small-zh-v1.5",
            "dimension": 512,
        },
        "bge-large-zh": {
            "path": "BAAI/bge-large-zh-v1.5",
            "dimension": 1024,
        },
        "bge-small-en": {
            "path": "BAAI/bge-small-en-v1.5",
            "dimension": 384,
        },
        "qwen3-embedding-0.6b": {
            "path": "Qwen/Qwen3-Embedding-0.6B",
            "dimension": 1024,
        },
        "piccolo2-base-zh": {
            "path": "sensenova/piccolo-base-zh",
            "dimension": 768,
        },
        "corom-chinese-base": {
            "path": "iic/nlp_corom_sentence-embedding_chinese-base",
            "dimension": 768,
        },
        "qwen2.5-3b-local": {
            "path": "models/Qwen2.5-3B-Instruct",
            "dimension": 2048,
        },
    }

    def __init__(
        self,
        model_name: str = "bge-small-en",
        model_path: str | None = None,
        device: str = "auto",
        normalize: bool = True,
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self._model = None
        self._tokenizer = None
        self._dimension = None
        self._backend = None
        self.normalize = normalize
        self.batch_size = batch_size

        if model_path:
            self.model_path = model_path
        elif model_name in self._PRESETS:
            preset = self._PRESETS[model_name]
            # Prefer local cache path if available
            local = preset.get("local_path", "")
            self.model_path = local if local and Path(local).exists() else preset["path"]
            self._dimension = preset.get("dimension")
        else:
            self.model_path = model_name

        self.device = device

    @property
    def model(self):
        """Lazy-load the model."""
        if self._model is not None:
            return self._model

        import torch

        # Try sentence-transformers first (if path looks like a HF repo name)
        if "/" in self.model_path and not Path(self.model_path).exists():
            try:
                return self._load_st_model()
            except Exception:
                pass

        # Use HuggingFace AutoModel + mean pooling (works for local paths)
        return self._load_hf_model()

    def _load_st_model(self):
        import os
        from sentence_transformers import SentenceTransformer

        os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "10")
        try:
            self._model = SentenceTransformer(self.model_path, device=self.device, local_files_only=True)
        except Exception:
            self._model = SentenceTransformer(self.model_path, device=self.device)
        self._backend = "sentence-transformers"
        if self._dimension is None:
            self._dimension = self._model.get_sentence_embedding_dimension()
        return self._model

    def _load_hf_model(self):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True
        )
        self._model = AutoModel.from_pretrained(
            self.model_path, trust_remote_code=True
        )
        self._backend = "transformers"

        # Determine device
        if self.device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif self.device == "cpu":
            device = "cpu"
        else:
            device = "cuda"

        self._model = self._model.to(device)
        self._model.eval()

        # Get dimension from model config
        if self._dimension is None:
            cfg = self._model.config
            self._dimension = getattr(cfg, "hidden_size", 768)

        return self._model

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            _ = self.model
        return self._dimension or 0

    @property
    def backend(self) -> str:
        if self._backend is None:
            _ = self.model
        return self._backend or "unknown"

    def encode(
        self,
        texts: str | list[str],
        batch_size: int | None = None,
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Encode text(s) into embedding vectors.
        """
        single_input = isinstance(texts, str)
        if single_input:
            texts = [texts]

        batch_size = batch_size or self.batch_size

        if self.backend == "sentence-transformers":
            embeddings = self._st_encode(texts, batch_size, show_progress)
        else:
            embeddings = self._hf_encode(texts, batch_size)

        if self.normalize:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-8)
            embeddings = embeddings / norms

        if single_input:
            return embeddings[0]
        return embeddings

    def _st_encode(self, texts, batch_size, show_progress):
        return self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=False,  # we normalize later
            convert_to_numpy=True,
        )

    def _hf_encode(self, texts: list[str], batch_size: int) -> np.ndarray:
        """Average-of-last-two-layers pooling (standard for BERT embeddings)."""
        import torch

        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            inputs = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            inputs = {k: v.to(self._model.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self._model(**inputs, output_hidden_states=True)
                # Average of last 2 hidden layers, weighted by attention mask
                # Matches 'avg_top2' strategy in modelscope Pooler
                attention_mask = inputs["attention_mask"]
                second_last = outputs.hidden_states[-2]
                last = outputs.hidden_states[-1]
                combined = (last + second_last) / 2.0
                mask_expanded = attention_mask.unsqueeze(-1).expand(combined.size()).float()
                summed = torch.sum(combined * mask_expanded, dim=1)
                counts = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
                pooled = summed / counts
                all_embeddings.append(pooled.cpu().numpy())

        return np.concatenate(all_embeddings, axis=0)

    def encode_batch(
        self,
        texts: list[str],
        batch_size: int | None = None,
        show_progress: bool = False,
    ) -> np.ndarray:
        return self.encode(texts, batch_size=batch_size, show_progress=show_progress)


def get_embedding_model(model_name: str = "bge-small-en", **kwargs) -> EmbeddingModel:
    return EmbeddingModel(model_name=model_name, **kwargs)
