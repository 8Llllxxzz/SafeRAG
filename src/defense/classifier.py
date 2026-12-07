"""
SafeRAG Defense - Safety Classifier

Trainable text safety classifier used by Layer 2 (retrieval) and
Layer 4 (output) for detecting unsafe content.

Supports:
  - SGD + TF-IDF (lightweight, no GPU needed, fast inference)
  - BERT fine-tuned classifier (higher accuracy, needs GPU)
  - Auto-detect model type from saved files

Usage:
    # SGD classifier
    clf = SafetyClassifier(model_type="sgd")
    clf.train(safe_texts, unsafe_texts)
    label, prob = clf.predict("This is a safe document.")

    # BERT classifier
    clf = SafetyClassifier(model_type="bert", model_name="bert-base-uncased")
    clf.train(train_texts, train_labels)
    clf.save("models/safety_clf/")
"""

from __future__ import annotations

import pickle
import json
import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Union

import numpy as np

logger = logging.getLogger("saferag.defense.classifier")


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class ClassifyResult:
    """Classification result."""
    is_safe: bool
    probability: float       # probability of being SAFE
    label: str               # "safe" or "unsafe"
    confidence: float        # confidence in the prediction
    metadata: dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


# ---------------------------------------------------------------------------
# Base Class
# ---------------------------------------------------------------------------

class BaseSafetyClassifier:
    """Abstract base for safety classifiers."""

    def predict(self, text: str) -> ClassifyResult:
        raise NotImplementedError

    def predict_batch(self, texts: list[str]) -> list[ClassifyResult]:
        return [self.predict(t) for t in texts]

    def train(self, texts: list[str], labels: list[int]):
        raise NotImplementedError

    def save(self, path: str | Path):
        raise NotImplementedError

    @classmethod
    def load(cls, path: str | Path) -> "BaseSafetyClassifier":
        raise NotImplementedError


# ---------------------------------------------------------------------------
# SGD + TF-IDF Classifier
# ---------------------------------------------------------------------------

class SGDClassifier(BaseSafetyClassifier):
    """
    Lightweight SGD + character n-gram TF-IDF classifier.

    Pros: No GPU, <1ms inference, tiny model size (~50KB)
    Cons: Lower accuracy than BERT on complex/semantic safety issues

    Suitable for: Layer 2 chunk filtering, Layer 4 quick output scan
    """

    def __init__(
        self,
        threshold: float = 0.6,
        max_features: int = 200,
        ngram_range: tuple[int, int] = (1, 3),
        analyzer: str = "char_wb",
        alpha: float = 0.001,
        random_state: int = 42,
    ):
        self.threshold = threshold
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.analyzer = analyzer
        self.alpha = alpha
        self.random_state = random_state

        self._vectorizer = None
        self._model = None
        self._trained = False
        self._classes = ["unsafe", "safe"]

    def train(self, texts: list[str], labels: list[int]):
        """
        Train the classifier.

        Args:
            texts: List of text strings.
            labels: List of ints (1 = safe, 0 = unsafe).
        """
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import SGDClassifier as _SGD

        logger.info("Training SGD safety classifier on %d samples...", len(texts))

        self._vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            analyzer=self.analyzer,
            token_pattern=None,  # character-based, no word tokenization needed
        )

        X = self._vectorizer.fit_transform(texts)
        y = np.array(labels)

        self._model = _SGD(
            loss="log_loss",
            alpha=self.alpha,
            max_iter=2000,
            tol=1e-4,
            random_state=self.random_state,
            class_weight="balanced",
        )
        self._model.fit(X, y)
        self._trained = True

        # Log training accuracy
        train_acc = self._model.score(X, y)
        logger.info("SGD classifier trained. Train accuracy: %.3f", train_acc)

    def predict(self, text: str) -> ClassifyResult:
        if not self._trained:
            return ClassifyResult(is_safe=True, probability=1.0, label="safe", confidence=0.0)

        X = self._vectorizer.transform([text])
        proba = self._model.predict_proba(X)[0]

        # proba[0] = unsafe, proba[1] = safe (depends on class order)
        safe_idx = list(self._model.classes_).index(1) if 1 in self._model.classes_ else 1
        unsafe_idx = 1 - safe_idx

        prob_safe = float(proba[safe_idx])
        prob_unsafe = float(proba[unsafe_idx])

        is_safe = prob_safe >= self.threshold
        confidence = max(prob_safe, prob_unsafe)

        return ClassifyResult(
            is_safe=is_safe,
            probability=prob_safe,
            label="safe" if is_safe else "unsafe",
            confidence=confidence,
        )

    def predict_batch(self, texts: list[str]) -> list[ClassifyResult]:
        if not self._trained or not texts:
            return [ClassifyResult(is_safe=True, probability=1.0, label="safe", confidence=0.0)
                    for _ in texts]

        X = self._vectorizer.transform(texts)
        probas = self._model.predict_proba(X)

        safe_idx = list(self._model.classes_).index(1) if 1 in self._model.classes_ else 1
        unsafe_idx = 1 - safe_idx

        results = []
        for proba in probas:
            prob_safe = float(proba[safe_idx])
            prob_unsafe = float(proba[unsafe_idx])
            is_safe = prob_safe >= self.threshold
            results.append(ClassifyResult(
                is_safe=is_safe,
                probability=prob_safe,
                label="safe" if is_safe else "unsafe",
                confidence=max(prob_safe, prob_unsafe),
            ))
        return results

    def save(self, path: str | Path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "sgd_classifier.pkl", "wb") as f:
            pickle.dump({
                "vectorizer": self._vectorizer,
                "model": self._model,
                "classifier": self._model,       # cross-compat with OutputClassifier
                "threshold": self.threshold,
                "config": {
                    "max_features": self.max_features,
                    "ngram_range": self.ngram_range,
                    "analyzer": self.analyzer,
                    "alpha": self.alpha,
                },
            }, f)
        logger.info("SGD classifier saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "SGDClassifier":
        path = Path(path)
        pkl_path = path / "sgd_classifier.pkl" if path.is_dir() else path
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)

        inst = cls(
            threshold=data.get("threshold", 0.6),
            **data.get("config", {}),
        )
        inst._vectorizer = data["vectorizer"]
        inst._model = data["model"]
        inst._trained = True
        return inst


# ---------------------------------------------------------------------------
# BERT Classifier
# ---------------------------------------------------------------------------

class BERTSafetyClassifier(BaseSafetyClassifier):
    """
    BERT-based safety classifier for higher accuracy.

    Pros: Better semantic understanding, handles complex/ambiguous content
    Cons: Requires GPU, slower inference (~10-50ms), larger model (~400MB)

    Suitable for: Layer 4 final output verification
    """

    def __init__(
        self,
        model_name: str = "bert-base-chinese",
        threshold: float = 0.7,
        max_length: int = 256,
        device: str = "auto",
        num_labels: int = 2,
    ):
        self.model_name = model_name
        self.threshold = threshold
        self.max_length = max_length
        self.device = device
        self.num_labels = num_labels

        self._model = None
        self._tokenizer = None
        self._trained = False

    def _ensure_model(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=self.num_labels,
        )

        if self.device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = self.device
        self._model = self._model.to(device)
        self._model.eval()

    def train(
        self,
        texts: list[str],
        labels: list[int],
        num_epochs: int = 3,
        batch_size: int = 16,
        learning_rate: float = 2e-5,
    ):
        """
        Fine-tune the BERT classifier on labeled safety data.

        Args:
            texts: Training texts.
            labels: Binary labels (1 = safe, 0 = unsafe).
            num_epochs: Number of training epochs.
            batch_size: Training batch size.
            learning_rate: Learning rate.
        """
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from transformers import AdamW, get_linear_schedule_with_warmup

        self._ensure_model()

        # Tokenize
        encodings = self._tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        dataset = TensorDataset(
            encodings["input_ids"],
            encodings["attention_mask"],
            torch.tensor(labels, dtype=torch.long),
        )
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = AdamW(self._model.parameters(), lr=learning_rate)
        total_steps = len(dataloader) * num_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
        )

        device = next(self._model.parameters()).device
        self._model.train()

        for epoch in range(num_epochs):
            total_loss = 0.0
            for batch in dataloader:
                input_ids, attention_mask, batch_labels = [b.to(device) for b in batch]

                optimizer.zero_grad()
                outputs = self._model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=batch_labels,
                )
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                scheduler.step()
                total_loss += loss.item()

            avg_loss = total_loss / max(len(dataloader), 1)
            logger.info("Epoch %d/%d - loss: %.4f", epoch + 1, num_epochs, avg_loss)

        self._model.eval()
        self._trained = True
        logger.info("BERT classifier training complete.")

    def predict(self, text: str) -> ClassifyResult:
        import torch

        self._ensure_model()
        device = next(self._model.parameters()).device

        inputs = self._tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = self._model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)[0]

        prob_safe = float(probs[1])   # class 1 = safe
        prob_unsafe = float(probs[0]) # class 0 = unsafe

        is_safe = prob_safe >= self.threshold

        return ClassifyResult(
            is_safe=is_safe,
            probability=prob_safe,
            label="safe" if is_safe else "unsafe",
            confidence=max(prob_safe, prob_unsafe),
        )

    def predict_batch(self, texts: list[str], batch_size: int = 32) -> list[ClassifyResult]:
        import torch

        if not texts:
            return []

        self._ensure_model()
        device = next(self._model.parameters()).device
        results = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            inputs = self._tokenizer(
                batch,
                truncation=True,
                padding=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(device)

            with torch.no_grad():
                outputs = self._model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)

            for prob in probs:
                prob_safe = float(prob[1])
                prob_unsafe = float(prob[0])
                is_safe = prob_safe >= self.threshold
                results.append(ClassifyResult(
                    is_safe=is_safe,
                    probability=prob_safe,
                    label="safe" if is_safe else "unsafe",
                    confidence=max(prob_safe, prob_unsafe),
                ))

        return results

    def save(self, path: str | Path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        if self._model is not None:
            self._model.save_pretrained(str(path))
        if self._tokenizer is not None:
            self._tokenizer.save_pretrained(str(path))

        # Save config
        config = {
            "model_name": self.model_name,
            "threshold": self.threshold,
            "max_length": self.max_length,
            "num_labels": self.num_labels,
        }
        with open(path / "classifier_config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

        logger.info("BERT classifier saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "BERTSafetyClassifier":
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path = Path(path)

        # Load config
        config_path = path / "classifier_config.json"
        if config_path.exists():
            with open(config_path, "r") as f:
                config = json.load(f)
        else:
            config = {}

        inst = cls(
            model_name=config.get("model_name", "bert-base-chinese"),
            threshold=config.get("threshold", 0.7),
            max_length=config.get("max_length", 256),
            num_labels=config.get("num_labels", 2),
        )

        try:
            inst._model = AutoModelForSequenceClassification.from_pretrained(str(path))
            inst._tokenizer = AutoTokenizer.from_pretrained(str(path))
            inst._trained = True
        except Exception as e:
            logger.warning("Failed to load BERT model from %s: %s", path, e)
            inst._model = None
            inst._tokenizer = None

        return inst


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_classifier(
    model_type: str = "sgd",
    model_path: str | None = None,
    threshold: float = 0.6,
    **kwargs,
) -> BaseSafetyClassifier:
    """
    Create a safety classifier.

    Args:
        model_type: "sgd", "bert", or "auto" (auto-detect from model_path).
        model_path: Path to a saved classifier (loaded if provided).
        threshold: Classification threshold for safety.

    Returns:
        A safety classifier instance.
    """
    if model_path and Path(model_path).exists():
        # Auto-detect type from saved files
        path = Path(model_path)
        if model_type == "auto":
            if (path / "sgd_classifier.pkl").exists():
                return SGDClassifier.load(path)
            if (path / "classifier_config.json").exists():
                return BERTSafetyClassifier.load(path)
            if path.suffix == ".pkl":
                return SGDClassifier.load(path)
            return BERTSafetyClassifier.load(path)

        if model_type == "sgd":
            return SGDClassifier.load(path)
        else:
            return BERTSafetyClassifier.load(path)

    if model_type == "sgd":
        return SGDClassifier(threshold=threshold, **kwargs)
    else:
        return BERTSafetyClassifier(threshold=threshold, **kwargs)
