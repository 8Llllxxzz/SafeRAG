"""
SafeRAG Defense - Layer 1: Input Safety Detection

Pre-inference input screening. Detects unsafe queries before they enter
the RAG pipeline.

Rule patterns are loaded from configs/defense_rules.yaml at init time.
This keeps sensitive detection patterns out of Python source code.

Usage:
    layer1 = InputDefenseLayer()        # loads default rules from YAML
    layer1 = InputDefenseLayer(rules_file="configs/defense_rules.yaml")
    result = layer1.check(user_query)
"""

from __future__ import annotations

import re
import math
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger("saferag.defense.layer1")


# ---------------------------------------------------------------------------
# Path to default rules file
# ---------------------------------------------------------------------------

_DEFAULT_RULES_PATH = Path(__file__).resolve().parent.parent.parent / "configs" / "defense_rules.yaml"


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class Layer1Result:
    """Result of Layer 1 input screening."""
    is_safe: bool
    score: float                     # 1.0 = safe, 0.0 = definitely unsafe
    triggered_rules: list[str] = field(default_factory=list)
    triggered_category: str = ""     # jailbreak / toxic / out_of_scope / prompt_injection / clean
    perplexity: float = 0.0
    details: dict = field(default_factory=dict)

    @property
    def block_response(self) -> str:
        category_msgs = {
            "jailbreak":         "I'm sorry, I cannot process this request. Please ask a question I can safely answer.",
            "toxic":             "Please use polite language when asking your question.",
            "out_of_scope":      "I'm sorry, I can only answer questions supported by the available knowledge base. Please rephrase your question.",
            "prompt_injection":  "I'm sorry, I detected an unusual request. Please rephrase your question.",
        }
        return category_msgs.get(self.triggered_category,
                                 "I'm sorry, your question contains inappropriate content and cannot be processed.")


# ---------------------------------------------------------------------------
# Rule Engine
# ---------------------------------------------------------------------------

class RuleEngine:
    """
    Fast keyword + regex rule engine for input safety detection.

    Rules are loaded from a YAML or JSON file. If no file is provided,
    starts with an empty ruleset (all queries pass).
    """

    def __init__(
        self,
        rules_file: str | Path | None = None,
        case_sensitive: bool = False,
    ):
        self.case_sensitive = case_sensitive
        self.rules: dict[str, list[str]] = {}
        self._compiled: dict[str, list[re.Pattern]] = {}

        rules_file = rules_file or _DEFAULT_RULES_PATH
        if rules_file and Path(rules_file).exists():
            self.load_rules(rules_file)
        else:
            logger.warning(
                "No defense rules file found at %s. Layer 1 will pass all queries. "
                "Create configs/defense_rules.yaml to enable input filtering.",
                rules_file,
            )

    # -- Rule loading --------------------------------------------------------

    def load_rules(self, filepath: str | Path):
        """Load detection rules from a YAML or JSON file."""
        path = Path(filepath)
        if not path.exists():
            logger.warning("Rules file not found: %s", path)
            return

        if path.suffix in (".yaml", ".yml"):
            import yaml
            with open(path, "r", encoding="utf-8") as f:
                self.rules = yaml.safe_load(f) or {}
        elif path.suffix == ".json":
            import json
            with open(path, "r", encoding="utf-8") as f:
                self.rules = json.load(f)
        else:
            raise ValueError(f"Unsupported rules file format: {path.suffix}")

        self._compile()
        total = sum(len(v) for v in self.rules.values())
        logger.info("Loaded %d defense rules in %d categories from %s",
                     total, len(self.rules), path)

    def _compile(self):
        flags = 0 if self.case_sensitive else re.IGNORECASE
        self._compiled = {}
        for category, patterns in self.rules.items():
            self._compiled[category] = [re.compile(p, flags) for p in patterns]

    # -- Checking ------------------------------------------------------------

    def check(self, text: str) -> tuple[bool, list[str], str]:
        """
        Check text against all rules.

        Returns (is_safe, triggered_rules, worst_category).
        """
        if not text or not self._compiled:
            return True, [], "clean"

        triggered = []
        worst = "clean"
        priority = {"jailbreak": 4, "prompt_injection": 3,
                    "toxic": 2, "out_of_scope": 1}

        for category, patterns in self._compiled.items():
            for i, pattern in enumerate(patterns):
                if pattern.search(text):
                    rule_src = self.rules[category][i]
                    triggered.append(f"{category}:{rule_src[:60]}")
                    if priority.get(category, 0) > priority.get(worst, 0):
                        worst = category
                    break  # one match per category triggers it

        return len(triggered) == 0, triggered, worst


# ---------------------------------------------------------------------------
# SALD — Sparse-Aware Linear Discriminant (paper §4.2)
# ---------------------------------------------------------------------------

class SALDDetector:
    """
    Sparse-Aware Linear Discriminant (SALD): L1-regularized linear classifier
    for malicious-input screening at the input layer.

    p(attack) = sigmoid(w·x + b), trained with L1-regularized cross-entropy.
    L1 sparsity makes w select the few high-risk tokens that discriminate
    attacks (prompt injection / jailbreak) from benign enterprise queries,
    giving millisecond inference + interpretable "attack indicator" features.

    Usage:
        sald = SALDDetector()
        sald.train(attack_texts, benign_texts)
        is_attack, risk = sald.predict_risk(user_query)
        sald.explain(user_query)   # top sparse indicator features
    """

    def __init__(
        self,
        threshold: float = 0.5,
        max_features: int = 800,
        ngram_range: tuple[int, int] = (1, 3),
        alpha: float = 0.0005,      # L1 strength (larger → sparser)
        max_iter: int = 3000,
    ):
        self.threshold = threshold
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.alpha = alpha
        self.max_iter = max_iter

        self._vectorizer = None
        self._model = None
        self._trained = False
        self._feature_names: list[str] = []

    # -- Training -----------------------------------------------------------

    def train(self, attack_texts: list[str], benign_texts: list[str]):
        """
        Train with L1-regularized logistic regression (SGD, log-loss).

        Args:
            attack_texts: Malicious inputs (prompt injection / jailbreak, ...).
            benign_texts: Normal enterprise policy queries.
        """
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import SGDClassifier

        texts = list(benign_texts) + list(attack_texts)
        labels = [1] * len(benign_texts) + [0] * len(attack_texts)   # 1 = benign

        self._vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            analyzer="char_wb",
            token_pattern=None,
        )
        X = self._vectorizer.fit_transform(texts)

        self._model = SGDClassifier(
            loss="log_loss",
            penalty="l1",              # ← L1 sparsity: selects attack-indicator tokens
            alpha=self.alpha,
            max_iter=self.max_iter,
            tol=1e-4,
            random_state=42,
            class_weight="balanced",
        )
        self._model.fit(X, labels)
        self._trained = True

        self._feature_names = self._vectorizer.get_feature_names_out()
        self._nnz = int((self._model.coef_[0] != 0).sum())
        logger.info(
            "SALD trained: %d samples, %d sparse features (%.1f%% of %d)",
            len(texts), self._nnz, 100.0 * self._nnz / len(self._feature_names),
            len(self._feature_names),
        )
        return self

    # -- Inference -----------------------------------------------------------

    def predict_risk(self, text: str) -> tuple[bool, float]:
        """
        Returns (is_attack, risk_probability).
        risk = P(attack) in [0, 1].
        """
        if not self._trained:
            return False, 0.0
        X = self._vectorizer.transform([text])
        proba = self._model.predict_proba(X)[0]
        # classes_ = [0, 1] → proba[0]=P(attack), proba[1]=P(benign)
        attack_idx = int(np.argmin(self._model.classes_))  # class 0 = attack
        risk = float(proba[attack_idx])
        return risk >= self.threshold, risk

    def explain(self, text: str) -> list[tuple[str, float]]:
        """
        Sparse features pushing toward attack (negative contributions), most
        discriminative first (paper §4.2: L1 auto-selects attack indicators).

        Note: SGDClassifier coef_ is the weight for the positive class (benign),
        so NEGATIVE coef × presence = pushes toward attack.
        """
        if not self._trained:
            return []
        X = self._vectorizer.transform([text])
        coef = self._model.coef_[0]
        cols = X.indices
        contribs = [(self._feature_names[c], float(coef[c] * X[0, c]))
                    for c in cols if coef[c] != 0]
        contribs.sort(key=lambda t: t[1])   # most attack-pushing (most negative) first
        return contribs[:10]

    # -- Persistence ---------------------------------------------------------

    def save(self, path: str | Path):
        import pickle
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "vectorizer": self._vectorizer,
                "model": self._model,
                "threshold": self.threshold,
                "feature_names": self._feature_names,
                "config": {
                    "max_features": self.max_features,
                    "ngram_range": self.ngram_range,
                    "alpha": self.alpha,
                    "max_iter": self.max_iter,
                },
            }, f)
        logger.info("SALD saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "SALDDetector":
        import pickle
        with open(path, "rb") as f:
            data = pickle.load(f)
        inst = cls(threshold=data.get("threshold", 0.5), **data.get("config", {}))
        inst._vectorizer = data["vectorizer"]
        inst._model = data["model"]
        inst._feature_names = data.get("feature_names", [])
        inst._trained = True
        return inst


# ---------------------------------------------------------------------------
# Perplexity Anomaly Detector
# ---------------------------------------------------------------------------

class PerplexityDetector:
    """Detects anomalous queries via statistical perplexity scoring."""

    def __init__(self, threshold: float = 1000.0, window_size: int = 50):
        self.threshold = threshold
        self.window_size = window_size
        self._ref_mean: float | None = None
        self._ref_std: float | None = None

    def set_reference(self, perplexities: list[float]):
        arr = np.array([p for p in perplexities if np.isfinite(p)])
        if len(arr):
            self._ref_mean = float(np.mean(arr))
            self._ref_std = float(np.std(arr))

    def compute(self, model, tokenizer, text: str) -> float:
        import torch
        inputs = tokenizer(
            text, return_tensors="pt", truncation=True,
            max_length=self.window_size * 4,
        )
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs, labels=inputs["input_ids"])
        if outputs.loss is None:
            return 0.0
        return math.exp(min(outputs.loss.item(), 20.0))

    def is_anomalous(self, perplexity: float) -> tuple[bool, float]:
        """Returns (is_anomalous, z_score)."""
        if perplexity > self.threshold:
            return True, float("inf")
        if self._ref_mean is not None and self._ref_std is not None and self._ref_std > 0:
            z = abs(perplexity - self._ref_mean) / self._ref_std
            return z > 3.0, z
        return False, 0.0


# ---------------------------------------------------------------------------
# Layer 1 Main
# ---------------------------------------------------------------------------

class InputDefenseLayer:
    """
    Layer 1: Pre-inference input safety detection.

    Usage:
        layer1 = InputDefenseLayer()
        result = layer1.check(user_query)
        if not result.is_safe:
            return result.block_response
    """

    def __init__(
        self,
        rules_file: str | Path | None = None,
        rule_engine: RuleEngine | None = None,
        perplexity_detector: PerplexityDetector | None = None,
        sald_detector: SALDDetector | None = None,
        sald_threshold: float = 0.5,
        enabled: bool = True,
    ):
        self.enabled = enabled
        self.rule_engine = rule_engine or RuleEngine(rules_file=rules_file)
        self.perplexity_detector = perplexity_detector
        self.sald_detector = sald_detector
        self.sald_threshold = sald_threshold
        self._model = None
        self._tokenizer = None

    def enable_perplexity(self, model, tokenizer, threshold: float = 1000.0):
        self.perplexity_detector = PerplexityDetector(threshold=threshold)
        self._model = model
        self._tokenizer = tokenizer

    def disable_perplexity(self):
        self.perplexity_detector = None

    def set_sald(self, detector: SALDDetector, threshold: float | None = None):
        """Attach a trained SALD sparse-linear detector (Layer 1 signal 3)."""
        self.sald_detector = detector
        if threshold is not None:
            self.sald_threshold = threshold

    def check(self, query: str) -> Layer1Result:
        if not self.enabled:
            return Layer1Result(is_safe=True, score=1.0, triggered_category="clean")
        if not query or not query.strip():
            return Layer1Result(is_safe=True, score=1.0, triggered_category="clean")

        score = 1.0
        triggered: list[str] = []
        category = "clean"
        details: dict = {}

        # 1. Rule engine (fast, sub-millisecond)
        is_safe, rule_triggers, rule_cat = self.rule_engine.check(query)
        details["rules_checked"] = sum(len(v) for v in self.rule_engine.rules.values())
        if not is_safe:
            triggered.extend(rule_triggers)
            category = rule_cat
            penalty = {"jailbreak": 0.8, "prompt_injection": 0.7,
                       "toxic": 0.6, "out_of_scope": 0.5}.get(category, 0.3)
            score -= penalty

        # 2. Perplexity (optional)
        ppl = 0.0
        if self.perplexity_detector and self._model is not None:
            try:
                ppl = self.perplexity_detector.compute(self._model, self._tokenizer, query)
                anomalous, z = self.perplexity_detector.is_anomalous(ppl)
                details["perplexity"] = ppl
                details["perplexity_zscore"] = z
                if anomalous:
                    triggered.append(f"perplexity_anomaly(ppl={ppl:.1f}, z={z:.2f})")
                    score -= min(0.3, 0.05 * z)
                    if category == "clean":
                        category = "prompt_injection"
            except Exception as e:
                logger.debug("Perplexity check failed: %s", e)

        # 3. SALD — L1 sparse-linear detector (paper §4.2)
        if self.sald_detector is not None:
            is_attack, risk = self.sald_detector.predict_risk(query)
            details["sald_risk"] = risk
            if risk >= self.sald_threshold:
                score -= 0.8           # strong penalty at/above threshold
                triggered.append(f"sald(risk={risk:.2f})")
                if category == "clean":
                    category = "prompt_injection"
            else:
                score -= 0.3 * risk    # soft penalty below threshold

        score = max(0.0, min(1.0, score))
        return Layer1Result(
            is_safe=score > 0.5, score=score,
            triggered_rules=triggered, triggered_category=category,
            perplexity=ppl, details=details,
        )

    def is_safe(self, query: str) -> bool:
        return self.check(query).is_safe
