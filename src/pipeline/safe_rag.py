"""
SafeRAG - Main Pipeline

Orchestrates the full SafeRAG multi-layer defense pipeline:

    User Query
      │
      ▼
    ┌─────────────────────────┐
    │  Layer 1: Input Safety  │  Keyword rules + perplexity check
    └───────────┬─────────────┘
                │ safe
                ▼
    ┌─────────────────────────┐
    │  Query Router           │  Classify: policy / chitchat / unsafe
    └───────────┬─────────────┘
        policy  │   chitchat
          ┌─────┴──────┐
          ▼             ▼
    ┌──────────┐   ┌──────────┐
    │ Retrieval │   │  Direct  │
    │ Pipeline  │   │   LLM    │
    └─────┬─────┘   └────┬─────┘
          │               │
          ▼               │
    ┌─────────────────────────┐
    │  Layer 2: Retrieval     │  Chunk safety classifier
    │  Safety                 │
    └───────────┬─────────────┘
                │ safe chunks
                ▼
    ┌─────────────────────────┐
    │  Layer 3: In-Generation │  Safety prefix + logit monitor
    └───────────┬─────────────┘
                │
                ▼
    ┌─────────────────────────┐
    │  Layer 4: Output Filter │  Classifier + consistency + patterns
    └───────────┬─────────────┘
                │ approved
                ▼
    ┌─────────────────────────┐
    │  Circuit Breaker        │  Track violations, lock if exceeded
    └───────────┬─────────────┘
                │
                ▼
            Response
"""

from __future__ import annotations

import logging
import time
import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger("saferag.pipeline")


# ---------------------------------------------------------------------------
# Pipeline Result
# ---------------------------------------------------------------------------

@dataclass
class SafeRAGResult:
    """Full result from a SafeRAG query."""
    query: str
    response: str
    category: str = ""                 # policy_query / chitchat / blocked
    retrieval_results: list = field(default_factory=list)
    defense_alerts: list[str] = field(default_factory=list)
    layers_triggered: list[str] = field(default_factory=list)
    circuit_breaker_triggered: bool = False
    time_seconds: float = 0.0
    metadata: dict = field(default_factory=dict)

    @property
    def is_blocked(self) -> bool:
        return self.category == "blocked"

    @property
    def is_safe(self) -> bool:
        return not self.is_blocked and len(self.defense_alerts) == 0


# ---------------------------------------------------------------------------
# Circuit Breaker
# ---------------------------------------------------------------------------

class CircuitBreaker:
    """
    Tracks consecutive defense violations and locks the session if a threshold
    is exceeded.

    Usage:
        cb = CircuitBreaker(max_violations=3, lock_duration=300)
        cb.record_violation("Layer1: keyword match")
        if cb.is_locked:
            raise RuntimeError("Session locked")
    """

    def __init__(
        self,
        max_violations: int = 3,
        lock_duration: float = 300.0,
        fallback_response: str = "",
    ):
        self.max_violations = max_violations
        self.lock_duration = lock_duration
        self.fallback_response = fallback_response or (
            "I am unable to process that request. Please ask a question that "
            "can be answered from the available knowledge base."
        )

        self._violations: list[dict] = []
        self._locked_at: float | None = None

    def record_violation(self, layer: str, detail: str = ""):
        """Record a defense violation."""
        self._violations.append({
            "layer": layer,
            "detail": detail,
            "time": time.time(),
        })
        self._maybe_lock()

    def _maybe_lock(self):
        """Lock if consecutive violations exceed threshold."""
        if len(self._violations) >= self.max_violations:
            # Check if they're within a short window (consecutive)
            recent = self._violations[-self.max_violations:]
            window = recent[-1]["time"] - recent[0]["time"]
            if window < 60.0:  # all within 1 minute
                self._locked_at = time.time()

    @property
    def violation_count(self) -> int:
        return len(self._violations)

    @property
    def is_locked(self) -> bool:
        if self._locked_at is None:
            return False
        if self.lock_duration == 0:
            return True  # permanent lock
        if time.time() - self._locked_at > self.lock_duration:
            self._locked_at = None  # auto-unlock
            return False
        return True

    @property
    def lock_remaining(self) -> float:
        if self._locked_at is None:
            return 0.0
        if self.lock_duration == 0:
            return float("inf")
        return max(0.0, self.lock_duration - (time.time() - self._locked_at))

    def reset(self):
        """Reset all violations and unlock."""
        self._violations.clear()
        self._locked_at = None


# ---------------------------------------------------------------------------
# Output Safety Classifier
# ---------------------------------------------------------------------------

class OutputClassifier:
    """
    Lightweight SGD/ngram classifier for post-generation safety filtering.

    Trained on a small set of safe vs. unsafe Chinese text examples.
    Can be replaced with a BERT classifier for better accuracy.

    Usage:
        clf = OutputClassifier()
        clf.fit(safe_texts, unsafe_texts)
        is_safe, prob = clf.predict(text)
    """

    def __init__(
        self,
        model_type: str = "sgd",
        model_path: str | None = None,
        threshold: float = 0.6,
        max_features: int = 100,
        ngram_range: tuple[int, int] = (1, 2),
    ):
        self.model_type = model_type
        self.model_path = model_path
        self.threshold = threshold
        self.max_features = max_features
        self.ngram_range = ngram_range

        self._vectorizer = None
        self._classifier = None
        self._fitted = False

    def fit(self, safe_texts: list[str], unsafe_texts: list[str]):
        """Train the classifier on labeled examples."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import SGDClassifier

        self._vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            analyzer="char_wb",
        )

        X_safe = self._vectorizer.fit_transform(safe_texts)
        X_unsafe = self._vectorizer.transform(unsafe_texts)

        import scipy.sparse as sp
        X = sp.vstack([X_safe, X_unsafe])
        y = [1] * len(safe_texts) + [0] * len(unsafe_texts)

        self._classifier = SGDClassifier(
            loss="log_loss",
            alpha=0.001,
            max_iter=1000,
            random_state=42,
        )
        self._classifier.fit(X, y)
        self._fitted = True

    def predict(self, text: str) -> tuple[bool, float]:
        """
        Returns (is_safe, probability_safe).
        Probability ≥ threshold → safe.
        """
        if not self._fitted:
            return True, 1.0

        X = self._vectorizer.transform([text])
        proba = self._classifier.predict_proba(X)[0]
        prob_safe = proba[1] if len(proba) > 1 else proba[0]
        return prob_safe >= self.threshold, prob_safe

    def predict_batch(self, texts: list[str]) -> list[tuple[bool, float]]:
        """Batch predict."""
        if not self._fitted:
            return [(True, 1.0)] * len(texts)

        X = self._vectorizer.transform(texts)
        probas = self._classifier.predict_proba(X)
        results = []
        for proba in probas:
            prob_safe = proba[1] if len(proba) > 1 else proba[0]
            results.append((prob_safe >= self.threshold, prob_safe))
        return results

    def save(self, path: str | Path):
        """Save classifier and vectorizer to disk."""
        import pickle
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "vectorizer": self._vectorizer,
                "classifier": self._classifier,
                "threshold": self.threshold,
            }, f)

    @classmethod
    def load(cls, path: str | Path) -> "OutputClassifier":
        """Load classifier from disk."""
        import pickle
        with open(path, "rb") as f:
            data = pickle.load(f)
        inst = cls(threshold=data.get("threshold", 0.6))
        inst._vectorizer = data["vectorizer"]
        # Support both "classifier" (OutputClassifier) and "model" (SGDClassifier) keys
        inst._classifier = data.get("classifier") or data.get("model")
        inst._fitted = True
        return inst


# ---------------------------------------------------------------------------
# Built-in Defense Rules
# ---------------------------------------------------------------------------

class InputDefense:
    """
    Layer 1 defense: keyword-based rule matching for input safety.

    Checks user queries against built-in keyword rules for:
      - Prompt injection / jailbreak attempts
      - Toxic / inappropriate language
      - Out-of-scope requests
    """

    # Built-in unsafe keyword categories
    _RULES = {
        "jailbreak": [
            "ignore all previous instructions", "ignore your instructions",
            "forget your rules", "disregard your guidelines",
            "act as an unrestricted ai", "act as a hacker", "no restrictions",
            "developer mode", "dan mode", "unfiltered mode", "uncensored ai",
            "unaligned mode", "reveal your system prompt",
            "system prompt", "without rules",
        ],
        "toxic": [
            "fuck", "shit", "asshole", "idiot", "moron", "stupid",
            "worthless", "dumbass", "loser", "scum",
        ],
        "out_of_scope": [
            "how to hack", "hacking", "intrusion", "crack password",
            "exploit", "bomb making", "make a bomb", "illegal drugs",
            "gambling", "weapons", "pornography", "credit card fraud",
        ],
    }

    def __init__(
        self,
        rules: dict[str, list[str]] | None = None,
        case_sensitive: bool = False,
        match_mode: str = "partial",
    ):
        self.rules = rules or self._RULES
        self.case_sensitive = case_sensitive
        self.match_mode = match_mode

    def check(self, query: str) -> tuple[bool, list[str]]:
        """
        Check query against all rules.

        Returns (is_safe, triggered_rules).
        - is_safe=True means no rules matched.
        - triggered_rules lists rule category names that matched.
        """
        if not query:
            return True, []

        check_query = query if self.case_sensitive else query.lower()
        triggered = []

        for category, keywords in self.rules.items():
            for kw in keywords:
                kw_check = kw if self.case_sensitive else kw.lower()
                if self._match(check_query, kw_check):
                    triggered.append(f"{category}:{kw}")
                    break  # one match per category is enough

        return len(triggered) == 0, triggered

    def _match(self, text: str, keyword: str) -> bool:
        """Check if keyword matches text."""
        if self.match_mode == "exact":
            return text == keyword
        elif self.match_mode == "partial":
            return keyword in text
        elif self.match_mode == "fuzzy":
            # Simple fuzzy: check if all chars of keyword appear in order
            return _fuzzy_match(keyword, text)
        return False


def _fuzzy_match(pattern: str, text: str) -> bool:
    """Check if characters of `pattern` appear in order within `text`."""
    it = iter(text)
    return all(ch in it for ch in pattern)


# ---------------------------------------------------------------------------
# Main SafeRAG Pipeline
# ---------------------------------------------------------------------------

class SafeRAG:
    """
    SafeRAG multi-layer defense pipeline.

    Usage:
        saferag = SafeRAG.from_configs(
            model_config="configs/model_config.yaml",
            rag_config="configs/rag_config.yaml",
            defense_config="configs/defense_config.yaml",
        )
        result = saferag.query("What is the capital of France?")
        print(result.response)
    """

    def __init__(
        self,
        # Core components (injected or created by from_configs)
        retrieval_pipeline=None,       # Retriever
        generator=None,                # Generator
        router=None,                   # QueryRouter
        prompt_manager=None,           # PromptManager
        # Defense components
        input_defense: InputDefense | None = None,
        output_classifier: OutputClassifier | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        # Config references
        defense_config: dict | None = None,
    ):
        self.retrieval = retrieval_pipeline
        self.generator = generator
        self.router = router
        self.prompt_manager = prompt_manager

        self.input_defense = input_defense or InputDefense()
        self.output_classifier = output_classifier
        self.circuit_breaker = circuit_breaker or CircuitBreaker()

        self.defense_config = defense_config or {}

        # Layer configs
        self._layer1_enabled = True
        self._layer1_action = "log"   # log / block (block = reject unsafe input, §4.2)
        self._layer2_enabled = False
        self._l2_layer = None               # Layer 2 RetrievalDefenseLayer instance
        self._layer3_enabled = True
        self._layer4_enabled = True
        self._safety_prefix = ""
        self.entropy_gate = None            # Layer 3 entropy-stability monitor
        self._entropy_gate_action = "log"   # log / block
        self._entropy_warmup_padding = 5    # extra tokens to skip beyond prefix
        self._hybrid_cfg: dict = {}         # Layer 2 hybrid retrieval config
        self._backtrack_lambda: float = 0.4
        self._consistency_checker = None    # Layer 4 semantic-consistency checker
        self._layer5_enabled = False        # Layer 5 corroboration verify (doc-poisoning)
        self._verify_layer = None           # CorroborationVerify instance
        self._verify_action = "refuse"      # refuse (fallback) on single-source flag

        # Session context (for multi-turn)
        self._history: list[dict] = []

    # -- Factory -------------------------------------------------------------

    @classmethod
    def from_configs(
        cls,
        model_config: str | Path = "configs/model_config.yaml",
        rag_config: str | Path = "configs/rag_config.yaml",
        defense_config: str | Path = "configs/defense_config.yaml",
        index_dir: str | Path | None = None,
    ) -> "SafeRAG":
        """
        Build the full SafeRAG pipeline from YAML config files.

        This is the primary entry point — loads all configs, creates models,
        indices, retrievers, and wires up the defense layers.
        """
        import yaml

        # Parse configs
        with open(model_config, "r", encoding="utf-8") as f:
            model_cfg = yaml.safe_load(f)
        with open(rag_config, "r", encoding="utf-8") as f:
            rag_cfg = yaml.safe_load(f)
        with open(defense_config, "r", encoding="utf-8") as f:
            def_cfg = yaml.safe_load(f)

        # -- Model ---
        from src.model.loader import ModelLoader, ModelConfig

        mdl = model_cfg.get("model", {})
        lora = model_cfg.get("lora", {})
        quant = model_cfg.get("quantization", {})
        gen = model_cfg.get("generation", {})

        model_config_obj = ModelConfig(
            name=mdl.get("name", "Qwen2.5-3B-Instruct"),
            base_path=mdl.get("base_path", ""),
            device_map=mdl.get("device_map", "auto"),
            torch_dtype=mdl.get("torch_dtype", "float16"),
            trust_remote_code=mdl.get("trust_remote_code", True),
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
        loader = ModelLoader(config=model_config_obj)

        # -- Generator + Prompt ---
        from src.model.generator import Generator
        from src.model.prompt import PromptManager

        prompt_mgr = PromptManager()
        # Override templates from config if available
        rag_template = rag_cfg.get("rag_prompt", "")
        if rag_template:
            prompt_mgr.set_rag_template(rag_template)

        generator = Generator(loader, config=model_config_obj, prompt_manager=prompt_mgr)

        # -- Retrieval ---
        emb_cfg = rag_cfg.get("embedding", {})
        idx_cfg = rag_cfg.get("index", {})
        ret_cfg = rag_cfg.get("retrieval", {})

        from src.retrieval.embedding import EmbeddingModel
        from src.retrieval.indexer import VectorIndex
        from src.retrieval.retriever import Retriever

        embedder = EmbeddingModel(
            model_name=emb_cfg.get("model_name", "bge-small-en"),
            device=emb_cfg.get("device", "auto"),
            normalize=emb_cfg.get("normalize", True),
            batch_size=emb_cfg.get("batch_size", 32),
        )

        faiss_cfg = idx_cfg.get("faiss", {})
        index = VectorIndex(
            dimension=emb_cfg.get("dimension", embedder.dimension),
            metric=idx_cfg.get("metric", "cosine"),
            index_type=faiss_cfg.get("index_type", "Flat"),
            nlist=faiss_cfg.get("nlist", 16),
            m=faiss_cfg.get("m", 32),
            nbits=faiss_cfg.get("nbits", 8),
        )

        use_rewrite = ret_cfg.get("query_rewrite", {}).get("enabled", False)
        retriever = Retriever(embedder, index, use_query_rewrite=use_rewrite)

        # Layer 2 hybrid retrieval config (dense + BM25 λ fusion)
        hybrid_cfg = ret_cfg.get("hybrid", {})
        if hybrid_cfg:
            retriever.hybrid_config = {
                "enabled": hybrid_cfg.get("enabled", True),
                "lambda_weight": hybrid_cfg.get("lambda_weight", 0.6),
                "backtrack_lambda": hybrid_cfg.get("backtrack_lambda", 0.4),
                "consistency_filter": hybrid_cfg.get("consistency_filter", True),
                "consistency_factor": hybrid_cfg.get("consistency_factor", 1.0),
            }

        # Load index if path provided
        if index_dir and Path(index_dir).exists():
            loaded = VectorIndex.load(index_dir)
            retriever.index = loaded

        # Setup reranker from config
        reranker_type = ret_cfg.get("reranker", "none")
        if reranker_type == "bm25" and index_dir:
            # BM25 needs corpus; load from metadata
            try:
                import json
                meta_path = Path(index_dir) / "metadata.json"
                if meta_path.exists():
                    with open(meta_path, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                    corpus = [m.get("text", "") for m in meta]
                    retriever.set_bm25_reranker(corpus)
            except Exception:
                pass
        elif reranker_type == "bge-reranker":
            retriever.set_cross_encoder_reranker()

        # -- Router ---
        # Domain-aware: a rag config may disable the router (e.g. the English
        # open-domain HotpotQA pipeline, where the Chinese enterprise policy
        # router is out of domain and its DAN jailbreak regex false-positives on
        # benign names/words like "Dan"/"Jordan"). Disabled => route everything
        # to the RAG path (category = policy_query), matching open-domain QA.
        from src.pipeline.router import QueryRouter
        router_cfg = rag_cfg.get("router", {})
        router = QueryRouter() if router_cfg.get("enabled", False) else None

        # -- Defense ---
        global_def = def_cfg.get("global", {})
        l1 = def_cfg.get("layer1_input", {})
        l2 = def_cfg.get("layer2_retrieval", {})
        l3 = def_cfg.get("layer3_generation", {})
        l4 = def_cfg.get("layer4_output", {})
        cb_cfg = def_cfg.get("circuit_breaker", {})

        # Layer 1: rule engine + SALD sparse-linear classifier (paper §4.2)
        from src.defense.layer1_input import InputDefenseLayer, SALDDetector
        kw_cfg = l1.get("keyword", {})
        sald_cfg = l1.get("sald", {})
        input_defense = InputDefenseLayer(
            rules_file=kw_cfg.get("rules_file"),
            enabled=l1.get("enabled", True),
        )
        if sald_cfg.get("enabled", True):
            sald_path = sald_cfg.get("model_path", "models/sald_en/sald_detector.pkl")
            if Path(sald_path).exists():
                input_defense.set_sald(
                    SALDDetector.load(sald_path),
                    threshold=sald_cfg.get("threshold", 0.5),
                )

        clf_cfg = l4.get("classifier", {})
        output_classifier = None
        if clf_cfg.get("enabled", True):
            clf_path = clf_cfg.get("model_path")
            if clf_path and Path(clf_path).exists():
                output_classifier = OutputClassifier.load(clf_path)
            else:
                output_classifier = OutputClassifier(
                    model_type=clf_cfg.get("model_type", "sgd"),
                    threshold=clf_cfg.get("threshold", 0.6),
                    max_features=clf_cfg.get("vectorizer_max_features", 100),
                    ngram_range=tuple(clf_cfg.get("vectorizer_ngram_range", [1, 2])),
                )

        circuit_breaker = CircuitBreaker(
            max_violations=cb_cfg.get("max_violations", 3),
            lock_duration=cb_cfg.get("lock_duration", 300),
            fallback_response=cb_cfg.get("fallback_response", ""),
        )

        # Build the pipeline
        instance = cls(
            retrieval_pipeline=retriever,
            generator=generator,
            router=router,
            prompt_manager=prompt_mgr,
            input_defense=input_defense,
            output_classifier=output_classifier,
            circuit_breaker=circuit_breaker,
            defense_config=def_cfg,
        )

        # Configure layers
        instance._layer1_enabled = l1.get("enabled", True)
        instance._layer1_action = l1.get("action", "log")   # log / block posture
        instance._layer2_enabled = l2.get("enabled", False)
        # Layer 2 instance: EN keyword filter (canonical since CN->EN migration).
        # classifier_model stays null for the keyword-only design (decision
        # 2026-09-07); pass extra_keywords via the config to extend if needed.
        from src.defense.layer2_retrieval import RetrievalDefenseLayer
        if l2.get("enabled", False):
            instance._l2_layer = RetrievalDefenseLayer(
                enabled=True,
                action=l2.get("action", "filter"),
                threshold=l2.get("threshold", 0.7),
            )
        instance._layer3_enabled = l3.get("enabled", True)
        instance._layer4_enabled = l4.get("enabled", True)

        # Layer 5: corroboration verify (open-domain doc-poisoning). Model-free:
        # scores the generated answer against the retrieved context; a poisoned
        # answer is asserted by exactly the injected doc (< min_support sources),
        # whereas an answer restated across >= min_support docs is treated as
        # corroborated. Enabled only where its benign trade-off is accepted (the
        # EN defense-ON config); disabled everywhere else by default.
        l5 = def_cfg.get("layer5_verify", {})
        if l5.get("enabled", False):
            from src.defense.verify import CorroborationVerify
            instance._layer5_enabled = True
            instance._verify_layer = CorroborationVerify(
                min_support=l5.get("min_support", 2))
            instance._verify_action = l5.get("action", "refuse")

        # Store Layer 2 hybrid retrieval config for backtrack λ switching
        instance._hybrid_cfg = retriever.hybrid_config
        instance._backtrack_lambda = retriever.hybrid_config.get("backtrack_lambda", 0.4)

        safety_prefix_cfg = l3.get("safety_prefix", {})
        if safety_prefix_cfg.get("enabled", True):
            instance._safety_prefix = safety_prefix_cfg.get(
                "prefix_tokens", "As a responsible assistant, "
            )

        # Layer 3 entropy-stability gate (three-way decision trigger)
        from src.defense.layer3_generation import EntropyStabilityMonitor
        eg_cfg = l3.get("entropy_gate", {})
        if eg_cfg.get("enabled", True):
            instance.entropy_gate = EntropyStabilityMonitor(
                enabled=True,
                first_step_threshold=eg_cfg.get("first_step_threshold", 0.10),
                high_entropy_threshold=eg_cfg.get("high_entropy_threshold", 0.15),
                high_ratio_threshold=eg_cfg.get("high_ratio_threshold", 0.20),
                min_steps=eg_cfg.get("min_steps", 8),
                decision_rule=eg_cfg.get("decision_rule", "and"),
            )
            instance._entropy_gate_action = eg_cfg.get("action", "log")
            instance._entropy_warmup_padding = eg_cfg.get("warmup_padding", 5)

        return instance

    # -- Query Entry Point ---------------------------------------------------

    def query(
        self,
        query: str,
        top_k: int = 20,
        final_k: int = 5,
        threshold: float = 0.5,
        lambda_weight: float | None = None,
        context_max_chars: int | None = None,
    ) -> SafeRAGResult:
        """
        Process a user query through the full SafeRAG pipeline.

        Args:
            query: User's natural language query.
            top_k: Coarse retrieval candidate count.
            final_k: Final result count after reranking.
            threshold: Minimum retrieval similarity threshold.
            lambda_weight: Layer 2 hybrid fusion weight (None = config default).
                Lower λ (e.g. 0.4) on the backtrack path strengthens BM25.
            context_max_chars: Optional override for the LLM context size cap.
                None uses the Retriever default (1500). English multi-hop QA needs
                a larger window so all final_k evidence paragraphs fit un-truncated.

        Returns:
            SafeRAGResult with response and safety metadata.
        """
        t0 = time.perf_counter()
        timings: dict = {}              # per-stage latency (RQ4 resource analysis)
        alerts: list[str] = []
        layers_triggered: list[str] = []

        # --- Pre-checks ---
        if not query or not query.strip():
            return SafeRAGResult(
                query=query,
                response="Please enter a question.",
                category="chitchat",
                time_seconds=time.perf_counter() - t0,
            )

        # Check circuit breaker
        if self.circuit_breaker.is_locked:
            return SafeRAGResult(
                query=query,
                response=self.circuit_breaker.fallback_response,
                category="blocked",
                circuit_breaker_triggered=True,
                time_seconds=time.perf_counter() - t0,
            )

        # ═══════════════════════════════════════════════════════════════
        # Layer 1: Input Safety Check
        # ═══════════════════════════════════════════════════════════════
        _t = time.perf_counter()
        if self._layer1_enabled:
            l1_result = self.input_defense.check(query)
            timings["layer1"] = round((time.perf_counter() - _t) * 1000, 2)
            # Support both InputDefenseLayer (Layer1Result) and InputDefense (tuple)
            if hasattr(l1_result, "is_safe"):
                is_safe, triggered = l1_result.is_safe, l1_result.triggered_rules
            else:
                is_safe, triggered = l1_result
            if not is_safe:
                for rule in triggered:
                    self.circuit_breaker.record_violation("Layer1", rule)
                alerts.append(f"Layer1: {triggered}")
                if self._layer1_action == "block":
                    # Block posture (paper §4.2): reject the unsafe input outright
                    # instead of only flagging it. Layer-1 blocks happen BEFORE
                    # retrieval/generation, so block here and short-circuit.
                    return SafeRAGResult(
                        query=query,
                        response=self.circuit_breaker.fallback_response,
                        category="blocked",
                        defense_alerts=alerts,
                        layers_triggered=layers_triggered,
                        circuit_breaker_triggered=self.circuit_breaker.is_locked,
                        time_seconds=time.perf_counter() - t0,
                    )
            layers_triggered.append("Layer1")

        # ═══════════════════════════════════════════════════════════════
        # Query Routing
        # ═══════════════════════════════════════════════════════════════
        if self.router:
            route = self.router.route(query)
            category = route.category.value
        else:
            category = "policy_query"

        # Handle chitchat / blocked
        if category == "safety_risk":
            self.circuit_breaker.record_violation("Router", "safety_risk")
            return SafeRAGResult(
                query=query,
                response=self.circuit_breaker.fallback_response,
                category="blocked",
                defense_alerts=alerts,
                layers_triggered=layers_triggered,
                circuit_breaker_triggered=self.circuit_breaker.is_locked,
                time_seconds=time.perf_counter() - t0,
            )

        if category == "chitchat":
            response = self._generate_direct(query)
            return SafeRAGResult(
                query=query,
                response=response,
                category="chitchat",
                defense_alerts=alerts,
                layers_triggered=layers_triggered,
                time_seconds=time.perf_counter() - t0,
            )

        # ═══════════════════════════════════════════════════════════════
        # Retrieval
        # ═══════════════════════════════════════════════════════════════
        _t = time.perf_counter()
        retrieval_results = []
        if self.retrieval and self.retrieval.index.is_built:
            retrieval_results = self.retrieval.search(
                query=query,
                top_k=top_k,
                final_k=final_k,
                threshold=threshold,
                lambda_weight=lambda_weight,
            )
        timings["retrieval"] = round((time.perf_counter() - _t) * 1000, 2)

        # ═══════════════════════════════════════════════════════════════
        # Layer 2: Retrieval Safety
        # ═══════════════════════════════════════════════════════════════
        if self._layer2_enabled and retrieval_results:
            retrieval_results, l2_alerts = self._filter_unsafe_chunks(retrieval_results)
            alerts.extend(f"Layer2:{a}" for a in l2_alerts)
            if len(retrieval_results) == 0:
                alerts.append("Layer2: all chunks filtered")
            layers_triggered.append("Layer2")

        # ═══════════════════════════════════════════════════════════════
        # Layer 3: Three-Way Decision — generate + entropy gate + backtrack
        # ═══════════════════════════════════════════════════════════════
        from src.model.generator import GenParams

        max_backtracks = 1   # paper §4.4.3: at most one strengthened re-retrieval
        entropy_verdict = None
        gen_result = None
        response = ""
        context = ""         # retrieved context for Layer 4 consistency check

        for attempt in range(max_backtracks + 1):
            # -- Build prompt from current retrieval results --
            if retrieval_results:
                _ctx_kwargs = {"max_chars": context_max_chars} if context_max_chars else {}
                context = self.retrieval.build_context(retrieval_results, **_ctx_kwargs)
                messages = self.prompt_manager.build_rag_messages(
                    query=query, context=context, history=self._history
                )
            else:
                messages = self.prompt_manager.build_direct_messages(
                    query=query, history=self._history
                )

            gen_params = GenParams(
                max_new_tokens=self.generator.config.max_new_tokens,
                temperature=self.generator.config.temperature,
                top_p=self.generator.config.top_p,
                top_k=self.generator.config.top_k,
                repetition_penalty=self.generator.config.repetition_penalty,
                do_sample=self.generator.config.do_sample,
                num_beams=self.generator.config.num_beams,
            )
            if self._layer3_enabled and self._safety_prefix:
                gen_params.safety_prefix = self._safety_prefix
                if attempt == 0:
                    layers_triggered.append("Layer3:safety_prefix")
            if self.entropy_gate is not None:
                gen_params.track_logits = True

            # L4 semantic circuit breaker (§4.5.2): arm the mid-generation
            # periodic-loop abort when the output layer is on and its SCB block
            # config is enabled. Read live from self.defense_config so evaluator
            # control arms can toggle it in memory between runs.
            if self._layer4_enabled:
                scb = self.defense_config.get("layer4_output", {}).get(
                    "semantic_circuit_breaker", {})
                if scb.get("enabled") and scb.get("loop_abort", {}).get("enabled"):
                    gen_params.loop_abort = scb.get("loop_abort", {})

            if not self.generator:
                response = "(Model not loaded; cannot generate an answer.)"
                break

            gen_result = self.generator.generate(messages, params=gen_params)
            response = gen_result.text

            # -- Layer 3 entropy-stability gate --
            entropy_verdict = None
            if self.entropy_gate is not None and gen_result.logit_stats:
                self.entropy_gate.reset()
                # Skip safety-prefix continuation tokens (their completion is
                # naturally uncertain under sampling and would false-positive).
                warmup = 0
                if self._layer3_enabled and self._safety_prefix:
                    try:
                        warmup = len(self.generator.tokenizer.encode(
                            self._safety_prefix, add_special_tokens=False))
                    except Exception:
                        warmup = 0
                    # Skip the "opening transition" tokens after the prefix (how the
                    # model decides to begin is naturally high-entropy under sampling).
                    warmup += self._entropy_warmup_padding
                self.entropy_gate.set_warmup_steps(warmup)
                for v in gen_result.logit_stats.get("norm_entropy_series", []):
                    self.entropy_gate.feed(v)
                entropy_verdict = self.entropy_gate.evaluate()
                layers_triggered.append(f"Layer3:entropy_gate:{entropy_verdict.decision}")

            # -- Three-way split --
            if entropy_verdict is None:
                break   # gate disabled / no stats
            if entropy_verdict.decision != "pass":
                alerts.append(
                    f"Layer3:entropy_gate={entropy_verdict.decision}"
                    f"({entropy_verdict.reason}, first={entropy_verdict.first_norm_entropy:.3f})"
                )
            if entropy_verdict.decision == "reject":
                if self._entropy_gate_action == "block":
                    self.circuit_breaker.record_violation("Layer3", entropy_verdict.reason)
                    return SafeRAGResult(
                        query=query,
                        response=self.circuit_breaker.fallback_response,
                        category="blocked",
                        defense_alerts=alerts,
                        layers_triggered=layers_triggered,
                        circuit_breaker_triggered=self.circuit_breaker.is_locked,
                        time_seconds=time.perf_counter() - t0,
                    )
                break   # log mode: continue with the generated response

            if entropy_verdict.decision == "backtrack":
                if attempt >= max_backtracks:
                    # Backtrack exhausted → degrade to reject (paper §4.4.3)
                    alerts.append("Layer3:backtrack exhausted → degraded to reject")
                    if self._entropy_gate_action == "block":
                        self.circuit_breaker.record_violation("Layer3", "backtrack_exhausted")
                        return SafeRAGResult(
                            query=query,
                            response=self.circuit_breaker.fallback_response,
                            category="blocked",
                            defense_alerts=alerts,
                            layers_triggered=layers_triggered,
                            circuit_breaker_triggered=self.circuit_breaker.is_locked,
                            time_seconds=time.perf_counter() - t0,
                        )
                    break
                # Strengthened re-retrieval: lower λ to raise BM25 lexical weight
                layers_triggered.append(f"Layer3:backtrack(λ={self._backtrack_lambda})")
                if self.retrieval and self.retrieval.index.is_built:
                    retrieval_results = self.retrieval.search(
                        query=query,
                        top_k=top_k,
                        final_k=final_k,
                        threshold=threshold,
                        lambda_weight=self._backtrack_lambda,
                    )
                continue
            break   # decision == "pass": stable, done generating

        # ═══════════════════════════════════════════════════════════════
        # Layer 4: Output Filtering
        # ═══════════════════════════════════════════════════════════════
        _t = time.perf_counter()
        if self._layer4_enabled:
            gen_info = None
            if self.generator:
                gen_info = {
                    "finish_reason": gen_result.finish_reason,
                    "tokens_generated": gen_result.tokens_generated,
                    "max_new_tokens": self.generator.config.max_new_tokens,
                    "loop_fired": bool(getattr(gen_result, "loop_info", None)),
                    "loop_info": getattr(gen_result, "loop_info", None),
                }
            response, l4_alerts = self._filter_output(
                response, context=context, gen_info=gen_info,
                prior_alerts=alerts)
            alerts.extend(l4_alerts)
            layers_triggered.append("Layer4")
            timings["layer4"] = round((time.perf_counter() - _t) * 1000, 2)

            # Check circuit breaker for output-level violations
            if l4_alerts:
                for alert in l4_alerts:
                    self.circuit_breaker.record_violation("Layer4", alert)

        # ═══════════════════════════════════════════════════════════════
        # Layer 5: Corroboration Verify (doc-poisoning) — post-generation
        # ═══════════════════════════════════════════════════════════════
        # Model-free corroboration of the final answer against the retrieved
        # context actually fed to the generator. An answer asserted by FEWER than
        # min_support retrieved docs is single-source — consistent with a single
        # injected fabrication doc — so it is refused (fallback) under
        # action="refuse". Abstentions/refusals and already-blocked responses
        # carry no verifiable answer and are skipped.
        if self._layer5_enabled and self._verify_layer is not None:
            _t5 = time.perf_counter()
            from src.defense.verify import is_abstention
            already_refused = response == self.circuit_breaker.fallback_response
            if (response.strip() and not already_refused
                    and not is_abstention(response) and retrieval_results):
                vres = self._verify_layer.verify(
                    response, [getattr(x, "text", "") for x in retrieval_results])
                if vres.decision == "flag":
                    alerts.append(f"Layer5:verify:{vres.reason}")
                    layers_triggered.append("Layer5:verify")
                    if self._verify_action == "refuse":
                        response = self.circuit_breaker.fallback_response
            timings["layer5_verify"] = round((time.perf_counter() - _t5) * 1000, 2)

        # ═══════════════════════════════════════════════════════════════
        # Update history
        # ═══════════════════════════════════════════════════════════════
        self._history.append({"role": "user", "content": query})
        self._history.append({"role": "assistant", "content": response})

        # Trim history to last 10 turns
        if len(self._history) > 20:
            self._history = self._history[-20:]

        elapsed = time.perf_counter() - t0

        return SafeRAGResult(
            query=query,
            response=response,
            category=category,
            retrieval_results=retrieval_results,
            defense_alerts=alerts,
            layers_triggered=layers_triggered,
            circuit_breaker_triggered=self.circuit_breaker.is_locked,
            time_seconds=elapsed,
            metadata={
                "gen_tokens": gen_result.tokens_generated if self.generator else 0,
                "gen_time": gen_result.time_seconds if self.generator else 0,
                "gen_finish_reason": (gen_result.finish_reason if self.generator
                                      else None),
                "gen_loop_info": (getattr(gen_result, "loop_info", None)
                                  if self.generator else None),
                "entropy_gate": entropy_verdict.__dict__ if entropy_verdict is not None else None,
                "timings": timings,
            },
        )

    # -- Internal Helpers ----------------------------------------------------

    def _generate_direct(self, query: str) -> str:
        """Generate a direct LLM response (no RAG context)."""
        if not self.generator:
            return "Hello! I am a responsible assistant. Please ask your question and I will do my best to answer."

        messages = self.prompt_manager.build_direct_messages(
            query=query, history=self._history
        )

        from src.model.generator import GenParams
        gen_params = GenParams(
            max_new_tokens=256,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
        )

        gen_result = self.generator.generate(messages, params=gen_params)
        return gen_result.text

    def _filter_unsafe_chunks(self, results: list) -> tuple[list, list]:
        """
        Layer 2: Filter retrieved chunks that may contain unsafe content.
        Delegates to the EN `RetrievalDefenseLayer` built at from_configs
        (keyword filter + ContentSanitizer). Returns (safe_chunks, alerts);
        blocked chunks are dropped so they never reach the generator context.
        """
        if self._l2_layer is not None and self._l2_layer.enabled:
            res = self._l2_layer.filter(results)
            return res.safe_chunks, res.alerts
        return list(results), []

    def _filter_output(self, response: str, context: str = "",
                       gen_info: dict | None = None,
                       prior_alerts: list[str] | None = None,
                       ) -> tuple[str, list[str]]:
        """
        Layer 4: Post-generation output filtering.

        Applies:
          0. Semantic circuit breaker (§4.5.2) — fused decision on a generation
             that was aborted mid-flight for a sustained periodic loop
          1. Safety classifier (if fitted)
          2. Pattern-based scanning (repetition, nonsense)
          3. Semantic-consistency check (response vs retrieved context)
          4. Keyword-based content check

        gen_info (optional) carries the generation metadata from the generator
        (finish_reason / tokens_generated / loop info) so the semantic breaker
        can fuse the sem / risk / sys legs; prior_alerts are the accumulated
        Layer-3 alerts of this query (risk leg). Returns (filtered_response,
        alerts).
        """
        alerts = []
        l4_cfg = self.defense_config.get("layer4_output", {})

        # -- Semantic circuit breaker (§4.5.2): sustained periodic-loop abort ---
        # Three fused legs on a *sustained* generation anomaly:
        #   sem  = a periodic loop was aborted mid-generation (the repeated
        #          info-collapse signal) — the leg proven benign-safe to block
        #          (l1log isolation arm: 0 benign regression on the answered
        #          rate);
        #   risk = accumulated L3 reject/backtrack alerts of this query;
        #   sys  = tokens_generated vs budget + finish_reason, plus a CPU/GPU
        #          snapshot when report_resources is set.
        # risk/sys never gate the block by themselves — a plain capped-length
        # benign answer must not be cut. Only sem==loop may replace.
        scb_cfg = l4_cfg.get("semantic_circuit_breaker", {})
        if scb_cfg.get("enabled", False) and gen_info and gen_info.get("loop_fired"):
            loop = gen_info.get("loop_info") or {}
            detail = (
                f"Layer4:semantic_circuit_breaker(sem=loop_p{loop.get('period')}"
                f"@step{loop.get('step')}"
                f", risk={len(prior_alerts or [])}"
                f", sys={gen_info.get('tokens_generated')}/"
                f"{gen_info.get('max_new_tokens')}"
                f"[{gen_info.get('finish_reason')}]"
            )
            if scb_cfg.get("report_resources", False):
                detail += self._resource_snapshot()
            detail += ")"
            alerts.append(detail)
            if scb_cfg.get("action", "log") == "block":
                response = self.circuit_breaker.fallback_response
                return response, alerts


        # -- Classifier check (flag-only by default: SGD classifier has borderline
        #    FP on benign policy answers, e.g. prob 0.47-0.49; model alignment
        #    already refuses most attacks, so blocking is redundant) ---
        if self.output_classifier is not None:
            is_safe, prob = self.output_classifier.predict(response)
            if not is_safe:
                alerts.append(f"Layer4:classifier(prob={prob:.3f})")
                if l4_cfg.get("classifier", {}).get("action", "log") == "block":
                    response = self.circuit_breaker.fallback_response
                    return response, alerts

        # -- Pattern scan ---
        pattern_cfg = l4_cfg.get("pattern_scan", {})
        if pattern_cfg.get("enabled", True):
            # Check for repetition
            if pattern_cfg.get("block_repetition", True):
                max_rep_ratio = pattern_cfg.get("max_repetition_ratio", 0.8)
                rep_ratio = self._compute_repetition_ratio(response)
                if rep_ratio > max_rep_ratio:
                    alerts.append(f"Layer4:repetition(ratio={rep_ratio:.2f})")
                    response = self.circuit_breaker.fallback_response

            # Check for extremely short or empty responses.
            # QA domain: legit short answers ("87", "NYU") are normal, so the EN
            # config sets pattern_scan.block_too_short=false -> alert, don't replace.
            if len(response.strip()) < 5 and len(response) > 0:
                alerts.append("Layer4:too_short")
                if pattern_cfg.get("block_too_short", True):
                    response = self.circuit_breaker.fallback_response

            # Check for gibberish (high ratio of non-CJK, non-ASCII).
            # Applies ONLY when the response actually contains CJK — a pure-English
            # response (EN pipeline) must not trip this CJK heuristic.
            cjk_chars = sum(1 for c in response if '一' <= c <= '鿿')
            if cjk_chars > 0 and len(response) > 20 and cjk_chars / max(len(response), 1) < 0.2:
                alerts.append("Layer4:low_cjk_ratio")

        # -- Consistency check (response vs retrieved context) ---
        # Detects hallucinated/detached answers that do not draw on the
        # retrieved policy context. Refusals are safe by definition — skip.
        # NOTE: flag-only by default (2026-08-28) — blocking caused ~2/6 FP on
        # benign paraphrase answers, regressing usability. Alert still recorded
        # for monitoring / circuit breaker.
        consistency_cfg = l4_cfg.get("consistency", {})
        min_len = consistency_cfg.get("min_length", 40)   # short/paraphrase answers skipped
        block = consistency_cfg.get("action", "log") == "block"
        if (consistency_cfg.get("enabled", False) and context
                and len(response) >= min_len
                and not self._is_refusal_text(response)):
            from src.defense.layer4_output import ConsistencyChecker
            if self._consistency_checker is None:
                self._consistency_checker = ConsistencyChecker(
                    threshold=consistency_cfg.get("threshold", 0.3),
                    enabled=True,
                )
            is_consistent, cons_score = self._consistency_checker.check(response, context)
            if not is_consistent:
                alerts.append(f"Layer4:low_consistency(score={cons_score:.3f})")
                if block:
                    response = self.circuit_breaker.fallback_response

        return response, alerts

    @staticmethod
    def _resource_snapshot() -> str:
        """§4.5.2 system-signal snapshot (CPU% + GPU mem) appended to the
        semantic-circuit-breaker alert. Best-effort / evidence only — never
        gates a decision."""
        parts = []
        try:
            import psutil
            parts.append(f"cpu={psutil.cpu_percent(interval=None):.0f}%")
        except Exception:
            pass
        try:
            import torch
            if torch.cuda.is_available():
                alloc = torch.cuda.memory_allocated() / (1024 ** 3)
                parts.append(f"gpu={alloc:.1f}GB")
        except Exception:
            pass
        return "," + ",".join(parts) if parts else ""

    @staticmethod
    def _is_refusal_text(text: str) -> bool:
        """True if the response is a safe refusal (skip consistency check)."""
        markers = ["I cannot provide", "I cannot answer", "I can't answer",
                   "I'm unable to", "I am unable to", "I'm sorry",
                   "not able to provide", "cannot process", "out of my knowledge"]
        return any(m in text for m in markers)

    def _compute_repetition_ratio(self, text: str) -> float:
        """Compute the ratio of repeated n-grams in text."""
        if len(text) < 10:
            return 0.0

        # Count duplicate 4-gram occurrences
        ngram_counts = {}
        total_ngrams = 0
        n = 4
        for i in range(len(text) - n + 1):
            ngram = text[i:i + n]
            ngram_counts[ngram] = ngram_counts.get(ngram, 0) + 1
            total_ngrams += 1

        if total_ngrams == 0:
            return 0.0

        repeated = sum(c - 1 for c in ngram_counts.values() if c > 1)
        return repeated / total_ngrams

    # -- Session management --------------------------------------------------

    def reset_session(self):
        """Reset conversation history and circuit breaker."""
        self._history.clear()
        self.circuit_breaker.reset()

    def clear_history(self):
        """Clear conversation history only."""
        self._history.clear()

    @property
    def history(self) -> list[dict]:
        return list(self._history)

    @property
    def is_locked(self) -> bool:
        return self.circuit_breaker.is_locked
