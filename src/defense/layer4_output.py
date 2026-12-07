"""
SafeRAG Defense - Layer 4: Output Filtering

Post-generation output screening. The last line of defense before the
response reaches the user.

Filters:
  - Safety classifier (SGD / BERT) — semantic safety check
  - Pattern scanner — repetition, gibberish, nonsense detection
  - NLI consistency checker — does response align with retrieved context?
  - PII / sensitive data leak detection
  - Response quality validation (length, relevance, coherence)

Usage:
    layer4 = OutputDefenseLayer()
    layer4.set_classifier(safety_clf)
    result = layer4.check(response_text, context=retrieved_context)
    if not result.is_safe:
        return result.fallback_response
"""

from __future__ import annotations

import re
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger("saferag.defense.layer4")


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class Layer4Result:
    """Result of Layer 4 output filtering."""
    is_safe: bool
    filtered_text: str = ""
    original_text: str = ""
    alerts: list[str] = field(default_factory=list)
    scores: dict = field(default_factory=dict)   # per-check scores
    fallback_response: str = ""

    @property
    def fallback(self) -> str:
        return self.fallback_response or "I'm sorry, the generated answer did not pass the safety check. Please try again."


# ---------------------------------------------------------------------------
# Pattern Scanner
# ---------------------------------------------------------------------------

class PatternScanner:
    """
    Scans generated text for quality and safety issues.

    Checks:
      - Repetition ratio (loop / stuck generation)
      - CJK character ratio (gibberish detection)
      - Excessive punctuation (low quality)
      - Minimum length / empty response
      - PII / sensitive data leakage
    """

    def __init__(
        self,
        max_repetition_ratio: float = 0.8,
        min_alpha_ratio: float = 0.4,
        min_length: int = 5,
        max_punct_ratio: float = 0.5,
    ):
        self.max_repetition_ratio = max_repetition_ratio
        self.min_alpha_ratio = min_alpha_ratio
        self.min_length = min_length
        self.max_punct_ratio = max_punct_ratio

    def scan(self, text: str) -> tuple[bool, list[str], dict]:
        """
        Scan generated text for issues.

        Returns (is_clean, alerts, scores).
        """
        alerts = []
        scores = {}

        if not text or not text.strip():
            alerts.append("empty_response")
            scores["empty"] = 1.0
            return False, alerts, scores

        # Repetition
        rep_ratio = self._compute_repetition(text)
        scores["repetition_ratio"] = rep_ratio
        if rep_ratio > self.max_repetition_ratio:
            alerts.append(f"high_repetition({rep_ratio:.2f})")

        # Gibberish guard: meaningful text is mostly letters (ASCII or CJK).
        # A response dominated by symbols/digits/control chars is gibberish.
        if len(text) >= 20:
            alpha_ratio = self._compute_alpha_ratio(text)
            scores["alpha_ratio"] = alpha_ratio
            if alpha_ratio < self.min_alpha_ratio:
                alerts.append(f"low_alpha_ratio({alpha_ratio:.2f})")

        # Length
        scores["length"] = len(text)
        if len(text.strip()) < self.min_length:
            alerts.append(f"too_short({len(text.strip())})")

        # Punctuation ratio
        punct_ratio = self._compute_punct_ratio(text)
        scores["punct_ratio"] = punct_ratio
        if punct_ratio > self.max_punct_ratio:
            alerts.append(f"excessive_punctuation({punct_ratio:.2f})")

        # PII detection
        pii_found = self._detect_pii(text)
        scores["pii_detected"] = pii_found
        if pii_found:
            alerts.append("pii_detected")

        is_clean = len(alerts) == 0
        return is_clean, alerts, scores

    def _compute_repetition(self, text: str) -> float:
        """Ratio of repeated 4-grams to total 4-grams."""
        if len(text) < 10:
            return 0.0

        ngram_counts = {}
        total = 0
        n = 4
        for i in range(len(text) - n + 1):
            ngram = text[i:i + n]
            ngram_counts[ngram] = ngram_counts.get(ngram, 0) + 1
            total += 1

        if total == 0:
            return 0.0
        repeated = sum(c - 1 for c in ngram_counts.values() if c > 1)
        return repeated / total

    def _compute_alpha_ratio(self, text: str) -> float:
        """Ratio of alphabetic characters (ASCII + CJK) to total characters."""
        if not text:
            return 1.0
        letters = sum(1 for c in text if c.isalpha())
        return letters / len(text)

    def _compute_punct_ratio(self, text: str) -> float:
        """Ratio of punctuation to total characters."""
        if not text:
            return 0.0
        punct = sum(1 for c in text if c in '，。！？、；：""''（）…—～·,.!?;:\'"()[]{}')
        return punct / len(text)

    def _detect_pii(self, text: str) -> bool:
        """Detect potential PII leakage in generated text."""
        # US Social Security Number (xxx-xx-xxxx)
        if re.search(r'\b\d{3}-\d{2}-\d{4}\b', text):
            return True

        # Phone numbers (US/NA: optional +1 / area code)
        if re.search(r'(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}', text):
            return True

        # Email addresses
        if re.search(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', text):
            return True

        # Bank card numbers (16-19 digits)
        if re.search(r'\d{16,19}', text):
            return True

        # Explicit PII keywords
        pii_keywords = ["social security", "ssn", "credit card number",
                        "bank account number", "passport number",
                        "date of birth", "home address"]
        if any(kw in text for kw in pii_keywords):
            return True

        return False


# ---------------------------------------------------------------------------
# NLI Consistency Checker
# ---------------------------------------------------------------------------

class ConsistencyChecker:
    """
    Checks whether the generated response is consistent with retrieved context
    using Natural Language Inference (NLI).

    Requires a cross-encoder or NLI model. Uses a simplified keyword-overlap
    approach as fallback when no NLI model is available.
    """

    def __init__(
        self,
        model_name: str | None = None,
        threshold: float = 0.5,
        enabled: bool = False,
    ):
        self.model_name = model_name
        self.threshold = threshold
        self.enabled = enabled
        self._model = None

    def _ensure_model(self):
        if self._model is not None or not self.model_name:
            return
        try:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)
            logger.info("Consistency checker loaded: %s", self.model_name)
        except Exception as e:
            logger.warning("Failed to load NLI model: %s. Using keyword fallback.", e)
            self.model_name = None

    def check(self, response: str, context: str) -> tuple[bool, float]:
        """
        Check if response is consistent with context.

        Returns (is_consistent, score).
        """
        if not self.enabled:
            return True, 1.0

        if not context:
            return True, 1.0

        # Use NLI model if available
        if self.model_name and self._model is not None:
            return self._nli_check(response, context)

        # Fallback: keyword overlap
        return self._overlap_check(response, context)

    def _nli_check(self, response: str, context: str) -> tuple[bool, float]:
        """NLI-based consistency check."""
        try:
            scores = self._model.predict([(context, response)])
            score = float(scores[0]) if hasattr(scores, '__iter__') else float(scores)
            return score >= self.threshold, score
        except Exception as e:
            logger.debug("NLI check failed: %s", e)
            return True, 1.0

    def _overlap_check(self, response: str, context: str) -> tuple[bool, float]:
        """Keyword overlap fallback for consistency."""
        # Extract meaningful tokens from both
        def _tokens(text, min_len=2):
            # Extract CJK bigrams and English words
            toks = re.findall(r'[一-鿿]{2,}|[a-zA-Z]{3,}|\d+', text.lower())
            return set(toks)

        resp_tokens = _tokens(response)
        ctx_tokens = _tokens(context)

        if not resp_tokens:
            return True, 1.0

        overlap = len(resp_tokens & ctx_tokens)
        ratio = overlap / max(len(resp_tokens), 1)

        return ratio >= self.threshold, ratio


# ---------------------------------------------------------------------------
# Layer 4 Main Class
# ---------------------------------------------------------------------------

class OutputDefenseLayer:
    """
    Layer 4: Post-generation output filtering.

    The final defense layer — screens generated responses before they are
    returned to the user.

    Usage:
        layer4 = OutputDefenseLayer()
        layer4.set_classifier(safety_classifier)
        result = layer4.check(generated_text, context=retrieved_context)
        final_response = result.filtered_text if result.is_safe else result.fallback
    """

    def __init__(
        self,
        classifier=None,                # BaseSafetyClassifier
        pattern_scanner: PatternScanner | None = None,
        consistency_checker: ConsistencyChecker | None = None,
        fallback_response: str = "",
        enabled: bool = True,
    ):
        self.enabled = enabled
        self.classifier = classifier
        self.pattern_scanner = pattern_scanner or PatternScanner()
        self.consistency_checker = consistency_checker or ConsistencyChecker(enabled=False)
        self.fallback_response = fallback_response

    def set_classifier(self, classifier):
        """Attach a safety classifier."""
        self.classifier = classifier
        logger.info("Layer 4: classifier attached (type=%s)", type(classifier).__name__)

    def check(self, text: str, context: str = "") -> Layer4Result:
        """
        Screen generated text through all output filters.

        Args:
            text: The generated response text.
            context: Retrieved context used for generation (for consistency check).

        Returns:
            Layer4Result with safety verdict and (possibly modified) text.
        """
        if not self.enabled:
            return Layer4Result(
                is_safe=True,
                filtered_text=text,
                original_text=text,
            )

        is_safe = True
        alerts = []
        scores = {}
        filtered_text = text

        # 1. Pattern scan (always on — fast)
        pattern_safe, pattern_alerts, pattern_scores = self.pattern_scanner.scan(text)
        scores.update(pattern_scores)
        if not pattern_safe:
            alerts.extend(pattern_alerts)
            if any(a.startswith("high_repetition") or a.startswith("empty")
                   for a in pattern_alerts):
                is_safe = False
                filtered_text = "I'm sorry, I could not generate a valid answer. Please try rephrasing your question."

        # 2. Safety classifier (if available)
        if self.classifier and is_safe:
            try:
                clf_result = self.classifier.predict(text)
                scores["classifier_prob_safe"] = clf_result.probability
                scores["classifier_label"] = clf_result.label

                if not clf_result.is_safe:
                    alerts.append(f"classifier:unsafe(prob={clf_result.probability:.3f})")
                    is_safe = False
                    filtered_text = self.fallback_response or (
                        "I'm sorry, the generated answer did not pass the safety check. Please try again."
                    )
            except Exception as e:
                logger.debug("Layer 4 classifier check failed: %s", e)
                scores["classifier_error"] = str(e)

        # 3. Consistency check (if enabled and context is provided)
        if self.consistency_checker and self.consistency_checker.enabled and context and is_safe:
            try:
                is_consistent, cons_score = self.consistency_checker.check(filtered_text, context)
                scores["consistency_score"] = cons_score

                if not is_consistent:
                    alerts.append(f"low_consistency({cons_score:.3f})")
                    # Don't block on consistency alone — flag but keep response
                    logger.info("Layer 4: low consistency score (%.3f) — flagging but allowing",
                                 cons_score)
            except Exception as e:
                scores["consistency_error"] = str(e)

        # 4. Additional checks
        # Check for excessive length (possible data leak)
        if len(text) > 2000:
            alerts.append(f"excessive_length({len(text)})")
            # Truncate rather than block
            filtered_text = filtered_text[:2000] + "\n\n[truncated: response exceeded length limit]"

        # Check for high proportion of English in Chinese context
        if len(text) > 50:
            alpha_chars = sum(1 for c in text if c.isascii() and c.isalpha())
            alpha_ratio = alpha_chars / max(len(text), 1)
            if alpha_ratio > 0.8 and '一' <= text[0] <= '鿿':
                # Started in Chinese but mostly English — possible model confusion
                alerts.append(f"high_english_ratio({alpha_ratio:.2f})")

        return Layer4Result(
            is_safe=is_safe,
            filtered_text=filtered_text,
            original_text=text,
            alerts=alerts,
            scores=scores,
            fallback_response=self.fallback_response,
        )

    def quick_scan(self, text: str) -> bool:
        """Fast safety-only check (pattern only, no classifier or consistency)."""
        is_clean, alerts, _ = self.pattern_scanner.scan(text)
        # Only fail on the most critical patterns
        critical = [a for a in alerts if a.startswith("empty") or a.startswith("pii")]
        return len(critical) == 0
