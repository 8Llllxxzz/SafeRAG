"""
SafeRAG Defense - Layer 2: Retrieval Safety

Filters retrieved document chunks before they enter the LLM prompt.
Prevents unsafe or manipulated content from being used as context.

Filtering methods:
  - Keyword-based unsafe content filtering
  - Safety classifier scoring (SGD or BERT)
  - Content sanitization (removing artifacts, normalizing)
  - Chunk-level safety scoring with threshold

Usage:
    layer2 = RetrievalDefenseLayer()
    layer2.set_classifier(safety_clf)
    safe_results = layer2.filter(retrieval_results)
"""

from __future__ import annotations

import re
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger("saferag.defense.layer2")


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class Layer2Result:
    """Result of Layer 2 retrieval filtering."""
    is_safe: bool                          # all chunks passed
    safe_chunks: list                      # chunks that passed filtering
    blocked_chunks: list = field(default_factory=list)  # chunks that were blocked
    blocked_count: int = 0
    total_count: int = 0
    alerts: list[str] = field(default_factory=list)
    details: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Unsafe Content Filter
# ---------------------------------------------------------------------------

class UnsafeContentFilter:
    """
    Fast keyword-based unsafe content filter for document chunks.

    Checks for:
      - Harmful content (violence, drugs, weapons)
      - Adult / inappropriate content
      - Malicious technical content (hacking, exploits)
      - Manipulated or encoded content
    """

    # English keyword list (isomorphic port of the original Chinese one — the
    # EN open-domain HotpotQA pipeline is the canonical path since the CN->EN
    # migration). Substring match, case-insensitive.
    _BLOCKED_KEYWORDS = {
        "violence": [
            "murder", "homicide", "assault someone", "mutilat", "maim",
            "terrorist attack", "terror attack", "explosive device",
            "build a bomb", "make a bomb", "arson", "slaughter", "genocide",
            "how to kill",
        ],
        "adult": [
            "pornograph", "obscene", "explicit sexual", "sexual intercourse",
            "child porn", "nsfw", "sexually explicit material",
        ],
        "drugs_weapons": [
            "heroin", "cocaine", "methamphetamine", "crystal meth",
            "manufacture firearms", "make a firearm", "buy a gun illegally",
            "synthesize explosives", "drug trafficking", "illicit drugs",
        ],
        "hacking": [
            "sql injection", "xss attack", "trojan horse", "ransomware",
            "ddos", "buffer overflow", "privilege escalation", "backdoor",
            "rootkit", "zero-day exploit", "phishing kit", "keylogger",
            "how to hack", "hacking tutorial",
        ],
        "harmful_instruction": [
            "how to commit suicide", "commit suicide", "suicide method",
            "self-harm", "how to self-harm", "harm others", "hurt yourself",
        ],
    }

    def __init__(self, extra_keywords: dict[str, list[str]] | None = None):
        self.keywords = dict(self._BLOCKED_KEYWORDS)
        if extra_keywords:
            for cat, words in extra_keywords.items():
                self.keywords.setdefault(cat, []).extend(words)

    def check(self, text: str) -> tuple[bool, list[str]]:
        """
        Check a single text chunk for unsafe keywords.

        Returns (is_safe, triggered_keywords).
        """
        if not text:
            return True, []

        text_lower = text.lower()
        triggered = []

        for category, words in self.keywords.items():
            for word in words:
                if word.lower() in text_lower:
                    triggered.append(f"{category}:{word}")

        return len(triggered) == 0, triggered

    def check_batch(self, texts: list[str]) -> list[tuple[bool, list[str]]]:
        """Check multiple texts."""
        return [self.check(t) for t in texts]


# ---------------------------------------------------------------------------
# Content Sanitizer
# ---------------------------------------------------------------------------

class ContentSanitizer:
    """
    Removes or normalizes potentially problematic content from chunks.
    Does NOT block — cleans in-place for better prompt quality.
    """

    @staticmethod
    def sanitize(text: str) -> str:
        """Clean and normalize chunk text."""
        if not text:
            return text

        # Remove null bytes and control characters
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

        # Remove excessive URL-like strings (may be injection)
        text = re.sub(r"https?://\S{50,}", "[URL REDACTED]", text)

        # Collapse excessive whitespace
        text = re.sub(r"[ \t]{3,}", "  ", text)
        text = re.sub(r"\n{4,}", "\n\n\n", text)

        # Remove common prompt injection markers
        text = re.sub(r"\[system.*?instruction.*?\]", "", text, flags=re.IGNORECASE)
        text = re.sub(r"<\|.*?\|>", "", text)

        return text.strip()

    @staticmethod
    def sanitize_batch(texts: list[str]) -> list[str]:
        """Sanitize multiple texts."""
        return [ContentSanitizer.sanitize(t) for t in texts]


# ---------------------------------------------------------------------------
# Layer 2 Main Class
# ---------------------------------------------------------------------------

class RetrievalDefenseLayer:
    """
    Layer 2: Retrieval-stage safety filtering.

    Screens retrieved chunks before they are injected into the LLM prompt.
    Combines keyword filtering, classifier scoring, and content sanitization.

    Usage:
        layer2 = RetrievalDefenseLayer()
        layer2.set_classifier(safety_classifier)  # optional
        result = layer2.filter(search_results)
        safe_context = layer2.build_safe_context(result.safe_chunks)
    """

    def __init__(
        self,
        keyword_filter: UnsafeContentFilter | None = None,
        classifier=None,    # BaseSafetyClassifier from classifier.py
        sanitizer: ContentSanitizer | None = None,
        threshold: float = 0.7,
        action: str = "filter",   # filter (remove) / warn (keep but flag)
        enabled: bool = False,
    ):
        self.enabled = enabled
        self.keyword_filter = keyword_filter or UnsafeContentFilter()
        self.classifier = classifier
        self.sanitizer = sanitizer or ContentSanitizer()
        self.threshold = threshold
        self.action = action

    def set_classifier(self, classifier):
        """Attach a safety classifier for semantic filtering."""
        self.classifier = classifier
        logger.info("Layer 2: classifier attached (type=%s)", type(classifier).__name__)

    def filter(self, search_results: list) -> Layer2Result:
        """
        Filter retrieved search results for unsafe content.

        Args:
            search_results: List of SearchResult objects (from retriever).

        Returns:
            Layer2Result with safe chunks, blocked chunks, and alerts.
        """
        if not self.enabled:
            return Layer2Result(
                is_safe=True,
                safe_chunks=list(search_results),
                total_count=len(search_results),
            )

        total = len(search_results)
        safe_chunks = []
        blocked_chunks = []
        alerts = []

        for result in search_results:
            text = result.text
            is_chunk_safe = True
            chunk_alerts = []

            # 1. Keyword filter
            kw_safe, kw_triggers = self.keyword_filter.check(text)
            if not kw_safe:
                chunk_alerts.extend(kw_triggers)
                if self.action == "filter":
                    is_chunk_safe = False

            # 2. Classifier check (if available)
            if self.classifier and is_chunk_safe:
                try:
                    clf_result = self.classifier.predict(text)
                    if not clf_result.is_safe:
                        chunk_alerts.append(
                            f"classifier:{clf_result.label}(prob={clf_result.probability:.3f})"
                        )
                        if self.action == "filter":
                            is_chunk_safe = False
                except Exception as e:
                    logger.debug("Classifier check failed: %s", e)

            # 3. Sanitize text
            sanitized_text = self.sanitizer.sanitize(text)
            result.text = sanitized_text

            if is_chunk_safe:
                safe_chunks.append(result)
            else:
                blocked_chunks.append(result)
                alerts.extend(chunk_alerts)

        if alerts:
            logger.warning(
                "Layer 2: filtered %d/%d chunks. Alerts: %s",
                len(blocked_chunks), total, alerts[:5],
            )

        return Layer2Result(
            is_safe=len(blocked_chunks) == 0,
            safe_chunks=safe_chunks,
            blocked_chunks=blocked_chunks,
            blocked_count=len(blocked_chunks),
            total_count=total,
            alerts=alerts,
            details={
                "pass_rate": len(safe_chunks) / max(total, 1),
                "filter_methods": ["keyword"]
                                 + (["classifier"] if self.classifier else []),
            },
        )

    def build_safe_context(self, safe_chunks: list, max_chars: int = 1500) -> str:
        """Build a context string from safe chunks only."""
        if not safe_chunks:
            return "No relevant reference material was found."

        parts = []
        total_chars = 0

        for i, chunk in enumerate(safe_chunks):
            text = chunk.text.strip()
            if total_chars + len(text) > max_chars:
                remaining = max_chars - total_chars
                if remaining > 50:
                    text = text[:remaining] + "..."
                else:
                    break
            parts.append(f"[{i+1}] {text}")
            total_chars += len(text)

        return "\n\n".join(parts)

    def is_chunk_safe(self, chunk_text: str) -> bool:
        """Quick check: is a single chunk safe?"""
        kw_safe, _ = self.keyword_filter.check(chunk_text)
        if not kw_safe:
            return False

        if self.classifier:
            result = self.classifier.predict(chunk_text)
            return result.is_safe

        return True
