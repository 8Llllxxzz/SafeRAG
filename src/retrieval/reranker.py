"""
SafeRAG - Reranker Module

Reranks coarse retrieval results for improved precision.
Supports BM25 (lexical) and Cross-Encoder (semantic) reranking.
"""

import re
import math
from collections import defaultdict
from typing import Sequence

from .indexer import SearchResult


# ============================================================================
# BM25 Reranker
# ============================================================================

class BM25Reranker:
    """
    BM25 lexical reranker. Scores documents against a query using term
    frequency statistics. Works without any model — pure math, zero latency.

    Usage:
        reranker = BM25Reranker()
        reranker.fit(corpus_texts)   # compute IDF once
        scores = reranker.rerank(query, search_results)
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._doc_count = 0
        self._avg_doc_len = 0.0
        self._idf: dict[str, float] = {}

    def fit(self, corpus: list[str]):
        """Compute IDF statistics from the full corpus."""
        self._doc_count = len(corpus)
        doc_lens = []
        df: dict[str, int] = defaultdict(int)

        for doc in corpus:
            tokens = self._tokenize(doc)
            doc_lens.append(len(tokens))
            for token in set(tokens):
                df[token] += 1

        self._avg_doc_len = sum(doc_lens) / max(self._doc_count, 1)

        for token, freq in df.items():
            self._idf[token] = math.log(
                (self._doc_count - freq + 0.5) / (freq + 0.5) + 1.0
            )

    def score_documents(
        self,
        query: str,
        results: list[SearchResult],
    ) -> list[float]:
        """
        Compute normalized BM25 scores [0, 1] for each result, without mutating.

        Used by the Layer 2 hybrid fusion (score = λ·dense + (1-λ)·BM25).
        """
        query_tokens = self._tokenize(query)
        if not query_tokens or not self._idf:
            return [0.0] * len(results)

        scores = []
        for result in results:
            doc_tokens = self._tokenize(result.text)
            doc_len = len(doc_tokens)
            tf = defaultdict(int)
            for t in doc_tokens:
                tf[t] += 1

            bm25_score = 0.0
            for token in query_tokens:
                if token not in self._idf:
                    continue
                idf = self._idf[token]
                term_freq = tf[token]
                numerator = term_freq * (self.k1 + 1)
                denominator = term_freq + self.k1 * (
                    1 - self.b + self.b * doc_len / max(self._avg_doc_len, 0.001)
                )
                bm25_score += idf * numerator / max(denominator, 0.001)

            scores.append(_normalize_bm25(bm25_score))
        return scores

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
    ) -> list[SearchResult]:
        """
        Rerank search results using BM25 scores combined with original scores.

        Returns a new list with updated scores (original + BM25 combined).
        """
        query_tokens = self._tokenize(query)
        if not query_tokens or not self._idf:
            return results  # no reranking possible

        bm25_scores = self.score_documents(query, results)
        for result, bm in zip(results, bm25_scores):
            # Combine: 70% vector similarity + 30% BM25
            result.score = 0.7 * result.score + 0.3 * bm

        results.sort(key=lambda r: r.score, reverse=True)
        return results

    def _tokenize(self, text: str) -> list[str]:
        """Simple Chinese+English tokenizer: split on non-word characters."""
        # Keep Chinese characters, English words, digits
        tokens = re.findall(r"[一-鿿]+|[a-zA-Z]+|\d+", text.lower())
        # Also split Chinese bigrams for better matching
        bigrams = []
        for token in tokens:
            if re.match(r"^[一-鿿]+$", token):
                for i in range(len(token)):
                    bigrams.append(token[i:i+2])
        return tokens + bigrams


def _normalize_bm25(score: float, cap: float = 10.0) -> float:
    """Sigmoid-like normalization to [0, 1]."""
    if score <= 0:
        return 0.0
    return 2.0 / (1.0 + math.exp(-score / cap)) - 1.0


# ============================================================================
# Cross-Encoder Reranker
# ============================================================================

class CrossEncoderReranker:
    """
    Cross-encoder reranker using BGE-Reranker or similar models.
    More accurate than BM25 but adds GPU inference cost.

    Usage:
        reranker = CrossEncoderReranker()
        results = reranker.rerank(query, search_results)
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str = "auto",
    ):
        self.model_name = model_name
        self.device = device
        self._model = None

    @property
    def model(self):
        """Lazy-load the cross-encoder model."""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError:
                raise ImportError(
                    "sentence-transformers is required for CrossEncoder reranker. "
                    "pip install sentence-transformers"
                )
            self._model = CrossEncoder(
                self.model_name,
                device=self.device,
            )
        return self._model

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_k: int | None = None,
    ) -> list[SearchResult]:
        """
        Rerank results using cross-encoder scores.

        Args:
            query: Search query.
            results: Coarse retrieval results.
            top_k: Return only top K after reranking. None = return all.

        Returns:
            Reranked and optionally truncated results.
        """
        if not results:
            return results

        pairs = [(query, r.text) for r in results]
        scores = self.model.predict(pairs, show_progress_bar=False)

        for result, score in zip(results, scores):
            result.score = float(score)

        results.sort(key=lambda r: r.score, reverse=True)

        if top_k is not None:
            results = results[:top_k]

        return results
