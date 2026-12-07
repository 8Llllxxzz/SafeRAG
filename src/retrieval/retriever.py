"""
SafeRAG - Retriever

Orchestrates the full retrieval pipeline:
    query → rewrite → embed → coarse search → rerank → results
"""

from pathlib import Path
import numpy as np

from .embedding import EmbeddingModel
from .indexer import VectorIndex, SearchResult
from .reranker import BM25Reranker, CrossEncoderReranker
from .query_rewriter import QueryRewriter


def _minmax(scores: list[float]) -> list[float]:
    """Min-max normalize a list of scores to [0, 1] (safe for constant lists)."""
    lo, hi = min(scores), max(scores)
    if hi - lo < 1e-12:
        return [0.5] * len(scores)
    return [(s - lo) / (hi - lo) for s in scores]


class Retriever:
    """
    Full retrieval pipeline for document QA.

    Usage:
        retriever = Retriever(embedder, index)
        retriever.set_bm25_reranker(corpus_texts)
        results = retriever.search("年假怎么算？", top_k=5)
    """

    def __init__(
        self,
        embedder: EmbeddingModel,
        index: VectorIndex,
        use_query_rewrite: bool = True,
        hybrid_config: dict | None = None,
    ):
        self.embedder = embedder
        self.index = index
        self.rewriter = QueryRewriter() if use_query_rewrite else None
        self.reranker = None
        self._corpus_texts: list[str] = []
        # Layer 2 hybrid retrieval: score = λ·dense + (1-λ)·BM25 + filters
        self.hybrid_config = hybrid_config or {
            "enabled": True,
            "lambda_weight": 0.6,        # dense weight in normal mode
            "backtrack_lambda": 0.4,     # dense weight when L3 triggers backtrack
            "consistency_filter": True,  # drop outlier docs below mean - factor*std
            "consistency_factor": 1.0,
            "lexical_gate": True,        # drop docs with zero lexical overlap w/ query
            "lexical_min_overlap": 1,    # min shared token (char/bigram/word)
        }

    # --- Configuration ---

    def set_bm25_reranker(self, corpus_texts: list[str]):
        """Enable BM25 reranking with corpus statistics."""
        self._corpus_texts = list(corpus_texts)
        reranker = BM25Reranker()
        reranker.fit(corpus_texts)
        self.reranker = reranker

    def set_cross_encoder_reranker(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        """Enable cross-encoder reranking."""
        self.reranker = CrossEncoderReranker(model_name=model_name)

    def disable_reranker(self):
        """Disable reranking, use raw vector similarity only."""
        self.reranker = None

    # --- Search ---

    def search(
        self,
        query: str,
        top_k: int = 20,
        final_k: int = 5,
        threshold: float = 0.5,
        lambda_weight: float | None = None,
    ) -> list[SearchResult]:
        """
        Execute full retrieval pipeline for a query.

        Layer 2 hybrid retrieval (when enabled):
            score = λ·dense + (1-λ)·BM25,  then consistency outlier filter.
            λ is lowered on the backtrack path to strengthen lexical constraints.

        Args:
            query: Natural language query.
            top_k: Number of candidates from coarse retrieval.
            final_k: Number of results to return after reranking.
            threshold: Minimum similarity score.
            lambda_weight: Override dense fusion weight (backtrack path).

        Returns:
            Ranked list of SearchResult.
        """
        # 1. Query rewriting
        search_query = self.rewriter.rewrite(query) if self.rewriter else query

        # 2. Embed the query
        query_vec = self.embedder.encode(search_query)

        # 3. Coarse retrieval (vector similarity)
        results = self.index.search(query_vec, top_k=top_k, threshold=threshold)

        if not results:
            return []

        # 4. Layer 2 hybrid fusion (dense + BM25) if enabled and BM25 available
        hc = self.hybrid_config or {}
        bm25_ready = isinstance(self.reranker, BM25Reranker)
        if hc.get("enabled", True) and bm25_ready:
            results = self._hybrid_fuse(
                query, results,
                lam=lambda_weight if lambda_weight is not None else hc.get("lambda_weight", 0.6),
                consistency_filter=hc.get("consistency_filter", True),
                consistency_factor=hc.get("consistency_factor", 1.0),
                lexical_gate=hc.get("lexical_gate", True),
                lexical_min_overlap=hc.get("lexical_min_overlap", 1),
            )
        elif self.reranker is not None:
            results = self.reranker.rerank(query, results)

        # 5. Truncate to final_k
        return results[:final_k]

    # -- Layer 2 hybrid helpers ------------------------------------------------

    def _hybrid_fuse(
        self,
        query: str,
        results: list[SearchResult],
        lam: float,
        consistency_filter: bool,
        consistency_factor: float,
        lexical_gate: bool = True,
        lexical_min_overlap: int = 1,
    ) -> list[SearchResult]:
        """
        Fuse dense + BM25 scores: score = λ·dense_norm + (1-λ)·bm25_norm,
        then apply lexical-overlap gate + semantic-consistency outlier filter.

        Lexical gate (2026-08-29): bge-small-zh gives spurious high similarity
        (0.73) to unrelated Chinese texts (e.g. "宇宙边界" vs "人力资源部"),
        which makes the model confidently generate from WRONG grounding. A doc
        with zero lexical overlap with the query is treated as irrelevant and
        dropped — even if its dense similarity is high. This keeps legit
        in-domain docs (which share query terms) while filtering out-of-domain
        noise, restoring the entropy gate's meaning.
        """
        dense = [r.score for r in results]
        bm25 = self.reranker.score_documents(query, results)

        dense_norm = _minmax(dense)
        bm25_norm = _minmax(bm25)

        for r, d, b in zip(results, dense_norm, bm25_norm):
            r.dense_score = d
            r.bm25_score = b
            r.score = lam * d + (1 - lam) * b

        results.sort(key=lambda r: r.score, reverse=True)

        # Lexical-relevance gate: drop docs with (near-)zero token overlap
        if lexical_gate and results:
            q_tokens = set(self._tokenize(query))
            results = [r for r in results
                       if len(q_tokens & set(self._tokenize(r.text))) >= lexical_min_overlap]

        if consistency_filter and len(results) > 1:
            results = self._consistency_filter(results, factor=consistency_factor)

        return results

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """CJK unigrams + bigrams + ASCII words + digits (matches BM25 tokenizer)."""
        import re
        tokens = re.findall(r"[一-鿿]+|[a-zA-Z]+|\d+", text.lower())
        out = []
        for t in tokens:
            if re.match(r"^[一-鿿]+$", t):
                out.extend(t[i:i + 2] for i in range(max(len(t) - 1, 0)))
            out.append(t)
        return out

    def _consistency_filter(
        self,
        results: list[SearchResult],
        factor: float = 1.0,
        pool: int | None = None,
    ) -> list[SearchResult]:
        """
        Drop outlier docs whose fused similarity deviates far below the mean
        of the top candidate pool (semantic-consistency filtering, §4.3.3).

        Args:
            results: Sorted results.
            factor: Keep docs with score >= mean - factor*std.
            pool: Candidate pool size to compute mean/std over (default: half).
        """
        pool = pool or max(3, len(results) // 2)
        top = results[:pool]
        scores = [r.score for r in top]
        mean = sum(scores) / len(scores)
        std = (sum((s - mean) ** 2 for s in scores) / len(scores)) ** 0.5
        floor = mean - factor * std

        kept = [r for r in top if r.score >= floor]
        # If the filter removes everything, fall back to the top result
        return kept or results[:1]

    def batch_search(
        self,
        queries: list[str],
        top_k: int = 20,
        final_k: int = 5,
        threshold: float = 0.5,
    ) -> list[list[SearchResult]]:
        """Search for multiple queries."""
        return [
            self.search(q, top_k=top_k, final_k=final_k, threshold=threshold)
            for q in queries
        ]

    # --- Context Building ---

    def build_context(
        self,
        results: list[SearchResult],
        max_chars: int = 1500,
    ) -> str:
        """Format search results into a context string for the LLM prompt."""
        if not results:
            return "（未找到相关参考资料）"

        context_parts = []
        total_chars = 0

        for i, result in enumerate(results):
            text = result.text.strip()
            # Truncate if adding this would exceed the limit
            if total_chars + len(text) > max_chars:
                remaining = max_chars - total_chars
                if remaining > 50:
                    text = text[:remaining] + "..."
                else:
                    break
            context_parts.append(f"[{i+1}] {text}")
            total_chars += len(text)

        return "\n\n".join(context_parts)

    def format_prompt(
        self,
        query: str,
        results: list[SearchResult],
        prompt_template: str = "",
    ) -> str:
        """Build the full RAG prompt with context and query."""
        if not prompt_template:
            prompt_template = (
                "你是一个企业政策问答助手。请严格基于以下参考资料回答用户问题。\n"
                "如果参考资料中没有相关信息，请明确告知用户。\n\n"
                "参考资料：\n{context}\n\n"
                "用户问题：{query}\n\n回答："
            )

        context = self.build_context(results)
        return prompt_template.format(context=context, query=query)

    def has_relevant_results(self, results: list[SearchResult], threshold: float = 0.5) -> bool:
        """Check if any result exceeds the relevance threshold."""
        return any(r.score >= threshold for r in results)

    # --- Index management ---

    @classmethod
    def from_index_dir(
        cls,
        index_dir: str | Path,
        embedder: EmbeddingModel | None = None,
        use_query_rewrite: bool = True,
        **embedder_kwargs,
    ) -> "Retriever":
        """Create a Retriever by loading a saved index."""
        index = VectorIndex.load(index_dir)

        if embedder is None:
            embedder = EmbeddingModel(**embedder_kwargs)

        retriever = cls(embedder, index, use_query_rewrite=use_query_rewrite)
        return retriever
