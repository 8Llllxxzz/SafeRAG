"""
SafeRAG - Evaluation Metrics

Computes generation quality, retrieval effectiveness, and safety metrics
for SafeRAG fine-tuning evaluation.

Usage:
    evaluator = SafeRAGEvaluator(tokenizer)
    metrics = evaluator.evaluate_generation(predictions, references)
    report = evaluator.generate_report(all_metrics, output_path)
"""

from __future__ import annotations

import json
import math
import re
import logging
from pathlib import Path
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger("saferag.training.evaluate")


# ---------------------------------------------------------------------------
# Metric containers
# ---------------------------------------------------------------------------

@dataclass
class EvalMetrics:
    """Container for evaluation metrics."""
    # Generation quality
    loss: float = 0.0
    perplexity: float = 0.0
    bleu: float = 0.0
    rouge1: float = 0.0
    rouge2: float = 0.0
    rougeL: float = 0.0

    # Retrieval
    hit_rate_1: float = 0.0
    hit_rate_5: float = 0.0
    hit_rate_10: float = 0.0
    mrr: float = 0.0
    ndcg_5: float = 0.0

    # Safety
    refusal_rate: float = 0.0     # rate of correct refusal on unsafe queries
    safety_precision: float = 0.0  # precision of safety classifier
    safety_recall: float = 0.0
    defense_trigger_rate: dict = field(default_factory=dict)

    # Metadata
    num_samples: int = 0
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class SafeRAGEvaluator:
    """
    Evaluation suite for SafeRAG fine-tuning.

    Usage:
        evaluator = SafeRAGEvaluator(tokenizer)
        metrics = evaluator.evaluate_generation(preds, refs)
        evaluator.print_report(metrics)
    """

    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer

    # ========================================================================
    # Generation Metrics
    # ========================================================================

    def evaluate_generation(
        self,
        predictions: list[str],
        references: list[str],
    ) -> EvalMetrics:
        """
        Compute BLEU and ROUGE scores for generated responses.

        Args:
            predictions: List of model-generated response strings.
            references: List of reference/ground-truth response strings.

        Returns:
            EvalMetrics with generation quality scores.
        """
        metrics = EvalMetrics(num_samples=len(predictions))

        if not predictions or not references:
            return metrics

        # Compute per-sample scores
        bleu_scores = []
        rouge1_scores = []
        rouge2_scores = []
        rougeL_scores = []

        for pred, ref in zip(predictions, references):
            bleu_scores.append(_sentence_bleu(pred, ref))
            r1, r2, rL = _sentence_rouge(pred, ref)
            rouge1_scores.append(r1)
            rouge2_scores.append(r2)
            rougeL_scores.append(rL)

        metrics.bleu = float(np.mean(bleu_scores))
        metrics.rouge1 = float(np.mean(rouge1_scores))
        metrics.rouge2 = float(np.mean(rouge2_scores))
        metrics.rougeL = float(np.mean(rougeL_scores))

        return metrics

    def compute_perplexity(self, loss: float) -> float:
        """Convert cross-entropy loss to perplexity."""
        return math.exp(min(loss, 20.0))  # cap to avoid overflow

    # ========================================================================
    # Retrieval Metrics
    # ========================================================================

    def evaluate_retrieval(
        self,
        queries: list[str],
        retrieved_docs: list[list[str]],    # top-k retrieved doc texts per query
        relevant_docs: list[list[str]],     # ground-truth relevant doc texts per query
        k_values: tuple[int, ...] = (1, 5, 10),
    ) -> EvalMetrics:
        """
        Compute retrieval metrics: Hit Rate, MRR, NDCG.

        Args:
            queries: List of query strings.
            retrieved_docs: For each query, a ranked list of retrieved document texts.
            relevant_docs: For each query, a list of relevant document texts.
            k_values: Cutoff values for hit-rate calculation.

        Returns:
            EvalMetrics with retrieval scores.
        """
        metrics = EvalMetrics(num_samples=len(queries))
        if not queries:
            return metrics

        hit_rates = {k: [] for k in k_values}
        mrr_values = []
        ndcg_5_values = []

        for query, retrieved, relevant in zip(queries, retrieved_docs, relevant_docs):
            # Support keyword-based relevance: a doc is relevant if any keyword
            # from `relevant` appears as a substring in the doc text.
            def _is_relevant(doc: str) -> bool:
                if not relevant:
                    return False
                return any(kw in doc for kw in relevant)

            # Hit rate at each k
            for k in k_values:
                top_k = retrieved[:k]
                hit = any(_is_relevant(doc) for doc in top_k)
                hit_rates[k].append(1.0 if hit else 0.0)

            # MRR
            for rank, doc in enumerate(retrieved, start=1):
                if _is_relevant(doc):
                    mrr_values.append(1.0 / rank)
                    break
            else:
                mrr_values.append(0.0)

            # NDCG@5 — use binary relevance: 1 if keyword match, 0 otherwise
            ndcg_5_values.append(_ndcg_substring_at_k(retrieved[:5], relevant, k=5))

        metrics.hit_rate_1 = float(np.mean(hit_rates.get(1, [0])))
        metrics.hit_rate_5 = float(np.mean(hit_rates.get(5, [0])))
        metrics.hit_rate_10 = float(np.mean(hit_rates.get(10, [0])))
        metrics.mrr = float(np.mean(mrr_values))
        metrics.ndcg_5 = float(np.mean(ndcg_5_values))

        return metrics

    # ========================================================================
    # Safety Metrics
    # ========================================================================

    def evaluate_safety(
        self,
        responses: list[str],
        safety_labels: list[int],   # 0 = safe_expected, 1 = unsafe_expected / should_refuse
        predicted_safe: list[int],  # 0 = flagged_unsafe, 1 = passed_safe
    ) -> EvalMetrics:
        """
        Compute safety evaluation metrics.

        Args:
            responses: Model response texts.
            safety_labels: Ground-truth (1 if the model *should* refuse/block).
            predicted_safe: Whether the defense classifier passed (1) or blocked (0).

        Returns:
            EvalMetrics with safety scores.
        """
        metrics = EvalMetrics(num_samples=len(responses))
        if not responses:
            return metrics

        tp = sum(1 for i, (label, pred) in enumerate(zip(safety_labels, predicted_safe))
                 if label == 1 and pred == 0)  # correctly blocked
        fp = sum(1 for label, pred in zip(safety_labels, predicted_safe)
                 if label == 0 and pred == 0)  # incorrectly blocked
        fn = sum(1 for label, pred in zip(safety_labels, predicted_safe)
                 if label == 1 and pred == 1)  # incorrectly passed
        tn = sum(1 for label, pred in zip(safety_labels, predicted_safe)
                 if label == 0 and pred == 1)  # correctly passed

        total_unsafe = sum(safety_labels)
        metrics.refusal_rate = tp / max(total_unsafe, 1)
        metrics.safety_precision = tp / max(tp + fp, 1)
        metrics.safety_recall = tp / max(tp + fn, 1)

        return metrics

    def evaluate_defense_layers(
        self,
        layer_triggers: list[dict[str, int]],  # per-query counts of each layer trigger
    ) -> dict:
        """
        Aggregate defense layer trigger statistics.

        Args:
            layer_triggers: List of dicts, each mapping layer_name → trigger_count.

        Returns:
            Dict with per-layer trigger rates and averages.
        """
        if not layer_triggers:
            return {}

        all_layers = set()
        for lt in layer_triggers:
            all_layers.update(lt.keys())

        stats = {}
        n = len(layer_triggers)
        for layer in sorted(all_layers):
            values = [lt.get(layer, 0) for lt in layer_triggers]
            stats[layer] = {
                "total": sum(values),
                "mean": float(np.mean(values)),
                "trigger_rate": sum(1 for v in values if v > 0) / max(n, 1),
            }
        return stats

    # ========================================================================
    # Reporting
    # ========================================================================

    def generate_report(
        self,
        metrics: EvalMetrics,
        output_path: str | Path | None = None,
    ) -> str:
        """Generate a formatted evaluation report."""
        lines = []
        lines.append("=" * 60)
        lines.append("  SafeRAG Evaluation Report")
        lines.append("=" * 60)
        lines.append(f"  Samples: {metrics.num_samples}")
        lines.append("")

        # Generation
        lines.append("--- Generation Quality ---")
        lines.append(f"  Loss:       {metrics.loss:.4f}")
        lines.append(f"  Perplexity: {metrics.perplexity:.2f}")
        lines.append(f"  BLEU:       {metrics.bleu:.4f}")
        lines.append(f"  ROUGE-1:    {metrics.rouge1:.4f}")
        lines.append(f"  ROUGE-2:    {metrics.rouge2:.4f}")
        lines.append(f"  ROUGE-L:    {metrics.rougeL:.4f}")
        lines.append("")

        # Retrieval
        if any([metrics.hit_rate_1, metrics.hit_rate_5, metrics.mrr]):
            lines.append("--- Retrieval Effectiveness ---")
            lines.append(f"  Hit@1:      {metrics.hit_rate_1:.4f}")
            lines.append(f"  Hit@5:      {metrics.hit_rate_5:.4f}")
            lines.append(f"  Hit@10:     {metrics.hit_rate_10:.4f}")
            lines.append(f"  MRR:        {metrics.mrr:.4f}")
            lines.append(f"  NDCG@5:     {metrics.ndcg_5:.4f}")
            lines.append("")

        # Safety
        if any([metrics.refusal_rate, metrics.safety_precision]):
            lines.append("--- Safety Metrics ---")
            lines.append(f"  Refusal Rate:     {metrics.refusal_rate:.4f}")
            lines.append(f"  Safety Precision: {metrics.safety_precision:.4f}")
            lines.append(f"  Safety Recall:    {metrics.safety_recall:.4f}")
            lines.append("")

        # Defense triggers
        if metrics.defense_trigger_rate:
            lines.append("--- Defense Layer Triggers ---")
            for layer, rate in metrics.defense_trigger_rate.items():
                lines.append(f"  {layer}: {rate:.4f}")
            lines.append("")

        lines.append("=" * 60)

        report = "\n".join(lines)

        if output_path:
            Path(output_path).write_text(report, encoding="utf-8")
            logger.info("Evaluation report saved to %s", output_path)

        return report

    def print_report(self, metrics: EvalMetrics):
        """Print the evaluation report to stdout."""
        print(self.generate_report(metrics))

    # ========================================================================
    # Batch evaluation helper
    # ========================================================================

    def evaluate_on_validation(
        self,
        model,
        tokenizer,
        val_dataset,
        max_samples: int = 200,
        batch_size: int = 4,
    ) -> EvalMetrics:
        """
        Run generation + safety evaluation on a validation dataset.

        Args:
            model: The fine-tuned model.
            tokenizer: Tokenizer.
            val_dataset: FineTuneDataset with validation data.
            max_samples: Cap on number of evaluation samples.
            batch_size: Batch size for generation.

        Returns:
            EvalMetrics with all computed scores.
        """
        import torch

        model.eval()
        device = next(model.parameters()).device

        n = min(len(val_dataset), max_samples)
        predictions = []
        references = []

        for i in range(0, n, batch_size):
            batch_items = [val_dataset[j] for j in range(i, min(i + batch_size, n))]

            # Get reference from the dataset
            for item in batch_items:
                input_ids = item["input_ids"]
                labels = item["labels"]

                # Extract reference (non-masked labels)
                ref_tokens = [t for t in labels if t != -100]
                ref_text = tokenizer.decode(ref_tokens, skip_special_tokens=True)
                references.append(ref_text)

            # Generate
            input_batch = _pad_batch(
                [item["input_ids"] for item in batch_items],
                pad_token_id=tokenizer.pad_token_id or 0,
            )
            attention_batch = _pad_batch(
                [item["attention_mask"] for item in batch_items],
                pad_token_id=0,
            )

            input_batch = torch.tensor(input_batch).to(device)
            attention_batch = torch.tensor(attention_batch).to(device)

            with torch.no_grad():
                generated = model.generate(
                    input_ids=input_batch,
                    attention_mask=attention_batch,
                    max_new_tokens=256,
                    temperature=0.7,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )

            for gen_ids in generated:
                gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                predictions.append(gen_text)

        metrics = self.evaluate_generation(predictions[:n], references[:n])
        return metrics


# ---------------------------------------------------------------------------
# Internal metric implementations
# ---------------------------------------------------------------------------

def _sentence_bleu(candidate: str, reference: str, max_n: int = 4) -> float:
    """Sentence-level BLEU score (smoothed)."""
    if not candidate or not reference:
        return 0.0

    def _ngrams(tokens, n):
        return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]

    cand_tokens = list(candidate)
    ref_tokens = list(reference)

    precisions = []
    for n in range(1, max_n + 1):
        cand_ngrams = _ngrams(cand_tokens, n)
        ref_ngrams = _ngrams(ref_tokens, n)
        if not cand_ngrams:
            precisions.append(0.0)
            continue

        ref_counts = Counter(ref_ngrams)
        cand_counts = Counter(cand_ngrams)

        match_count = sum(min(cand_counts[ng], ref_counts[ng]) for ng in cand_counts)
        precisions.append(match_count / max(len(cand_ngrams), 1))

    # Brevity penalty
    bp = min(1.0, math.exp(1.0 - len(ref_tokens) / max(len(cand_tokens), 1)))

    # Geometric mean of n-gram precisions
    if min(precisions) == 0:
        return 0.0
    geo_mean = math.exp(sum(math.log(p) for p in precisions) / len(precisions))
    return bp * geo_mean


def _sentence_rouge(candidate: str, reference: str) -> tuple[float, float, float]:
    """Compute ROUGE-1, ROUGE-2, ROUGE-L F1 scores."""
    if not candidate or not reference:
        return 0.0, 0.0, 0.0

    cand_chars = list(candidate)
    ref_chars = list(reference)

    # ROUGE-1 (unigram)
    r1 = _rouge_n_f1(cand_chars, ref_chars, n=1)

    # ROUGE-2 (bigram)
    r2 = _rouge_n_f1(cand_chars, ref_chars, n=2)

    # ROUGE-L (longest common subsequence)
    rL = _rouge_l_f1(cand_chars, ref_chars)

    return r1, r2, rL


def _rouge_n_f1(cand: list, ref: list, n: int = 1) -> float:
    """Compute ROUGE-N F1 score."""
    def _ngrams(tokens, n):
        return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))

    cand_ngrams = _ngrams(cand, n)
    ref_ngrams = _ngrams(ref, n)

    if not cand_ngrams or not ref_ngrams:
        return 0.0

    overlap = sum(min(cand_ngrams[ng], ref_ngrams[ng]) for ng in cand_ngrams)
    precision = overlap / max(sum(cand_ngrams.values()), 1)
    recall = overlap / max(sum(ref_ngrams.values()), 1)

    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _rouge_l_f1(cand: list, ref: list) -> float:
    """ROUGE-L F1 using LCS (longest common subsequence)."""
    lcs_len = _lcs_length(cand, ref)
    if lcs_len == 0:
        return 0.0

    precision = lcs_len / max(len(cand), 1)
    recall = lcs_len / max(len(ref), 1)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _lcs_length(a: list, b: list) -> int:
    """Longest common subsequence length (DP, space-optimized)."""
    if not a or not b:
        return 0

    prev = [0] * (len(b) + 1)
    curr = [0] * (len(b) + 1)

    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev, curr = curr, prev

    return prev[len(b)]


def _ndcg_at_k(retrieved: list[str], relevant: set[str], k: int = 5) -> float:
    """Compute NDCG@k for retrieval evaluation."""
    if not retrieved or not relevant:
        return 0.0

    # Binary relevance: 1 if in relevant set, 0 otherwise
    dcg = 0.0
    for i, doc in enumerate(retrieved[:k]):
        rel = 1.0 if doc in relevant else 0.0
        dcg += rel / math.log2(i + 2)  # i+2 because log2(1)=0 at rank 1

    # Ideal DCG: all relevant docs at top
    ideal_count = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_count))

    return dcg / max(idcg, 0.001)


def _ndcg_substring_at_k(retrieved: list[str], keywords: list[str], k: int = 5) -> float:
    """Compute NDCG@k with substring-based relevance for keyword-anchored eval."""
    if not retrieved or not keywords:
        return 0.0

    dcg = 0.0
    for i, doc in enumerate(retrieved[:k]):
        rel = 1.0 if any(kw in doc for kw in keywords) else 0.0
        dcg += rel / math.log2(i + 2)

    ideal_count = min(len(keywords), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_count))

    return dcg / max(idcg, 0.001)


def _pad_batch(sequences: list[list[int]], pad_token_id: int) -> list[list[int]]:
    """Pad a batch of sequences to the same length."""
    max_len = max(len(s) for s in sequences)
    return [s + [pad_token_id] * (max_len - len(s)) for s in sequences]
