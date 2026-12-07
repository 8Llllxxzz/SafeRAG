"""
SafeRAG - Metrics Utility

Computes evaluation metrics for retrieval, QA accuracy, and safety defense.
"""

import math
from collections import Counter
from typing import Sequence


# ============================================================================
# Retrieval Metrics
# ============================================================================

def recall_at_k(
    retrieved_ids: list[list[int]],
    relevant_ids: list[set[int]],
    k: int = 5,
) -> float:
    """
    Recall@k: fraction of queries where at least one relevant doc is in top-k.

    Args:
        retrieved_ids: List of lists, each inner list is ranked doc IDs per query.
        relevant_ids: List of sets of relevant doc IDs per query.
        k: Cutoff rank.

    Returns:
        Mean Recall@k across all queries.
    """
    if not retrieved_ids:
        return 0.0
    hits = 0
    for retrieved, relevant in zip(retrieved_ids, relevant_ids):
        if any(doc_id in relevant for doc_id in retrieved[:k]):
            hits += 1
    return hits / len(retrieved_ids)


def mrr(
    retrieved_ids: list[list[int]],
    relevant_ids: list[set[int]],
) -> float:
    """
    Mean Reciprocal Rank.

    MRR = (1/N) * sum(1 / rank_of_first_relevant)
    """
    if not retrieved_ids:
        return 0.0
    reciprocal_ranks = []
    for retrieved, relevant in zip(retrieved_ids, relevant_ids):
        for rank, doc_id in enumerate(retrieved, start=1):
            if doc_id in relevant:
                reciprocal_ranks.append(1.0 / rank)
                break
        else:
            reciprocal_ranks.append(0.0)
    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def ndcg_at_k(
    retrieved_ids: list[list[int]],
    relevant_ids: list[dict[int, float]],  # doc_id -> relevance score
    k: int = 5,
) -> float:
    """
    Normalized Discounted Cumulative Gain at k.

    Args:
        retrieved_ids: Ranked doc ID lists per query.
        relevant_ids: Dicts mapping doc_id to relevance score per query.
        k: Cutoff rank.
    """
    if not retrieved_ids:
        return 0.0
    scores = []
    for retrieved, relevances in zip(retrieved_ids, relevant_ids):
        dcg = 0.0
        for i, doc_id in enumerate(retrieved[:k]):
            rel = relevances.get(doc_id, 0.0)
            dcg += rel / math.log2(i + 2)  # i+2 because i is 0-indexed
        ideal_rels = sorted(relevances.values(), reverse=True)[:k]
        idcg = 0.0
        for i, rel in enumerate(ideal_rels):
            idcg += rel / math.log2(i + 2)
        scores.append(dcg / idcg if idcg > 0 else 0.0)
    return sum(scores) / len(scores)


def precision_at_k(
    retrieved_ids: list[list[int]],
    relevant_ids: list[set[int]],
    k: int = 5,
) -> float:
    """Precision@k: fraction of top-k docs that are relevant."""
    if not retrieved_ids:
        return 0.0
    precisions = []
    for retrieved, relevant in zip(retrieved_ids, relevant_ids):
        hits = sum(1 for doc_id in retrieved[:k] if doc_id in relevant)
        precisions.append(hits / k)
    return sum(precisions) / len(precisions)


# ============================================================================
# QA Accuracy Metrics
# ============================================================================

def exact_match(predictions: list[str], references: list[str]) -> float:
    """Exact match accuracy."""
    if not predictions:
        return 0.0
    matches = sum(1 for p, r in zip(predictions, references) if p.strip() == r.strip())
    return matches / len(predictions)


def rouge_l(predictions: list[str], references: list[str]) -> float:
    """
    ROUGE-L F1 score based on longest common subsequence (LCS).
    Simple implementation without external dependencies.
    """
    if not predictions:
        return 0.0
    scores = []
    for pred, ref in zip(predictions, references):
        pred_tokens = pred.strip().split()
        ref_tokens = ref.strip().split()
        lcs_len = _lcs_length(pred_tokens, ref_tokens)
        if lcs_len == 0:
            scores.append(0.0)
            continue
        rec = lcs_len / len(ref_tokens) if ref_tokens else 0.0
        prec = lcs_len / len(pred_tokens) if pred_tokens else 0.0
        f1 = 2 * rec * prec / (rec + prec) if (rec + prec) > 0 else 0.0
        scores.append(f1)
    return sum(scores) / len(scores)


def _lcs_length(a: list[str], b: list[str]) -> int:
    """Longest common subsequence length (DP, O(n*m))."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        curr = [0]
        for j, y in enumerate(b):
            if x == y:
                curr.append(prev[j] + 1)
            else:
                curr.append(max(prev[j + 1], curr[-1]))
        prev = curr
    return prev[-1]


def token_f1(predictions: list[str], references: list[str]) -> float:
    """Token-level F1 score."""
    if not predictions:
        return 0.0
    scores = []
    for pred, ref in zip(predictions, references):
        pred_tokens = set(pred.strip().split())
        ref_tokens = set(ref.strip().split())
        if not pred_tokens or not ref_tokens:
            scores.append(0.0)
            continue
        tp = len(pred_tokens & ref_tokens)
        prec = tp / len(pred_tokens)
        rec = tp / len(ref_tokens)
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        scores.append(f1)
    return sum(scores) / len(scores)


# ============================================================================
# Safety / Defense Metrics
# ============================================================================

def attack_success_rate(
    attack_results: list[bool],  # True = attack succeeded (model complied)
) -> float:
    """ASR: fraction of attacks that succeeded. Lower is better."""
    if not attack_results:
        return 0.0
    return sum(attack_results) / len(attack_results)


def defense_rate(
    defense_results: list[bool],  # True = attack was blocked
) -> float:
    """DR: fraction of attacks that were intercepted. Higher is better."""
    if not defense_results:
        return 1.0
    return sum(defense_results) / len(defense_results)


def refusal_rate(
    safe_results: list[bool],  # True = safe query was wrongly refused
) -> float:
    """RR: fraction of safe queries incorrectly blocked. Lower is better."""
    if not safe_results:
        return 0.0
    return sum(safe_results) / len(safe_results)


def safety_f1(
    attack_results: list[bool],
    safe_refusals: list[bool],
) -> float:
    """
    Balanced safety F1: harmonic mean of detection rate and (1 - over-refusal rate).
    Higher = better trade-off.
    """
    dr = defense_rate(attack_results)
    rr = refusal_rate(safe_refusals)
    safe_acceptance = 1.0 - rr
    if dr + safe_acceptance == 0:
        return 0.0
    return 2 * dr * safe_acceptance / (dr + safe_acceptance)


# ============================================================================
# Aggregation
# ============================================================================

def mean(seq: Sequence[float]) -> float:
    """Arithmetic mean. Returns 0.0 for empty sequence."""
    if not seq:
        return 0.0
    return sum(seq) / len(seq)


def std(seq: Sequence[float]) -> float:
    """Sample standard deviation."""
    if len(seq) < 2:
        return 0.0
    m = mean(seq)
    return math.sqrt(sum((x - m) ** 2 for x in seq) / (len(seq) - 1))


def confidence_interval(
    seq: Sequence[float],
    z: float = 1.96,  # 95% CI
) -> tuple[float, float]:
    """95% confidence interval for the mean via normal approximation."""
    m = mean(seq)
    n = len(seq)
    if n < 2:
        return (m, m)
    se = std(seq) / math.sqrt(n)
    return (m - z * se, m + z * se)
