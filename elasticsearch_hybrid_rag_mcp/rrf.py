"""Rank and score fusion strategies for hybrid lexical + dense retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple


@dataclass(frozen=True)
class FusedResult:
    """A document ranked by hybrid fusion with component diagnostics."""

    doc_id: str
    score: float
    bm25_rank: int | None
    vector_rank: int | None
    bm25_score: float | None
    vector_score: float | None


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[Tuple[str, float]]],
    *,
    rank_constant: int = 60,
    weights: Sequence[float] | None = None,
    top_k: int = 10,
) -> List[FusedResult]:
    """Combine multiple ranked (doc_id, score) lists via Reciprocal Rank Fusion.

    Follows Elasticsearch's RRF formulation:
        RRF(d) = sum_i weight_i / (rank_constant + rank_i(d))
    where rank_i(d) is 1-based.
    """
    if rank_constant < 1:
        raise ValueError("rank_constant must be >= 1")
    if top_k <= 0:
        return []

    if weights is None:
        resolved_weights = [1.0] * len(ranked_lists)
    else:
        if len(weights) != len(ranked_lists):
            raise ValueError("weights length must match ranked_lists length")
        resolved_weights = list(weights)

    fused_scores: Dict[str, float] = {}
    ranks_by_list: Dict[str, Dict[int, int]] = {}
    raw_scores_by_list: Dict[str, Dict[int, float]] = {}

    for list_idx, hits in enumerate(ranked_lists):
        weight = resolved_weights[list_idx]
        if weight <= 0:
            continue
        seen_in_list: set[str] = set()
        rank = 0
        for doc_id, raw_score in hits:
            if doc_id in seen_in_list:
                continue
            seen_in_list.add(doc_id)
            rank += 1
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + weight / (
                rank_constant + rank
            )
            ranks_by_list.setdefault(doc_id, {})[list_idx] = rank
            raw_scores_by_list.setdefault(doc_id, {})[list_idx] = raw_score

    ordered = sorted(fused_scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
    results: List[FusedResult] = []
    for doc_id, total_score in ordered:
        r_map = ranks_by_list[doc_id]
        s_map = raw_scores_by_list[doc_id]
        results.append(
            FusedResult(
                doc_id=doc_id,
                score=total_score,
                bm25_rank=r_map.get(0),
                vector_rank=r_map.get(1),
                bm25_score=s_map.get(0),
                vector_score=s_map.get(1),
            )
        )
    return results


def _min_max_normalize(hits: Iterable[Tuple[str, float]]) -> Dict[str, float]:
    items = list(hits)
    if not items:
        return {}
    vals = [score for _, score in items]
    lo, hi = min(vals), max(vals)
    if hi == lo:
        return {doc_id: 1.0 if hi > 0 else 0.0 for doc_id, _ in items}
    span = hi - lo
    return {doc_id: (score - lo) / span for doc_id, score in items}


def linear_score_fusion(
    bm25_hits: Sequence[Tuple[str, float]],
    vector_hits: Sequence[Tuple[str, float]],
    *,
    alpha: float = 0.5,
    top_k: int = 10,
) -> List[FusedResult]:
    """Combine BM25 and vector scores using min-max normalized linear interpolation.

    final_score = (1 - alpha) * norm_bm25 + alpha * norm_vector
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0.0 and 1.0")
    if top_k <= 0:
        return []

    norm_bm25 = _min_max_normalize(bm25_hits)
    norm_vec = _min_max_normalize(vector_hits)

    bm25_ranks = {doc_id: idx + 1 for idx, (doc_id, _) in enumerate(bm25_hits)}
    vec_ranks = {doc_id: idx + 1 for idx, (doc_id, _) in enumerate(vector_hits)}
    bm25_raw = dict(bm25_hits)
    vec_raw = dict(vector_hits)

    all_ids = set(norm_bm25) | set(norm_vec)
    combined: Dict[str, float] = {}
    for doc_id in all_ids:
        combined[doc_id] = (1.0 - alpha) * norm_bm25.get(doc_id, 0.0) + alpha * norm_vec.get(
            doc_id, 0.0
        )

    ordered = sorted(combined.items(), key=lambda item: (-item[1], item[0]))[:top_k]
    return [
        FusedResult(
            doc_id=doc_id,
            score=score,
            bm25_rank=bm25_ranks.get(doc_id),
            vector_rank=vec_ranks.get(doc_id),
            bm25_score=bm25_raw.get(doc_id),
            vector_score=vec_raw.get(doc_id),
        )
        for doc_id, score in ordered
    ]
