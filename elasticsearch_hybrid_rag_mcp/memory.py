"""Enterprise Agent Memory built on top of the Hybrid BM25 + Vector store."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from .es_client import InMemoryHybridStore, SearchHit, utc_now_iso

MemoryType = Literal["episodic", "semantic", "procedural", "working"]


@dataclass(frozen=True)
class MemoryRecallResult:
    """Memory item scored by hybrid relevance, recency decay, and importance."""

    memory_id: str
    agent_id: str
    memory_type: str
    content: str
    summary: str
    importance: float
    hybrid_score: float
    recency_score: float
    final_score: float
    tags: List[str]
    created_at: str
    session_id: Optional[str] = None


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def compute_recency_decay(
    created_at_iso: str,
    *,
    now: Optional[datetime] = None,
    half_life_hours: float = 168.0,
) -> float:
    """Exponential time-decay score in (0, 1] with configurable half-life."""
    if half_life_hours <= 0:
        return 1.0
    ref_now = now or datetime.now(timezone.utc)
    created = _parse_iso(created_at_iso)
    age_hours = max(0.0, (ref_now - created).total_seconds() / 3600.0)
    return math.exp(-math.log(2.0) * (age_hours / half_life_hours))


class AgentMemoryManager:
    """Manages long-term & working memory for enterprise AI agents."""

    def __init__(
        self,
        store: InMemoryHybridStore,
        *,
        namespace_prefix: str = "memory",
        recency_half_life_hours: float = 168.0,
    ) -> None:
        self.store = store
        self.namespace_prefix = namespace_prefix
        self.recency_half_life_hours = recency_half_life_hours

    def _namespace(self, agent_id: str) -> str:
        return f"{self.namespace_prefix}:{agent_id}"

    def store_memory(
        self,
        agent_id: str,
        content: str,
        *,
        memory_type: MemoryType = "episodic",
        summary: Optional[str] = None,
        importance: float = 0.5,
        tags: Optional[List[str]] = None,
        session_id: Optional[str] = None,
        memory_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Persist an agent memory record and return its memory_id."""
        if not 0.0 <= importance <= 1.0:
            raise ValueError("importance must be between 0.0 and 1.0")
        if not content.strip():
            raise ValueError("memory content must not be empty")

        mid = memory_id or f"mem-{uuid.uuid4().hex[:12]}"
        resolved_summary = summary.strip() if summary else content.strip()[:120]
        meta = dict(metadata or {})
        meta.update(
            {
                "record_kind": "agent_memory",
                "agent_id": agent_id,
                "memory_type": memory_type,
                "importance": float(importance),
                "tags": list(tags or []),
                "session_id": session_id,
                "summary": resolved_summary,
                "recorded_at": utc_now_iso(),
            }
        )
        self.store.upsert(
            doc_id=mid,
            title=resolved_summary,
            content=content,
            namespace=self._namespace(agent_id),
            metadata=meta,
        )
        return mid

    def recall(
        self,
        agent_id: str,
        query: str,
        *,
        top_k: int = 5,
        memory_type: Optional[MemoryType] = None,
        session_id: Optional[str] = None,
        min_importance: float = 0.0,
        recency_weight: float = 0.2,
        importance_weight: float = 0.2,
        now: Optional[datetime] = None,
    ) -> List[MemoryRecallResult]:
        """Recall relevant memories combining hybrid RRF, recency, and importance."""
        if top_k <= 0 or not query.strip():
            return []

        filters: Dict[str, Any] = {"record_kind": "agent_memory"}
        if memory_type is not None:
            filters["memory_type"] = memory_type
        if session_id is not None:
            filters["session_id"] = session_id

        raw_hits: List[SearchHit] = self.store.search(
            query,
            top_k=max(top_k * 3, 15),
            mode="hybrid",
            namespace=self._namespace(agent_id),
            filters=filters,
        )
        if not raw_hits:
            return []

        max_hybrid = max(h.score for h in raw_hits) or 1.0
        relevance_weight = max(0.0, 1.0 - recency_weight - importance_weight)
        results: List[MemoryRecallResult] = []

        for hit in raw_hits:
            importance = float(hit.metadata.get("importance", 0.5))
            if importance < min_importance:
                continue
            created_at = str(hit.metadata.get("recorded_at") or utc_now_iso())
            recency = compute_recency_decay(
                created_at,
                now=now,
                half_life_hours=self.recency_half_life_hours,
            )
            norm_hybrid = hit.score / max_hybrid
            final_score = (
                relevance_weight * norm_hybrid
                + recency_weight * recency
                + importance_weight * importance
            )
            results.append(
                MemoryRecallResult(
                    memory_id=hit.doc_id,
                    agent_id=agent_id,
                    memory_type=str(hit.metadata.get("memory_type", "episodic")),
                    content=hit.content,
                    summary=str(hit.metadata.get("summary", hit.title)),
                    importance=importance,
                    hybrid_score=hit.score,
                    recency_score=recency,
                    final_score=final_score,
                    tags=list(hit.metadata.get("tags", [])),
                    created_at=created_at,
                    session_id=hit.metadata.get("session_id"),
                )
            )

        results.sort(key=lambda r: (-r.final_score, r.memory_id))
        return results[:top_k]

    def forget(self, memory_id: str) -> bool:
        """Delete a stored memory by ID."""
        return self.store.delete(memory_id)
