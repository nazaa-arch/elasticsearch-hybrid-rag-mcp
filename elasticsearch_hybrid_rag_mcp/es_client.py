"""Hybrid document store and Elasticsearch 8/9 REST client (stdlib-only)."""

from __future__ import annotations

import base64
import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from .bm25 import BM25Index
from .embeddings import Embedder, HashedDenseEmbedder, cosine_similarity
from .rrf import FusedResult, linear_score_fusion, reciprocal_rank_fusion

SearchMode = Literal["hybrid", "bm25", "vector"]
FusionMethod = Literal["rrf", "linear"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Document:
    """Enterprise knowledge document or memory record."""

    doc_id: str
    title: str
    content: str
    namespace: str = "default"
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: List[float] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    @property
    def searchable_text(self) -> str:
        tags = self.metadata.get("tags", [])
        tag_str = " ".join(str(t) for t in tags) if isinstance(tags, list) else str(tags)
        parts = [self.title, self.title, self.content, tag_str]
        return "\n".join(p for p in parts if p)


@dataclass(frozen=True)
class SearchHit:
    """Unified hybrid search result."""

    doc_id: str
    title: str
    content: str
    namespace: str
    score: float
    metadata: Dict[str, Any]
    bm25_rank: Optional[int] = None
    vector_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    vector_score: Optional[float] = None


def _matches_filters(doc: Document, filters: Optional[Dict[str, Any]]) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        if key == "namespace":
            if doc.namespace != expected:
                return False
            continue
        actual = doc.metadata.get(key)
        if isinstance(expected, list):
            if isinstance(actual, list):
                if not any(item in actual for item in expected):
                    return False
            elif actual not in expected:
                return False
        else:
            if isinstance(actual, list):
                if expected not in actual:
                    return False
            elif actual != expected:
                return False
    return True


class InMemoryHybridStore:
    """Local hybrid BM25 + dense vector store with optional JSON file persistence.

    Emulates Elasticsearch's hybrid search pipeline (BM25 lexical scoring +
    dense cosine kNN + Reciprocal Rank Fusion) with zero external dependencies.
    """

    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        store_path: Optional[str | Path] = None,
    ) -> None:
        self.embedder: Embedder = embedder or HashedDenseEmbedder(dimensions=128)
        self.store_path = Path(store_path) if store_path else None
        self._docs: Dict[str, Document] = {}
        self._bm25 = BM25Index()
        if self.store_path and self.store_path.exists():
            self.load(self.store_path)

    def __len__(self) -> int:
        return len(self._docs)

    def upsert(
        self,
        doc_id: str,
        title: str,
        content: str,
        *,
        namespace: str = "default",
        metadata: Optional[Dict[str, Any]] = None,
        embedding: Optional[Sequence[float]] = None,
    ) -> Document:
        now = utc_now_iso()
        existing = self._docs.get(doc_id)
        created_at = existing.created_at if existing else now
        doc_meta = dict(metadata or {})
        doc = Document(
            doc_id=doc_id,
            title=title,
            content=content,
            namespace=namespace,
            metadata=doc_meta,
            created_at=created_at,
            updated_at=now,
        )
        if embedding is not None:
            vec = list(embedding)
            if len(vec) != self.embedder.dimensions:
                raise ValueError(
                    f"Embedding dimension {len(vec)} != expected {self.embedder.dimensions}"
                )
            doc.embedding = vec
        else:
            doc.embedding = self.embedder.embed(doc.searchable_text)

        self._docs[doc_id] = doc
        self._bm25.add(doc_id, doc.searchable_text)
        self._maybe_save()
        return doc

    def get(self, doc_id: str) -> Optional[Document]:
        return self._docs.get(doc_id)

    def delete(self, doc_id: str) -> bool:
        removed = self._docs.pop(doc_id, None) is not None
        self._bm25.remove(doc_id)
        if removed:
            self._maybe_save()
        return removed

    def list_documents(
        self,
        *,
        namespace: Optional[str] = None,
        limit: int = 100,
    ) -> List[Document]:
        docs = [
            d
            for d in self._docs.values()
            if namespace is None or d.namespace == namespace
        ]
        docs.sort(key=lambda d: d.updated_at, reverse=True)
        return docs[:limit]

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: SearchMode = "hybrid",
        fusion: FusionMethod = "rrf",
        alpha: float = 0.5,
        rank_constant: int = 60,
        namespace: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None,
        candidate_multiplier: int = 4,
    ) -> List[SearchHit]:
        if top_k <= 0 or not query.strip() or not self._docs:
            return []

        merged_filters = dict(filters or {})
        if namespace is not None:
            merged_filters["namespace"] = namespace

        candidate_ids = [
            doc_id
            for doc_id, doc in self._docs.items()
            if _matches_filters(doc, merged_filters)
        ]
        if not candidate_ids:
            return []

        window_size = max(top_k * candidate_multiplier, 20)

        bm25_pairs: List[Tuple[str, float]] = []
        if mode in ("hybrid", "bm25"):
            bm25_hits = self._bm25.search(
                query, top_k=window_size, candidate_ids=candidate_ids
            )
            bm25_pairs = [(h.doc_id, h.score) for h in bm25_hits]

        vector_pairs: List[Tuple[str, float]] = []
        if mode in ("hybrid", "vector"):
            q_vec = self.embedder.embed(query)
            scored_vec: List[Tuple[str, float]] = []
            for doc_id in candidate_ids:
                doc = self._docs[doc_id]
                sim = cosine_similarity(q_vec, doc.embedding)
                if sim > 0.0:
                    scored_vec.append((doc_id, sim))
            scored_vec.sort(key=lambda item: (-item[1], item[0]))
            vector_pairs = scored_vec[:window_size]

        if mode == "bm25":
            return [
                self._to_hit(
                    doc_id,
                    score=score,
                    bm25_rank=idx + 1,
                    bm25_score=score,
                )
                for idx, (doc_id, score) in enumerate(bm25_pairs[:top_k])
            ]

        if mode == "vector":
            return [
                self._to_hit(
                    doc_id,
                    score=score,
                    vector_rank=idx + 1,
                    vector_score=score,
                )
                for idx, (doc_id, score) in enumerate(vector_pairs[:top_k])
            ]

        fused: List[FusedResult]
        if fusion == "linear":
            fused = linear_score_fusion(
                bm25_pairs, vector_pairs, alpha=alpha, top_k=top_k
            )
        else:
            fused = reciprocal_rank_fusion(
                [bm25_pairs, vector_pairs],
                rank_constant=rank_constant,
                weights=[1.0 - alpha if alpha != 0.5 else 1.0, alpha if alpha != 0.5 else 1.0],
                top_k=top_k,
            )

        return [
            self._to_hit(
                f.doc_id,
                score=f.score,
                bm25_rank=f.bm25_rank,
                vector_rank=f.vector_rank,
                bm25_score=f.bm25_score,
                vector_score=f.vector_score,
            )
            for f in fused
        ]

    def _to_hit(
        self,
        doc_id: str,
        *,
        score: float,
        bm25_rank: Optional[int] = None,
        vector_rank: Optional[int] = None,
        bm25_score: Optional[float] = None,
        vector_score: Optional[float] = None,
    ) -> SearchHit:
        doc = self._docs[doc_id]
        return SearchHit(
            doc_id=doc.doc_id,
            title=doc.title,
            content=doc.content,
            namespace=doc.namespace,
            score=score,
            metadata=dict(doc.metadata),
            bm25_rank=bm25_rank,
            vector_rank=vector_rank,
            bm25_score=bm25_score,
            vector_score=vector_score,
        )

    def stats(self) -> Dict[str, Any]:
        namespaces: Dict[str, int] = {}
        for doc in self._docs.values():
            namespaces[doc.namespace] = namespaces.get(doc.namespace, 0) + 1
        return {
            "backend": "in_memory_hybrid",
            "document_count": len(self._docs),
            "vector_dimensions": self.embedder.dimensions,
            "avg_bm25_doc_length": round(self._bm25.avg_doc_length, 2),
            "namespaces": namespaces,
            "store_path": str(self.store_path) if self.store_path else None,
        }

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "dimensions": self.embedder.dimensions,
            "documents": [asdict(doc) for doc in self._docs.values()],
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self, path: str | Path) -> int:
        source = Path(path)
        data = json.loads(source.read_text(encoding="utf-8"))
        self._docs.clear()
        self._bm25 = BM25Index()
        count = 0
        for item in data.get("documents", []):
            doc = Document(**item)
            if not doc.embedding:
                doc.embedding = self.embedder.embed(doc.searchable_text)
            self._docs[doc.doc_id] = doc
            self._bm25.add(doc.doc_id, doc.searchable_text)
            count += 1
        return count

    def _maybe_save(self) -> None:
        if self.store_path is not None:
            self.save(self.store_path)


class ElasticsearchRESTClient:
    """Zero-dependency Elasticsearch 8.x/9.x REST client using urllib.request.

    Builds native Elasticsearch hybrid search payloads using `retriever` (RRF)
    or classic `query` + `knn` with client-side RRF fallback.
    """

    def __init__(
        self,
        base_url: str,
        *,
        index: str = "enterprise-knowledge",
        api_key: Optional[str] = None,
        username: Optional[str] = None,
        password: Optional[str] = None,
        embedder: Optional[Embedder] = None,
        timeout_s: float = 15.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.index = index
        self.api_key = api_key
        self.username = username
        self.password = password
        self.embedder: Embedder = embedder or HashedDenseEmbedder(dimensions=128)
        self.timeout_s = timeout_s

    def _headers(self) -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"ApiKey {self.api_key}"
        elif self.username and self.password is not None:
            token = base64.b64encode(
                f"{self.username}:{self.password}".encode("utf-8")
            ).decode("ascii")
            headers["Authorization"] = f"Basic {token}"
        return headers

    def _request(
        self,
        method: str,
        path: str,
        body: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            url, data=data, headers=self._headers(), method=method
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Elasticsearch HTTP {exc.code} on {method} {path}: {detail}"
            ) from exc

    def ensure_index(self) -> Dict[str, Any]:
        """Create the hybrid BM25 + dense_vector index mapping if missing."""
        mapping = {
            "mappings": {
                "properties": {
                    "doc_id": {"type": "keyword"},
                    "title": {"type": "text", "analyzer": "standard"},
                    "content": {"type": "text", "analyzer": "standard"},
                    "namespace": {"type": "keyword"},
                    "metadata": {"type": "object", "enabled": True},
                    "embedding": {
                        "type": "dense_vector",
                        "dims": self.embedder.dimensions,
                        "index": True,
                        "similarity": "cosine",
                    },
                    "created_at": {"type": "date"},
                    "updated_at": {"type": "date"},
                }
            }
        }
        try:
            return self._request("PUT", f"/{urllib.parse.quote(self.index)}", mapping)
        except RuntimeError as exc:
            if "resource_already_exists_exception" in str(exc):
                return {"acknowledged": True, "already_exists": True}
            raise

    def build_rrf_search_body(
        self,
        query: str,
        *,
        top_k: int = 5,
        rank_constant: int = 60,
        rank_window_size: int = 50,
        namespace: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build an Elasticsearch 8.14+/9.x native `retriever.rrf` hybrid search body."""
        query_vector = self.embedder.embed(query)
        filter_clauses: List[Dict[str, Any]] = []
        if namespace is not None:
            filter_clauses.append({"term": {"namespace": namespace}})

        bm25_query: Dict[str, Any] = {
            "bool": {
                "must": [
                    {
                        "multi_match": {
                            "query": query,
                            "fields": ["title^2", "content"],
                        }
                    }
                ],
                "filter": filter_clauses,
            }
        }
        knn_clause: Dict[str, Any] = {
            "field": "embedding",
            "query_vector": query_vector,
            "k": rank_window_size,
            "num_candidates": max(rank_window_size * 2, 100),
        }
        if filter_clauses:
            knn_clause["filter"] = filter_clauses

        return {
            "size": top_k,
            "retriever": {
                "rrf": {
                    "retrievers": [
                        {"standard": {"query": bm25_query}},
                        {"knn": knn_clause},
                    ],
                    "rank_window_size": rank_window_size,
                    "rank_constant": rank_constant,
                }
            },
        }

    def upsert(
        self,
        doc_id: str,
        title: str,
        content: str,
        *,
        namespace: str = "default",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        vec = self.embedder.embed(f"{title}\n{content}")
        doc_body = {
            "doc_id": doc_id,
            "title": title,
            "content": content,
            "namespace": namespace,
            "metadata": metadata or {},
            "embedding": vec,
            "created_at": now,
            "updated_at": now,
        }
        return self._request(
            "PUT",
            f"/{urllib.parse.quote(self.index)}/_doc/{urllib.parse.quote(doc_id)}?refresh=wait_for",
            doc_body,
        )

    def delete(self, doc_id: str) -> bool:
        try:
            self._request(
                "DELETE",
                f"/{urllib.parse.quote(self.index)}/_doc/{urllib.parse.quote(doc_id)}?refresh=wait_for",
            )
            return True
        except RuntimeError as exc:
            if "404" in str(exc):
                return False
            raise

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        rank_constant: int = 60,
        namespace: Optional[str] = None,
    ) -> List[SearchHit]:
        body = self.build_rrf_search_body(
            query,
            top_k=top_k,
            rank_constant=rank_constant,
            namespace=namespace,
        )
        resp = self._request(
            "POST", f"/{urllib.parse.quote(self.index)}/_search", body
        )
        hits: List[SearchHit] = []
        for item in resp.get("hits", {}).get("hits", []):
            src = item.get("_source", {})
            hits.append(
                SearchHit(
                    doc_id=src.get("doc_id") or item.get("_id", ""),
                    title=src.get("title", ""),
                    content=src.get("content", ""),
                    namespace=src.get("namespace", "default"),
                    score=float(item.get("_score") or 0.0),
                    metadata=src.get("metadata", {}),
                )
            )
        return hits

    def stats(self) -> Dict[str, Any]:
        health = self._request("GET", "/_cluster/health")
        count = self._request(
            "GET", f"/{urllib.parse.quote(self.index)}/_count"
        ).get("count", 0)
        return {
            "backend": "elasticsearch_rest",
            "base_url": self.base_url,
            "index": self.index,
            "cluster_status": health.get("status"),
            "document_count": count,
            "vector_dimensions": self.embedder.dimensions,
        }
