"""Elasticsearch Hybrid RAG & Agent Memory MCP Server."""

from .bm25 import BM25Hit, BM25Index, tokenize
from .embeddings import Embedder, HashedDenseEmbedder, cosine_similarity, l2_normalize
from .es_client import Document, ElasticsearchRESTClient, InMemoryHybridStore, SearchHit
from .mcp_server import HybridRAGMCPServer
from .memory import AgentMemoryManager, MemoryRecallResult, compute_recency_decay
from .rrf import FusedResult, linear_score_fusion, reciprocal_rank_fusion

__all__ = [
    "AgentMemoryManager",
    "BM25Hit",
    "BM25Index",
    "Document",
    "ElasticsearchRESTClient",
    "Embedder",
    "FusedResult",
    "HashedDenseEmbedder",
    "HybridRAGMCPServer",
    "InMemoryHybridStore",
    "MemoryRecallResult",
    "SearchHit",
    "compute_recency_decay",
    "cosine_similarity",
    "l2_normalize",
    "linear_score_fusion",
    "reciprocal_rank_fusion",
    "tokenize",
]

__version__ = "0.1.0"
