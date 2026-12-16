"""Command-line interface for elasticsearch-hybrid-rag-mcp."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional, Sequence

from .es_client import InMemoryHybridStore
from .mcp_server import HybridRAGMCPServer
from .memory import AgentMemoryManager


def seed_enterprise_demo(store: InMemoryHybridStore, memory: AgentMemoryManager) -> None:
    """Populate sample enterprise knowledge documents and agent memories."""
    sample_docs = [
        (
            "kb-001",
            "Elasticsearch RRF Hybrid Retrieval Architecture",
            (
                "Enterprise search combines BM25 lexical scoring for exact error codes, "
                "SKUs, and identifiers with dense_vector kNN cosine search for semantic intent. "
                "Reciprocal Rank Fusion (RRF) merges ranked lists without brittle score calibration."
            ),
            "engineering",
            {"department": "platform", "tags": ["elasticsearch", "rrf", "bm25", "knn"]},
        ),
        (
            "kb-002",
            "Incident Runbook: ERR_ES_CIRCUIT_BREAKER_429",
            (
                "When Elasticsearch returns HTTP 429 parent circuit breaker tripped "
                "(ERR_ES_CIRCUIT_BREAKER_429), inspect JVM heap pressure, reduce bulk batch "
                "size, and verify fielddata cache limits before scaling data nodes."
            ),
            "sre",
            {"department": "sre", "severity": "sev1", "tags": ["runbook", "circuit-breaker"]},
        ),
        (
            "kb-003",
            "Customer Data Retention & Tenant Isolation Policy",
            (
                "All RAG indices must enforce tenant namespace filtering at query time. "
                "Episodic agent memories expire or undergo summarization after 90 days "
                "unless marked as compliance-pinned."
            ),
            "security",
            {"department": "security", "tags": ["governance", "isolation", "gdpr"]},
        ),
        (
            "kb-004",
            "MCP Tool Integration Guide for Coding & Support Agents",
            (
                "Agents connect to the MCP server over stdio JSON-RPC 2.0 and invoke "
                "hybrid_search for ground-truth enterprise documentation and recall_memory "
                "to retrieve prior session decisions."
            ),
            "engineering",
            {"department": "ai-platform", "tags": ["mcp", "agents", "rag"]},
        ),
    ]
    for doc_id, title, content, ns, meta in sample_docs:
        store.upsert(doc_id=doc_id, title=title, content=content, namespace=ns, metadata=meta)

    memory.store_memory(
        agent_id="sre-copilot",
        content=(
            "Resolved production Elasticsearch 429 surge on cluster prod-eu-1 by lowering "
            "bulk ingestion concurrency from 16 to 4 and enabling backoff."
        ),
        memory_type="episodic",
        summary="Mitigated ES 429 circuit breaker by throttling bulk ingestion",
        importance=0.92,
        tags=["elasticsearch", "429", "prod-eu-1"],
        session_id="inc-2026-0412",
    )
    memory.store_memory(
        agent_id="sre-copilot",
        content="Always filter hybrid_search by tenant namespace before passing context to LLM.",
        memory_type="procedural",
        summary="Enforce tenant namespace filtering on RAG queries",
        importance=0.85,
        tags=["security", "rag"],
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="elasticsearch-hybrid-rag-mcp",
        description="Elasticsearch Hybrid RAG (BM25 + Dense Vector + RRF) & Agent Memory MCP Server",
    )
    parser.add_argument(
        "--store-path",
        type=str,
        default=None,
        help="Optional JSON file path for persisting the local hybrid index.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="Start the MCP JSON-RPC 2.0 stdio server.")
    serve_p.add_argument(
        "--seed-demo",
        action="store_true",
        help="Seed sample enterprise docs and agent memories on startup.",
    )

    demo_p = sub.add_parser("demo", help="Run a self-contained hybrid RAG & memory demo.")
    demo_p.add_argument(
        "--query",
        default="ERR_ES_CIRCUIT_BREAKER_429 bulk throttling",
        help="Query to evaluate across BM25, Vector, and Hybrid RRF.",
    )

    idx_p = sub.add_parser("index", help="Index a JSON array or JSONL file of documents.")
    idx_p.add_argument("input_file", type=str, help="Path to JSON or JSONL file.")
    idx_p.add_argument("--namespace", default="default", help="Default namespace.")

    search_p = sub.add_parser("search", help="Run a search query against the store.")
    search_p.add_argument("query", type=str)
    search_p.add_argument("--top-k", type=int, default=5)
    search_p.add_argument("--mode", choices=["hybrid", "bm25", "vector"], default="hybrid")
    search_p.add_argument("--fusion", choices=["rrf", "linear"], default="rrf")
    search_p.add_argument("--namespace", default=None)

    mem_p = sub.add_parser("memory", help="Store or recall agent memory.")
    mem_sub = mem_p.add_subparsers(dest="memory_cmd", required=True)

    mem_store = mem_sub.add_parser("store", help="Store a memory item.")
    mem_store.add_argument("--agent-id", required=True)
    mem_store.add_argument("--content", required=True)
    mem_store.add_argument(
        "--type",
        choices=["episodic", "semantic", "procedural", "working"],
        default="episodic",
    )
    mem_store.add_argument("--importance", type=float, default=0.5)
    mem_store.add_argument("--tags", nargs="*", default=[])

    mem_recall = mem_sub.add_parser("recall", help="Recall agent memories.")
    mem_recall.add_argument("--agent-id", required=True)
    mem_recall.add_argument("--query", required=True)
    mem_recall.add_argument("--top-k", type=int, default=5)

    return parser


def _load_records(path: Path) -> List[dict]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("["):
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError("JSON root must be an array of document objects")
        return data
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    store = InMemoryHybridStore(store_path=args.store_path)
    memory = AgentMemoryManager(store)

    if args.command == "serve":
        if args.seed_demo and len(store) == 0:
            seed_enterprise_demo(store, memory)
        server = HybridRAGMCPServer(store=store, memory_manager=memory)
        server.serve_stdio()
        return 0

    if args.command == "demo":
        seed_enterprise_demo(store, memory)
        hits = store.search(args.query, top_k=3, mode="hybrid")
        memories = memory.recall("sre-copilot", args.query, top_k=2)
        output = {
            "stats": store.stats(),
            "query": args.query,
            "hybrid_hits": [asdict(h) for h in hits],
            "recalled_memories": [asdict(m) for m in memories],
        }
        print(json.dumps(output, indent=2))
        return 0

    if args.command == "index":
        records = _load_records(Path(args.input_file))
        for idx, rec in enumerate(records):
            doc_id = str(rec.get("doc_id") or rec.get("id") or f"doc-{idx}")
            title = str(rec.get("title") or doc_id)
            content = str(rec.get("content") or rec.get("body") or "")
            ns = str(rec.get("namespace") or args.namespace)
            meta = rec.get("metadata") or {}
            store.upsert(doc_id=doc_id, title=title, content=content, namespace=ns, metadata=meta)
        print(json.dumps({"indexed": len(records), "total_documents": len(store)}, indent=2))
        return 0

    if args.command == "search":
        hits = store.search(
            args.query,
            top_k=args.top_k,
            mode=args.mode,
            fusion=args.fusion,
            namespace=args.namespace,
        )
        print(json.dumps([asdict(h) for h in hits], indent=2))
        return 0

    if args.command == "memory":
        if args.memory_cmd == "store":
            mid = memory.store_memory(
                agent_id=args.agent_id,
                content=args.content,
                memory_type=args.type,
                importance=args.importance,
                tags=args.tags,
            )
            print(json.dumps({"stored": True, "memory_id": mid}, indent=2))
            return 0
        if args.memory_cmd == "recall":
            recalled = memory.recall(args.agent_id, args.query, top_k=args.top_k)
            print(json.dumps([asdict(m) for m in recalled], indent=2))
            return 0

    return 1
