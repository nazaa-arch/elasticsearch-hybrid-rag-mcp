"""Model Context Protocol (MCP) JSON-RPC 2.0 server over stdio (stdlib-only)."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from typing import Any, Callable, Dict, IO, List, Optional

from .es_client import InMemoryHybridStore, SearchMode
from .memory import AgentMemoryManager, MemoryType

SERVER_NAME = "elasticsearch-hybrid-rag-mcp"
SERVER_VERSION = "0.1.0"
PROTOCOL_VERSION = "2024-11-05"


def _tool_definitions() -> List[Dict[str, Any]]:
    return [
        {
            "name": "hybrid_search",
            "description": (
                "Search enterprise knowledge documents using combined BM25 lexical "
                "and dense vector search fused via Reciprocal Rank Fusion (RRF)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query text."},
                    "top_k": {"type": "integer", "default": 5, "minimum": 1, "maximum": 50},
                    "mode": {
                        "type": "string",
                        "enum": ["hybrid", "bm25", "vector"],
                        "default": "hybrid",
                    },
                    "fusion": {
                        "type": "string",
                        "enum": ["rrf", "linear"],
                        "default": "rrf",
                    },
                    "alpha": {
                        "type": "number",
                        "default": 0.5,
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "description": "Weight toward dense vector search (0=BM25, 1=vector).",
                    },
                    "namespace": {"type": "string", "description": "Optional tenant/index namespace."},
                    "filters": {
                        "type": "object",
                        "description": "Optional exact metadata key/value filters.",
                    },
                },
                "required": ["query"],
            },
        },
        {
            "name": "index_document",
            "description": (
                "Index or update an enterprise knowledge document with automatic "
                "dense vector embedding and BM25 tokenization."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string"},
                    "title": {"type": "string"},
                    "content": {"type": "string"},
                    "namespace": {"type": "string", "default": "default"},
                    "metadata": {"type": "object", "default": {}},
                },
                "required": ["doc_id", "title", "content"],
            },
        },
        {
            "name": "delete_document",
            "description": "Delete a document or memory entry by ID.",
            "inputSchema": {
                "type": "object",
                "properties": {"doc_id": {"type": "string"}},
                "required": ["doc_id"],
            },
        },
        {
            "name": "store_memory",
            "description": (
                "Persist an episodic, semantic, procedural, or working memory for an AI agent."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "agent_id": {"type": "string"},
                    "content": {"type": "string"},
                    "memory_type": {
                        "type": "string",
                        "enum": ["episodic", "semantic", "procedural", "working"],
                        "default": "episodic",
                    },
                    "summary": {"type": "string"},
                    "importance": {
                        "type": "number",
                        "default": 0.5,
                        "minimum": 0.0,
                        "maximum": 1.0,
                    },
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "session_id": {"type": "string"},
                },
                "required": ["agent_id", "content"],
            },
        },
        {
            "name": "recall_memory",
            "description": (
                "Recall agent memories ranked by hybrid BM25 + vector similarity, "
                "recency decay, and importance."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "agent_id": {"type": "string"},
                    "query": {"type": "string"},
                    "top_k": {"type": "integer", "default": 5, "minimum": 1, "maximum": 50},
                    "memory_type": {
                        "type": "string",
                        "enum": ["episodic", "semantic", "procedural", "working"],
                    },
                    "session_id": {"type": "string"},
                    "min_importance": {"type": "number", "default": 0.0, "minimum": 0.0, "maximum": 1.0},
                },
                "required": ["agent_id", "query"],
            },
        },
        {
            "name": "index_stats",
            "description": "Return index document counts, vector dimensions, and namespace summary.",
            "inputSchema": {"type": "object", "properties": {}},
        },
    ]


class HybridRAGMCPServer:
    """In-process and stdio JSON-RPC 2.0 MCP server."""

    def __init__(
        self,
        store: Optional[InMemoryHybridStore] = None,
        memory_manager: Optional[AgentMemoryManager] = None,
    ) -> None:
        self.store = store or InMemoryHybridStore()
        self.memory = memory_manager or AgentMemoryManager(self.store)
        self._tool_handlers: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
            "hybrid_search": self._handle_hybrid_search,
            "index_document": self._handle_index_document,
            "delete_document": self._handle_delete_document,
            "store_memory": self._handle_store_memory,
            "recall_memory": self._handle_recall_memory,
            "index_stats": self._handle_index_stats,
        }

    def _handle_hybrid_search(self, args: Dict[str, Any]) -> Dict[str, Any]:
        query = str(args["query"])
        top_k = int(args.get("top_k", 5))
        mode: SearchMode = args.get("mode", "hybrid")
        fusion = args.get("fusion", "rrf")
        alpha = float(args.get("alpha", 0.5))
        namespace = args.get("namespace")
        filters = args.get("filters")
        hits = self.store.search(
            query,
            top_k=top_k,
            mode=mode,
            fusion=fusion,
            alpha=alpha,
            namespace=namespace,
            filters=filters,
        )
        return {
            "query": query,
            "mode": mode,
            "fusion": fusion,
            "total_hits": len(hits),
            "hits": [asdict(h) for h in hits],
        }

    def _handle_index_document(self, args: Dict[str, Any]) -> Dict[str, Any]:
        doc = self.store.upsert(
            doc_id=str(args["doc_id"]),
            title=str(args["title"]),
            content=str(args["content"]),
            namespace=str(args.get("namespace", "default")),
            metadata=args.get("metadata") or {},
        )
        return {
            "indexed": True,
            "doc_id": doc.doc_id,
            "namespace": doc.namespace,
            "vector_dims": len(doc.embedding),
            "updated_at": doc.updated_at,
        }

    def _handle_delete_document(self, args: Dict[str, Any]) -> Dict[str, Any]:
        doc_id = str(args["doc_id"])
        deleted = self.store.delete(doc_id)
        return {"doc_id": doc_id, "deleted": deleted}

    def _handle_store_memory(self, args: Dict[str, Any]) -> Dict[str, Any]:
        mem_type: MemoryType = args.get("memory_type", "episodic")
        memory_id = self.memory.store_memory(
            agent_id=str(args["agent_id"]),
            content=str(args["content"]),
            memory_type=mem_type,
            summary=args.get("summary"),
            importance=float(args.get("importance", 0.5)),
            tags=args.get("tags"),
            session_id=args.get("session_id"),
        )
        return {
            "stored": True,
            "memory_id": memory_id,
            "agent_id": str(args["agent_id"]),
            "memory_type": mem_type,
        }

    def _handle_recall_memory(self, args: Dict[str, Any]) -> Dict[str, Any]:
        memories = self.memory.recall(
            agent_id=str(args["agent_id"]),
            query=str(args["query"]),
            top_k=int(args.get("top_k", 5)),
            memory_type=args.get("memory_type"),
            session_id=args.get("session_id"),
            min_importance=float(args.get("min_importance", 0.0)),
        )
        return {
            "agent_id": str(args["agent_id"]),
            "query": str(args["query"]),
            "total_recalled": len(memories),
            "memories": [asdict(m) for m in memories],
        }

    def _handle_index_stats(self, _args: Dict[str, Any]) -> Dict[str, Any]:
        return self.store.stats()

    def handle_message(self, request: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process a single JSON-RPC 2.0 request and return a response dict (or None for notifications)."""
        req_id = request.get("id")
        method = request.get("method")
        params = request.get("params") or {}

        if method == "notifications/initialized":
            return None

        if req_id is None and str(method).startswith("notifications/"):
            return None

        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                    },
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": _tool_definitions()}
            elif method == "tools/call":
                tool_name = params.get("name")
                arguments = params.get("arguments") or {}
                handler = self._tool_handlers.get(tool_name)
                if handler is None:
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {
                            "code": -32601,
                            "message": f"Unknown tool: {tool_name}",
                        },
                    }
                payload = handler(arguments)
                result = {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                    "structuredContent": payload,
                    "isError": False,
                }
            elif method == "resources/list":
                result = {
                    "resources": [
                        {
                            "uri": "hybrid://stats",
                            "name": "Hybrid Index Statistics",
                            "mimeType": "application/json",
                        }
                    ]
                }
            elif method == "resources/read":
                uri = params.get("uri")
                if uri != "hybrid://stats":
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": f"Unknown resource URI: {uri}"},
                    }
                result = {
                    "contents": [
                        {
                            "uri": uri,
                            "mimeType": "application/json",
                            "text": json.dumps(self.store.stats(), indent=2),
                        }
                    ]
                }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }

            return {"jsonrpc": "2.0", "id": req_id, "result": result}

        except (KeyError, ValueError, TypeError) as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": f"Invalid params: {exc}"},
            }
        except Exception as exc:  # pragma: no cover - defensive fallback
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": f"Internal error: {exc}"},
            }

    def serve_stdio(
        self,
        stdin: Optional[IO[str]] = None,
        stdout: Optional[IO[str]] = None,
    ) -> None:
        """Run line-delimited JSON-RPC 2.0 MCP loop over stdio."""
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout

        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                out_stream.write(json.dumps(err_resp) + "\n")
                out_stream.flush()
                continue

            response = self.handle_message(msg)
            if response is not None:
                out_stream.write(json.dumps(response) + "\n")
                out_stream.flush()
