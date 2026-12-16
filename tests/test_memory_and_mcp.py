import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path

from elasticsearch_hybrid_rag_mcp.cli import main as cli_main
from elasticsearch_hybrid_rag_mcp.es_client import InMemoryHybridStore
from elasticsearch_hybrid_rag_mcp.mcp_server import HybridRAGMCPServer
from elasticsearch_hybrid_rag_mcp.memory import AgentMemoryManager, compute_recency_decay


class TestAgentMemory(unittest.TestCase):
    def test_memory_store_recall_and_filters(self) -> None:
        store = InMemoryHybridStore()
        memory = AgentMemoryManager(store)

        m1 = memory.store_memory(
            agent_id="agent-alpha",
            content="User prefers concise SQL queries with explicit column lists.",
            memory_type="semantic",
            importance=0.9,
            tags=["sql", "preference"],
            session_id="sess-1",
        )
        m2 = memory.store_memory(
            agent_id="agent-alpha",
            content="Temporary SQL debug note for table users.",
            memory_type="working",
            importance=0.2,
            tags=["debug"],
            session_id="sess-2",
        )
        memory.store_memory(
            agent_id="agent-beta",
            content="Other agent SQL memory should remain isolated.",
            memory_type="semantic",
            importance=0.99,
        )

        recalled = memory.recall("agent-alpha", "SQL column preference", top_k=5)
        self.assertEqual([m.memory_id for m in recalled], [m1, m2])
        self.assertEqual(recalled[0].agent_id, "agent-alpha")

        high_imp = memory.recall("agent-alpha", "SQL", min_importance=0.5)
        self.assertEqual([m.memory_id for m in high_imp], [m1])

        sess_only = memory.recall("agent-alpha", "SQL", session_id="sess-2")
        self.assertEqual([m.memory_id for m in sess_only], [m2])

        self.assertTrue(memory.forget(m2))
        self.assertEqual(len(memory.recall("agent-alpha", "SQL")), 1)

    def test_recency_decay_half_life(self) -> None:
        now = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
        week_ago = (now - timedelta(hours=168)).isoformat()
        decay = compute_recency_decay(week_ago, now=now, half_life_hours=168.0)
        self.assertAlmostEqual(decay, 0.5, places=6)


class TestMCPServerAndCLI(unittest.TestCase):
    def test_mcp_protocol_lifecycle_and_tools(self) -> None:
        server = HybridRAGMCPServer()

        init_resp = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "elasticsearch-hybrid-rag-mcp")

        self.assertIsNone(
            server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
        )

        ping_resp = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"})
        self.assertEqual(ping_resp["result"], {})

        tools_resp = server.handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
        tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
        self.assertEqual(
            tool_names,
            {
                "hybrid_search",
                "index_document",
                "delete_document",
                "store_memory",
                "recall_memory",
                "index_stats",
            },
        )

        idx_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "index_document",
                    "arguments": {
                        "doc_id": "doc-100",
                        "title": "Zero Trust Network Policy",
                        "content": "Require mTLS between MCP clients and internal Elasticsearch nodes.",
                        "namespace": "security",
                    },
                },
            }
        )
        self.assertTrue(idx_resp["result"]["structuredContent"]["indexed"])

        search_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "hybrid_search",
                    "arguments": {"query": "mTLS Elasticsearch", "namespace": "security"},
                },
            }
        )
        hits = search_resp["result"]["structuredContent"]["hits"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["doc_id"], "doc-100")

        mem_store_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "store_memory",
                    "arguments": {
                        "agent_id": "sec-bot",
                        "content": "Verified mTLS certificate rotation every 24 hours.",
                        "memory_type": "procedural",
                        "importance": 0.88,
                    },
                },
            }
        )
        self.assertTrue(mem_store_resp["result"]["structuredContent"]["stored"])

        mem_recall_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "recall_memory",
                    "arguments": {"agent_id": "sec-bot", "query": "mTLS rotation"},
                },
            }
        )
        self.assertEqual(mem_recall_resp["result"]["structuredContent"]["total_recalled"], 1)

        res_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "resources/read",
                "params": {"uri": "hybrid://stats"},
            }
        )
        stats_json = json.loads(res_resp["result"]["contents"][0]["text"])
        self.assertEqual(stats_json["document_count"], 2)

        bad_tool = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {"name": "nonexistent_tool", "arguments": {}},
            }
        )
        self.assertEqual(bad_tool["error"]["code"], -32601)

    def test_serve_stdio_handles_malformed_and_valid_lines(self) -> None:
        server = HybridRAGMCPServer()
        stdin = io.StringIO(
            "{bad json\n"
            + json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"})
            + "\n"
        )
        stdout = io.StringIO()
        server.serve_stdio(stdin=stdin, stdout=stdout)
        lines = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
        self.assertEqual(lines[0]["error"]["code"], -32700)
        self.assertEqual(lines[1]["id"], 1)
        self.assertEqual(lines[1]["result"], {})

    def test_cli_demo_and_index_search_memory_roundtrip(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["demo"])
        self.assertEqual(rc, 0)
        demo_out = json.loads(buf.getvalue())
        self.assertGreaterEqual(len(demo_out["hybrid_hits"]), 1)
        self.assertGreaterEqual(len(demo_out["recalled_memories"]), 1)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            store_file = tmp_path / "rag.json"
            docs_file = tmp_path / "docs.json"
            docs_file.write_text(
                json.dumps(
                    [
                        {
                            "doc_id": "cli-1",
                            "title": "CLI Indexing",
                            "content": "Hybrid RAG supports JSONL and JSON ingestion.",
                        }
                    ]
                ),
                encoding="utf-8",
            )

            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    cli_main(["--store-path", str(store_file), "index", str(docs_file)]), 0
                )

            search_buf = io.StringIO()
            with redirect_stdout(search_buf):
                self.assertEqual(
                    cli_main(["--store-path", str(store_file), "search", "JSONL ingestion"]), 0
                )
            search_res = json.loads(search_buf.getvalue())
            self.assertEqual(search_res[0]["doc_id"], "cli-1")

            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    cli_main(
                        [
                            "--store-path",
                            str(store_file),
                            "memory",
                            "store",
                            "--agent-id",
                            "cli-agent",
                            "--content",
                            "Remember to verify index health before deploying.",
                            "--importance",
                            "0.8",
                        ]
                    ),
                    0,
                )

            recall_buf = io.StringIO()
            with redirect_stdout(recall_buf):
                self.assertEqual(
                    cli_main(
                        [
                            "--store-path",
                            str(store_file),
                            "memory",
                            "recall",
                            "--agent-id",
                            "cli-agent",
                            "--query",
                            "index health",
                        ]
                    ),
                    0,
                )
            recall_res = json.loads(recall_buf.getvalue())
            self.assertEqual(len(recall_res), 1)


if __name__ == "__main__":
    unittest.main()
