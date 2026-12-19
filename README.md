# Elasticsearch Hybrid RAG & Agent Memory MCP Server

[![CI](https://github.com/nazaa-arch/elasticsearch-hybrid-rag-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/nazaa-arch/elasticsearch-hybrid-rag-mcp/actions/workflows/ci.yml) ![Update](https://img.shields.io/badge/label-update%20%7C%202026--12--19-2ea44f) ![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

An enterprise-ready Model Context Protocol (MCP) server combining **BM25 lexical search** and **dense vector kNN search** via **Reciprocal Rank Fusion (RRF)** for enterprise hybrid RAG and long-term AI agent memory.

Includes:
1. A **zero-dependency Python package & stdio MCP server** (`elasticsearch_hybrid_rag_mcp`) powered strictly by the Python standard library — runs immediately with zero `pip install` steps.
2. A **native Elasticsearch 8.x/9.x REST client** (`ElasticsearchRESTClient`) emitting `retriever.rrf` (`standard` BM25 + `knn` dense vector) queries and `dense_vector` index mappings.
3. A **TypeScript MCP starter** (`src/`) mirroring the hybrid retrieval engine, Elasticsearch RRF query builder, and agent memory store using `@modelcontextprotocol/sdk`.

---

## Key Features

- **Hybrid Retrieval (BM25 + Dense Vector + RRF)**:
  - **Okapi BM25** inverted index (`k1=1.2`, `b=0.75`) with Lucene-style IDF for exact error codes, SKUs, acronyms, and identifiers.
  - **Dense Vector Search** using L2-normalized cosine similarity (with a built-in deterministic `HashedDenseEmbedder` and a clean `Embedder` protocol for plugging in external embedding models).
  - **Reciprocal Rank Fusion (RRF)** and **min-max linear score fusion** (`alpha` blending).
- **Enterprise Agent Memory**:
  - Supports `episodic`, `semantic`, `procedural`, and `working` memory types.
  - Scores recalled memories by combining **hybrid RRF relevance**, **exponential recency decay**, and **importance weight**.
  - Enforces **namespace/tenant isolation** and metadata filtering (`session_id`, `memory_type`, `department`, `tags`).
- **MCP JSON-RPC 2.0 Server (stdio)**:
  - Exposes `hybrid_search`, `index_document`, `delete_document`, `store_memory`, `recall_memory`, and `index_stats` tools, plus the `hybrid://stats` resource.
- **Persistent JSON Snapshots & Live Elasticsearch REST Support**:
  - Run completely offline with `--store-path`, or connect to an Elasticsearch 8/9 cluster via `ElasticsearchRESTClient`.

---

## Architecture

```text
+-------------------------------------------------------------------+
|                        AI Agent / MCP Host                        |
+---------------------------------+---------------------------------+
                                  | JSON-RPC 2.0 (stdio)
+---------------------------------v---------------------------------+
|                   HybridRAGMCPServer / TS McpServer               |
|  Tools: hybrid_search | index_document | store_memory | recall... |
+-----------------+-------------------------------+-----------------+
                  |                               |
+-----------------v-----------------+   +---------v-----------------+
|       AgentMemoryManager          |   |   InMemoryHybridStore     |
|  - episodic / semantic / proc     |   |  - BM25Index (lexical)    |
|  - recency decay + importance     |   |  - Dense vector cosine    |
+-----------------+-----------------+   |  - RRF / Linear fusion    |
                  |                     +---------+-----------------+
                  +---------------+---------------+
                                  |
                  +---------------v---------------+
                  |   ElasticsearchRESTClient     |
                  |  - PUT /{index} dense_vector  |
                  |  - POST /_search retriever.rrf|
                  +-------------------------------+
```

---

## Installation & Quick Start

### Python (Zero External Dependencies)

Requires Python 3.10+. No `pip install` required to run or test:

```bash
# Run the self-contained hybrid RAG + agent memory demo
python -m elasticsearch_hybrid_rag_mcp demo

# Run the MCP stdio server with seeded enterprise demo data
python -m elasticsearch_hybrid_rag_mcp serve --seed-demo
```

Optional editable install:

```bash
pip install -e .
elasticsearch-hybrid-rag-mcp demo
```

### TypeScript MCP Starter

Requires Node.js 20+:

```bash
npm install
npm run build
npm start
```

---

## Concrete Usage Examples

### 1. CLI Hybrid Search & Agent Memory

```bash
# Index documents from a JSON/JSONL file into a persistent store
python -m elasticsearch_hybrid_rag_mcp --store-path ./data/index.json index docs.json --namespace engineering

# Search using hybrid RRF (BM25 + dense vector)
python -m elasticsearch_hybrid_rag_mcp --store-path ./data/index.json search "ERR_ES_CIRCUIT_BREAKER_429" --mode hybrid --top-k 3

# Store and recall agent memory
python -m elasticsearch_hybrid_rag_mcp --store-path ./data/index.json memory store \
  --agent-id sre-copilot \
  --type episodic \
  --importance 0.9 \
  --tags elasticsearch 429 \
  --content "Throttled bulk ingestion concurrency from 16 to 4 to clear HTTP 429 circuit breaker."

python -m elasticsearch_hybrid_rag_mcp --store-path ./data/index.json memory recall \
  --agent-id sre-copilot \
  --query "how did we fix 429 circuit breaker?"
```

### 2. Python Library Usage

```python
from elasticsearch_hybrid_rag_mcp import (
    AgentMemoryManager,
    ElasticsearchRESTClient,
    InMemoryHybridStore,
)

# Local hybrid store (zero dependencies)
store = InMemoryHybridStore()
store.upsert(
    doc_id="runbook-429",
    title="Elasticsearch Circuit Breaker 429",
    content="Reduce bulk batch size and inspect JVM heap pressure.",
    namespace="sre",
    metadata={"severity": "sev1", "tags": ["elasticsearch", "runbook"]},
)

hits = store.search("ERR_ES_CIRCUIT_BREAKER_429 heap", top_k=3, mode="hybrid", namespace="sre")
for hit in hits:
    print(hit.doc_id, round(hit.score, 4), hit.bm25_rank, hit.vector_rank)

# Agent memory recall
memory = AgentMemoryManager(store)
memory.store_memory(
    agent_id="sre-copilot",
    content="Lowered bulk concurrency to 4 during EU traffic spike.",
    memory_type="episodic",
    importance=0.95,
)
recalled = memory.recall("sre-copilot", "bulk concurrency spike", top_k=2)

# Native Elasticsearch 8/9 RRF payload generation or live search
es = ElasticsearchRESTClient("http://localhost:9200", index="enterprise-knowledge")
rrf_query = es.build_rrf_search_body("circuit breaker heap pressure", top_k=5, namespace="sre")
```

### 3. MCP Client Configuration (Claude Desktop / Cursor / Antigravity)

```json
{
  "mcpServers": {
    "elasticsearch-hybrid-rag": {
      "command": "python",
      "args": [
        "-m",
        "elasticsearch_hybrid_rag_mcp",
        "--store-path",
        "./enterprise-memory.json",
        "serve",
        "--seed-demo"
      ]
    }
  }
}
```

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## Project Structure

```text
elasticsearch-hybrid-rag-mcp/
├── elasticsearch_hybrid_rag_mcp/
│   ├── __init__.py
│   ├── __main__.py
│   ├── bm25.py          # Okapi BM25 inverted index & tokenizer
│   ├── cli.py           # CLI entrypoint (serve, demo, index, search, memory)
│   ├── embeddings.py    # Deterministic HashedDenseEmbedder & cosine similarity
│   ├── es_client.py     # InMemoryHybridStore + ElasticsearchRESTClient (RRF)
│   ├── mcp_server.py    # JSON-RPC 2.0 MCP stdio server
│   ├── memory.py        # AgentMemoryManager (recency decay + importance)
│   └── rrf.py           # Reciprocal Rank Fusion & linear score fusion
├── src/                 # TypeScript MCP starter mirroring core logic
│   ├── index.ts
│   ├── lib/
│   │   ├── esClient.ts
│   │   ├── hybridSearch.ts
│   │   └── memoryStore.ts
│   └── mcp/
│       └── server.ts
├── tests/               # Comprehensive Python unittest suite
├── package.json
├── pyproject.toml
├── tsconfig.json
├── .gitignore
├── LICENSE
└── README.md
```

---

## License

MIT License — see [LICENSE](LICENSE).
