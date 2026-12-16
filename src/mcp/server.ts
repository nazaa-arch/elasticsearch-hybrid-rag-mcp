/**
 * TypeScript MCP Server entrypoint using @modelcontextprotocol/sdk.
 */

import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";
import { HybridKnowledgeStore } from "../lib/hybridSearch.js";
import { AgentMemoryStore } from "../lib/memoryStore.js";

const store = new HybridKnowledgeStore(128);
const memoryStore = new AgentMemoryStore(store);

const server = new McpServer({
  name: "elasticsearch-hybrid-rag-mcp",
  version: "0.1.0",
});

server.tool(
  "hybrid_search",
  "Search enterprise documents using BM25 + dense vector search with RRF.",
  {
    query: z.string().min(1),
    topK: z.number().int().min(1).max(50).default(5),
    mode: z.enum(["hybrid", "bm25", "vector"]).default("hybrid"),
    namespace: z.string().optional(),
  },
  async ({ query, topK, mode, namespace }) => {
    const hits = store.search(query, { topK, mode, namespace });
    return {
      content: [{ type: "text", text: JSON.stringify({ totalHits: hits.length, hits }, null, 2) }],
    };
  }
);

server.tool(
  "index_document",
  "Index an enterprise knowledge document for BM25 + dense vector retrieval.",
  {
    docId: z.string().min(1),
    title: z.string().min(1),
    content: z.string().min(1),
    namespace: z.string().default("default"),
    metadata: z.record(z.unknown()).default({}),
  },
  async ({ docId, title, content, namespace, metadata }) => {
    const doc = store.upsert(docId, title, content, namespace, metadata);
    return {
      content: [{ type: "text", text: JSON.stringify({ indexed: true, docId: doc.docId }, null, 2) }],
    };
  }
);

server.tool(
  "store_memory",
  "Persist an agent memory record for hybrid recall.",
  {
    agentId: z.string().min(1),
    content: z.string().min(1),
    memoryType: z.enum(["episodic", "semantic", "procedural", "working"]).default("episodic"),
    importance: z.number().min(0).max(1).default(0.5),
    tags: z.array(z.string()).default([]),
  },
  async ({ agentId, content, memoryType, importance, tags }) => {
    const memoryId = memoryStore.storeMemory({ agentId, content, memoryType, importance, tags });
    return {
      content: [{ type: "text", text: JSON.stringify({ stored: true, memoryId }, null, 2) }],
    };
  }
);

server.tool(
  "recall_memory",
  "Recall relevant agent memories using hybrid BM25 + vector search.",
  {
    agentId: z.string().min(1),
    query: z.string().min(1),
    topK: z.number().int().min(1).max(50).default(5),
  },
  async ({ agentId, query, topK }) => {
    const memories = memoryStore.recall(agentId, query, topK);
    return {
      content: [{ type: "text", text: JSON.stringify({ totalRecalled: memories.length, memories }, null, 2) }],
    };
  }
);

async function main(): Promise<void> {
  const transport = new StdioServerTransport();
  await server.connect(transport);
}

main().catch((err) => {
  console.error("MCP server failed:", err);
  process.exit(1);
});
