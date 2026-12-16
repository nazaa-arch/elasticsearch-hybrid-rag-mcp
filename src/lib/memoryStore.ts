/**
 * Agent memory manager layered on top of HybridKnowledgeStore.
 */

import { randomUUID } from "node:crypto";
import { HybridKnowledgeStore } from "./hybridSearch.js";

export type MemoryType = "episodic" | "semantic" | "procedural" | "working";

export interface StoredMemoryResult {
  memoryId: string;
  agentId: string;
  memoryType: MemoryType;
  content: string;
  importance: number;
  hybridScore: number;
  finalScore: number;
  tags: string[];
  createdAt: string;
}

export class AgentMemoryStore {
  constructor(private readonly store: HybridKnowledgeStore) {}

  storeMemory(params: {
    agentId: string;
    content: string;
    memoryType?: MemoryType;
    summary?: string;
    importance?: number;
    tags?: string[];
    sessionId?: string;
  }): string {
    const memoryId = `mem-${randomUUID().slice(0, 12)}`;
    const importance = Math.max(0, Math.min(1, params.importance ?? 0.5));
    const summary = params.summary ?? params.content.slice(0, 120);

    this.store.upsert(memoryId, summary, params.content, `memory:${params.agentId}`, {
      recordKind: "agent_memory",
      agentId: params.agentId,
      memoryType: params.memoryType ?? "episodic",
      importance,
      tags: params.tags ?? [],
      sessionId: params.sessionId ?? null,
      recordedAt: new Date().toISOString(),
    });
    return memoryId;
  }

  recall(agentId: string, query: string, topK = 5): StoredMemoryResult[] {
    const hits = this.store.search(query, {
      topK: Math.max(topK * 3, 15),
      mode: "hybrid",
      namespace: `memory:${agentId}`,
    });
    if (hits.length === 0) return [];

    const maxHybrid = Math.max(...hits.map((h) => h.score)) || 1;
    return hits
      .map((hit) => {
        const importance = Number(hit.metadata.importance ?? 0.5);
        const normHybrid = hit.score / maxHybrid;
        const finalScore = 0.75 * normHybrid + 0.25 * importance;
        return {
          memoryId: hit.docId,
          agentId,
          memoryType: (hit.metadata.memoryType as MemoryType) ?? "episodic",
          content: hit.content,
          importance,
          hybridScore: hit.score,
          finalScore,
          tags: (hit.metadata.tags as string[]) ?? [],
          createdAt: String(hit.metadata.recordedAt ?? ""),
        };
      })
      .sort((a, b) => b.finalScore - a.finalScore)
      .slice(0, topK);
  }
}
