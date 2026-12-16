/**
 * Deterministic hashed dense embeddings, BM25 scoring, and Reciprocal Rank Fusion (RRF).
 */

import { createHash } from "node:crypto";

export interface HybridDocument {
  docId: string;
  title: string;
  content: string;
  namespace: string;
  metadata: Record<string, unknown>;
  embedding: number[];
  updatedAt: string;
}

export interface HybridSearchHit {
  docId: string;
  title: string;
  content: string;
  namespace: string;
  score: number;
  metadata: Record<string, unknown>;
  bm25Rank?: number;
  vectorRank?: number;
  bm25Score?: number;
  vectorScore?: number;
}

const STOPWORDS = new Set([
  "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
  "has", "he", "in", "is", "it", "its", "of", "on", "or", "that",
  "the", "to", "was", "were", "will", "with"
]);

export function tokenize(text: string): string[] {
  const matches = text.toLowerCase().match(/[a-z0-9]+/g) ?? [];
  return matches.filter((tok) => !STOPWORDS.has(tok));
}

export function l2Normalize(vec: number[]): number[] {
  const norm = Math.sqrt(vec.reduce((acc, v) => acc + v * v, 0));
  if (norm === 0) return vec.map(() => 0);
  return vec.map((v) => v / norm);
}

export function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length !== b.length) {
    throw new Error(`Vector dimension mismatch: ${a.length} !== ${b.length}`);
  }
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i += 1) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  if (normA === 0 || normB === 0) return 0;
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

export function hashedDenseEmbed(text: string, dimensions = 128): number[] {
  const vec = new Array<number>(dimensions).fill(0);
  const tokens = text.toLowerCase().match(/[a-z0-9]+/g) ?? [];
  if (tokens.length === 0) return vec;

  const features: Array<[string, number]> = [];
  for (let i = 0; i < tokens.length; i += 1) {
    const tok = tokens[i];
    features.push([`w:${tok}`, 1.0]);
    if (tok.length >= 4) {
      for (let j = 0; j <= tok.length - 3; j += 1) {
        features.push([`c:${tok.slice(j, j + 3)}`, 0.35]);
      }
    }
    if (i < tokens.length - 1) {
      features.push([`b:${tok}_${tokens[i + 1]}`, 0.7]);
    }
  }

  for (const [feature, weight] of features) {
    const digest = createHash("sha256").update(feature).digest();
    const idx = digest.readUInt32BE(0) % dimensions;
    const sign = (digest[4] & 1) === 0 ? 1 : -1;
    vec[idx] += sign * weight;
  }

  return l2Normalize(vec);
}

export function reciprocalRankFusion(
  bm25Ranked: Array<[string, number]>,
  vectorRanked: Array<[string, number]>,
  rankConstant = 60,
  topK = 5
): Array<{
  docId: string;
  score: number;
  bm25Rank?: number;
  vectorRank?: number;
  bm25Score?: number;
  vectorScore?: number;
}> {
  const fused = new Map<string, number>();
  const bm25Meta = new Map<string, { rank: number; score: number }>();
  const vecMeta = new Map<string, { rank: number; score: number }>();

  bm25Ranked.forEach(([docId, score], idx) => {
    const rank = idx + 1;
    bm25Meta.set(docId, { rank, score });
    fused.set(docId, (fused.get(docId) ?? 0) + 1 / (rankConstant + rank));
  });

  vectorRanked.forEach(([docId, score], idx) => {
    const rank = idx + 1;
    vecMeta.set(docId, { rank, score });
    fused.set(docId, (fused.get(docId) ?? 0) + 1 / (rankConstant + rank));
  });

  return Array.from(fused.entries())
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .slice(0, topK)
    .map(([docId, score]) => ({
      docId,
      score,
      bm25Rank: bm25Meta.get(docId)?.rank,
      vectorRank: vecMeta.get(docId)?.rank,
      bm25Score: bm25Meta.get(docId)?.score,
      vectorScore: vecMeta.get(docId)?.score,
    }));
}

export class HybridKnowledgeStore {
  private readonly docs = new Map<string, HybridDocument>();
  private readonly dimensions: number;
  private readonly k1 = 1.2;
  private readonly b = 0.75;

  constructor(dimensions = 128) {
    this.dimensions = dimensions;
  }

  upsert(
    docId: string,
    title: string,
    content: string,
    namespace = "default",
    metadata: Record<string, unknown> = {}
  ): HybridDocument {
    const doc: HybridDocument = {
      docId,
      title,
      content,
      namespace,
      metadata,
      embedding: hashedDenseEmbed(`${title}\n${title}\n${content}`, this.dimensions),
      updatedAt: new Date().toISOString(),
    };
    this.docs.set(docId, doc);
    return doc;
  }

  delete(docId: string): boolean {
    return this.docs.delete(docId);
  }

  stats(): Record<string, unknown> {
    const namespaces: Record<string, number> = {};
    for (const doc of this.docs.values()) {
      namespaces[doc.namespace] = (namespaces[doc.namespace] ?? 0) + 1;
    }
    return {
      backend: "ts_in_memory_hybrid",
      documentCount: this.docs.size,
      vectorDimensions: this.dimensions,
      namespaces,
    };
  }

  search(
    query: string,
    options: { topK?: number; mode?: "hybrid" | "bm25" | "vector"; namespace?: string } = {}
  ): HybridSearchHit[] {
    const topK = options.topK ?? 5;
    const mode = options.mode ?? "hybrid";
    const candidates = Array.from(this.docs.values()).filter(
      (doc) => !options.namespace || doc.namespace === options.namespace
    );
    if (candidates.length === 0 || !query.trim()) return [];

    const qTerms = tokenize(query);
    const tokenizedDocs = candidates.map((doc) => ({
      doc,
      terms: tokenize(`${doc.title} ${doc.title} ${doc.content}`),
    }));
    const avgDl =
      tokenizedDocs.reduce((acc, item) => acc + item.terms.length, 0) / tokenizedDocs.length || 1;

    const bm25Pairs: Array<[string, number]> = [];
    if (mode === "hybrid" || mode === "bm25") {
      const df = new Map<string, number>();
      for (const { terms } of tokenizedDocs) {
        for (const uniqueTerm of new Set(terms)) {
          df.set(uniqueTerm, (df.get(uniqueTerm) ?? 0) + 1);
        }
      }
      const nDocs = tokenizedDocs.length;
      for (const { doc, terms } of tokenizedDocs) {
        const tfMap = new Map<string, number>();
        for (const t of terms) tfMap.set(t, (tfMap.get(t) ?? 0) + 1);
        let score = 0;
        for (const qTerm of qTerms) {
          const tf = tfMap.get(qTerm) ?? 0;
          if (tf === 0) continue;
          const termDf = df.get(qTerm) ?? 0;
          const idf = Math.log(1 + (nDocs - termDf + 0.5) / (termDf + 0.5));
          const denom = tf + this.k1 * (1 - this.b + this.b * (terms.length / avgDl));
          score += idf * ((tf * (this.k1 + 1)) / denom);
        }
        if (score > 0) bm25Pairs.push([doc.docId, score]);
      }
      bm25Pairs.sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
    }

    const vectorPairs: Array<[string, number]> = [];
    if (mode === "hybrid" || mode === "vector") {
      const qVec = hashedDenseEmbed(query, this.dimensions);
      for (const doc of candidates) {
        const sim = cosineSimilarity(qVec, doc.embedding);
        if (sim > 0) vectorPairs.push([doc.docId, sim]);
      }
      vectorPairs.sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
    }

    if (mode === "bm25") {
      return bm25Pairs.slice(0, topK).map(([docId, score], idx) => {
        const doc = this.docs.get(docId)!;
        return {
          docId,
          title: doc.title,
          content: doc.content,
          namespace: doc.namespace,
          score,
          metadata: doc.metadata,
          bm25Rank: idx + 1,
          bm25Score: score,
        };
      });
    }

    if (mode === "vector") {
      return vectorPairs.slice(0, topK).map(([docId, score], idx) => {
        const doc = this.docs.get(docId)!;
        return {
          docId,
          title: doc.title,
          content: doc.content,
          namespace: doc.namespace,
          score,
          metadata: doc.metadata,
          vectorRank: idx + 1,
          vectorScore: score,
        };
      });
    }

    return reciprocalRankFusion(bm25Pairs, vectorPairs, 60, topK).map((fused) => {
      const doc = this.docs.get(fused.docId)!;
      return {
        docId: doc.docId,
        title: doc.title,
        content: doc.content,
        namespace: doc.namespace,
        score: fused.score,
        metadata: doc.metadata,
        bm25Rank: fused.bm25Rank,
        vectorRank: fused.vectorRank,
        bm25Score: fused.bm25Score,
        vectorScore: fused.vectorScore,
      };
    });
  }
}
