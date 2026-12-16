/**
 * Lightweight Elasticsearch 8.x/9.x REST client using Node 20+ built-in fetch.
 */

import { hashedDenseEmbed } from "./hybridSearch.js";

export interface ElasticsearchClientConfig {
  baseUrl: string;
  index?: string;
  apiKey?: string;
  dimensions?: number;
}

export class ElasticsearchHybridClient {
  private readonly baseUrl: string;
  private readonly index: string;
  private readonly apiKey?: string;
  private readonly dimensions: number;

  constructor(config: ElasticsearchClientConfig) {
    this.baseUrl = config.baseUrl.replace(/\/+$/, "");
    this.index = config.index ?? "enterprise-knowledge";
    this.apiKey = config.apiKey;
    this.dimensions = config.dimensions ?? 128;
  }

  private headers(): Record<string, string> {
    const h: Record<string, string> = {
      "Content-Type": "application/json",
      Accept: "application/json",
    };
    if (this.apiKey) {
      h.Authorization = `ApiKey ${this.apiKey}`;
    }
    return h;
  }

  buildRrfSearchBody(query: string, topK = 5, namespace?: string): Record<string, unknown> {
    const vector = hashedDenseEmbed(query, this.dimensions);
    const filters = namespace ? [{ term: { namespace } }] : [];

    return {
      size: topK,
      retriever: {
        rrf: {
          retrievers: [
            {
              standard: {
                query: {
                  bool: {
                    must: [{ multi_match: { query, fields: ["title^2", "content"] } }],
                    filter: filters,
                  },
                },
              },
            },
            {
              knn: {
                field: "embedding",
                query_vector: vector,
                k: 50,
                num_candidates: 100,
                ...(filters.length > 0 ? { filter: filters } : {}),
              },
            },
          ],
          rank_window_size: 50,
          rank_constant: 60,
        },
      },
    };
  }

  async search(query: string, topK = 5, namespace?: string): Promise<unknown> {
    const body = this.buildRrfSearchBody(query, topK, namespace);
    const resp = await fetch(`${this.baseUrl}/${encodeURIComponent(this.index)}/_search`, {
      method: "POST",
      headers: this.headers(),
      body: JSON.stringify(body),
    });
    if (!resp.ok) {
      throw new Error(`Elasticsearch search failed (${resp.status}): ${await resp.text()}`);
    }
    return resp.json();
  }
}
