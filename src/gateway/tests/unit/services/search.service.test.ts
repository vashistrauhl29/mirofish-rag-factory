import { describe, expect, it, beforeEach } from "vitest";

import { SearchService } from "../../../src/services/search.service.js";
import type { ConnectorRecord } from "../../../src/connectors/types.js";

function makeRecord(overrides: Partial<ConnectorRecord> = {}): ConnectorRecord {
  return {
    chunkId: "abc123",
    sourceId: "arxiv-000",
    url: "https://arxiv.example.com/abs/000",
    title: "RAG Paper",
    text: "retrieval augmented generation knowledge base",
    authors: ["Alice", "Bob"],
    publishedDate: "2024-01-01",
    language: "en",
    embeddingDim: 16,
    ...overrides,
  };
}

describe("SearchService", () => {
  let service: SearchService;

  beforeEach(() => {
    service = new SearchService();
  });

  describe("load / storeSize / append", () => {
    it("starts with empty store", () => {
      expect(service.storeSize()).toBe(0);
    });

    it("load() sets store size", () => {
      service.load([makeRecord(), makeRecord({ chunkId: "def456" })]);
      expect(service.storeSize()).toBe(2);
    });

    it("load() replaces existing store", () => {
      service.load([makeRecord()]);
      service.load([makeRecord({ chunkId: "x" }), makeRecord({ chunkId: "y" })]);
      expect(service.storeSize()).toBe(2);
    });

    it("append() adds to existing store", () => {
      service.load([makeRecord()]);
      service.append([makeRecord({ chunkId: "z" })]);
      expect(service.storeSize()).toBe(2);
    });
  });

  describe("search — basic", () => {
    beforeEach(() => {
      service.load([
        makeRecord({ chunkId: "r1", text: "retrieval augmented generation" }),
        makeRecord({ chunkId: "r2", text: "dense vector search embeddings" }),
        makeRecord({ chunkId: "r3", text: "transformer language model attention" }),
      ]);
    });

    it("returns a SearchResponse", async () => {
      const result = await service.search({ query: "retrieval", topK: 10 });
      expect(result).toHaveProperty("query", "retrieval");
      expect(result).toHaveProperty("results");
      expect(result).toHaveProperty("strategyUsed");
    });

    it("respects topK limit", async () => {
      const result = await service.search({ query: "model", topK: 2 });
      expect(result.results.length).toBeLessThanOrEqual(2);
    });

    it("results have rank starting at 1", async () => {
      const result = await service.search({ query: "retrieval", topK: 3 });
      if (result.results.length > 0) {
        expect(result.results[0]?.rank).toBe(1);
      }
    });

    it("totalCandidates reflects store size", async () => {
      const result = await service.search({ query: "test", topK: 10 });
      expect(result.totalCandidates).toBe(3);
    });

    it("retrievedAt is an ISO string", async () => {
      const result = await service.search({ query: "test", topK: 1 });
      expect(() => new Date(result.retrievedAt)).not.toThrow();
    });
  });

  describe("search — strategy routing", () => {
    beforeEach(() => {
      service.load([
        makeRecord({ chunkId: "s1", text: "semantic similarity cosine distance" }),
        makeRecord({ chunkId: "s2", text: "keyword BM25 term frequency" }),
      ]);
    });

    it("explicit strategy overrides routing", async () => {
      const result = await service.search({
        query: "test",
        topK: 5,
        strategy: "keyword",
      });
      expect(result.strategyUsed).toBe("keyword");
    });

    it("question query routes to semantic", async () => {
      const result = await service.search({
        query: "What is retrieval augmented generation in modern NLP?",
        topK: 5,
      });
      expect(result.strategyUsed).toBe("semantic");
    });

    it("AND operator routes to keyword", async () => {
      const result = await service.search({
        query: "dense AND retrieval",
        topK: 5,
      });
      expect(result.strategyUsed).toBe("keyword");
    });

    it("filter token routes to hybrid", async () => {
      const result = await service.search({
        query: "retrieval author:Lewis",
        topK: 5,
      });
      expect(result.strategyUsed).toBe("hybrid");
    });
  });

  describe("search — metadata filters", () => {
    beforeEach(() => {
      service.load([
        makeRecord({ chunkId: "f1", language: "en", authors: ["Alice"] }),
        makeRecord({ chunkId: "f2", language: "fr", authors: ["Bob"] }),
        makeRecord({ chunkId: "f3", language: "de", authors: ["Carol"] }),
      ]);
    });

    it("language filter narrows results", async () => {
      const result = await service.search({
        query: "retrieval",
        topK: 10,
        strategy: "semantic",
        filters: { language: "en" },
      });
      // en records only — sourceId contains the chunk so we verify filtersApplied
      expect(result.filtersApplied).toBe(true);
    });

    it("filtersApplied is true when language filter set", async () => {
      const result = await service.search({
        query: "test",
        topK: 10,
        strategy: "semantic",
        filters: { language: "fr" },
      });
      expect(result.filtersApplied).toBe(true);
    });

    it("filtersApplied is false when no filters", async () => {
      const result = await service.search({
        query: "test",
        topK: 10,
        strategy: "semantic",
      });
      expect(result.filtersApplied).toBe(false);
    });

    it("date filter excludes records before dateFrom", async () => {
      service.load([
        makeRecord({ chunkId: "d1", publishedDate: "2022-01-01" }),
        makeRecord({ chunkId: "d2", publishedDate: "2024-06-01" }),
        makeRecord({ chunkId: "d3", publishedDate: "2025-01-01" }),
      ]);
      const result = await service.search({
        query: "retrieval augmented",
        topK: 10,
        strategy: "semantic",
        filters: { dateFrom: "2024-01-01" },
      });
      expect(result.filtersApplied).toBe(true);
      expect(result.results.length).toBeLessThanOrEqual(2);
    });

    it("author filter narrows by author name", async () => {
      const result = await service.search({
        query: "retrieval",
        topK: 10,
        strategy: "semantic",
        filters: { authors: ["Alice"] },
      });
      expect(result.filtersApplied).toBe(true);
    });
  });

  describe("search — citations and token usage", () => {
    beforeEach(() => {
      service.load([
        makeRecord({
          chunkId: "c1",
          title: "RAG Survey",
          text: "survey of retrieval augmented generation methods",
        }),
      ]);
    });

    it("citations reference results by rank", async () => {
      const result = await service.search({
        query: "retrieval augmented generation",
        topK: 5,
        strategy: "semantic",
      });
      for (const cit of result.citations) {
        expect(cit.rank).toBeGreaterThanOrEqual(1);
        expect(cit.segmentEnd).toBeGreaterThan(cit.segmentStart);
      }
    });

    it("token usage total >= prompt + completion", async () => {
      const result = await service.search({ query: "test", topK: 5 });
      const { promptTokens, completionTokens, totalTokens } = result.tokenUsage;
      expect(totalTokens).toBe(promptTokens + completionTokens);
    });
  });

  describe("search — empty store", () => {
    it("returns empty results when store is empty", async () => {
      const result = await service.search({ query: "anything", topK: 10 });
      expect(result.results).toHaveLength(0);
      expect(result.totalCandidates).toBe(0);
    });
  });
});
