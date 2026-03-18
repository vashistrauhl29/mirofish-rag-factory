import { describe, expect, it, beforeEach } from "vitest";

import { GenerationService } from "../../../src/services/generation.service.js";
import type { GenerationRequest } from "../../../src/schemas/generation.schema.js";
import type {
  SearchResponse,
  SearchResultItem,
} from "../../../src/schemas/search.schema.js";
import type { SearchStrategy } from "../../../src/schemas/shared.schema.js";

// ---------------------------------------------------------------------------
// Test helpers
// ---------------------------------------------------------------------------

const SYNTHESIS_SUFFIX = "\n\nSynthesized answer based on the above sources.";
const CHARS_PER_TOKEN = 4;

function makeResult(overrides: Partial<SearchResultItem> = {}): SearchResultItem {
  return {
    chunkId: "chunk-0",
    score: 0.9,
    rank: 1,
    text: "retrieval augmented generation knowledge base",
    title: "RAG Paper",
    sourceId: "arxiv-001",
    url: "https://example.com/doc/1",
    ...overrides,
  };
}

function makeSearchResponse(
  results: SearchResultItem[] = [],
  strategy: SearchStrategy = "semantic",
): SearchResponse {
  return {
    query: "test query",
    strategyUsed: strategy,
    results,
    citations: [],
    tokenUsage: { promptTokens: 100, completionTokens: 12, totalTokens: 112 },
    totalCandidates: results.length,
    filtersApplied: false,
    retrievedAt: new Date().toISOString(),
  };
}

function makeRequest(overrides: Partial<GenerationRequest> = {}): GenerationRequest {
  return {
    query: "test query",
    searchResponse: makeSearchResponse(),
    ...overrides,
  };
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

describe("GenerationService", () => {
  let service: GenerationService;

  beforeEach(() => {
    service = new GenerationService();
  });

  // -------------------------------------------------------------------------
  // Empty results
  // -------------------------------------------------------------------------

  describe("generate — empty results", () => {
    it("synthesizedText contains the query", async () => {
      const res = await service.generate(makeRequest({ query: "my query" }));
      expect(res.synthesizedText).toContain("my query");
    });

    it("synthesizedText contains the strategy label", async () => {
      const res = await service.generate(
        makeRequest({ searchResponse: makeSearchResponse([], "keyword") }),
      );
      expect(res.synthesizedText).toContain("keyword");
    });

    it("synthesizedText ends with the synthesis suffix", async () => {
      const res = await service.generate(makeRequest());
      expect(res.synthesizedText.endsWith(SYNTHESIS_SUFFIX)).toBe(true);
    });

    it("citations is an empty array", async () => {
      const res = await service.generate(makeRequest());
      expect(res.citations).toHaveLength(0);
    });

    it("truncated is false", async () => {
      const res = await service.generate(makeRequest());
      expect(res.truncated).toBe(false);
    });

    it("totalSources is 0", async () => {
      const res = await service.generate(makeRequest());
      expect(res.totalSources).toBe(0);
    });

    it("tokenUsage.totalTokens is greater than 0", async () => {
      const res = await service.generate(makeRequest());
      expect(res.tokenUsage.totalTokens).toBeGreaterThan(0);
    });
  });

  // -------------------------------------------------------------------------
  // Single result — citation offsets
  // -------------------------------------------------------------------------

  describe("generate — single result", () => {
    const title = "Test Title";
    const text = "test body text";
    const query = "test query";

    it("produces exactly one citation", async () => {
      const res = await service.generate(
        makeRequest({
          query,
          searchResponse: makeSearchResponse([makeResult({ rank: 1, title, text })]),
        }),
      );
      expect(res.citations).toHaveLength(1);
    });

    it("citation rank matches result rank", async () => {
      const res = await service.generate(
        makeRequest({
          query,
          searchResponse: makeSearchResponse([makeResult({ rank: 1, title, text })]),
        }),
      );
      expect(res.citations[0]?.rank).toBe(1);
    });

    it("citation segmentStart points to the opening bracket in synthesizedText", async () => {
      const res = await service.generate(
        makeRequest({
          query,
          searchResponse: makeSearchResponse([makeResult({ rank: 1, title, text })]),
        }),
      );
      const { synthesizedText, citations } = res;
      const { segmentStart, segmentEnd } = citations[0]!;
      const block = `[1] ${title}\n${text}`;
      expect(segmentStart).toBe(synthesizedText.indexOf(block));
      expect(segmentEnd).toBe(segmentStart + block.length);
    });

    it("the slice [segmentStart, segmentEnd] equals the block string", async () => {
      const res = await service.generate(
        makeRequest({
          query,
          searchResponse: makeSearchResponse([makeResult({ rank: 1, title, text })]),
        }),
      );
      const { synthesizedText, citations } = res;
      const { segmentStart, segmentEnd } = citations[0]!;
      expect(synthesizedText.slice(segmentStart, segmentEnd)).toBe(
        `[1] ${title}\n${text}`,
      );
    });
  });

  // -------------------------------------------------------------------------
  // Multiple results — ordering and non-overlap
  // -------------------------------------------------------------------------

  describe("generate — multiple results", () => {
    const results = [
      makeResult({ chunkId: "c1", rank: 1, title: "Alpha", text: "alpha content" }),
      makeResult({
        chunkId: "c2",
        rank: 2,
        title: "Beta",
        text: "beta content",
        url: "https://example.com/doc/2",
      }),
      makeResult({
        chunkId: "c3",
        rank: 3,
        title: "Gamma",
        text: "gamma content",
        url: "https://example.com/doc/3",
      }),
    ];

    it("produces one citation per result", async () => {
      const res = await service.generate(
        makeRequest({ searchResponse: makeSearchResponse(results) }),
      );
      expect(res.citations).toHaveLength(3);
    });

    it("citations are in rank order", async () => {
      const res = await service.generate(
        makeRequest({ searchResponse: makeSearchResponse(results) }),
      );
      expect(res.citations.map((c) => c.rank)).toEqual([1, 2, 3]);
    });

    it("citations are non-overlapping (segmentEnd[N] <= segmentStart[N+1])", async () => {
      const res = await service.generate(
        makeRequest({ searchResponse: makeSearchResponse(results) }),
      );
      const { citations } = res;
      for (let i = 0; i < citations.length - 1; i++) {
        expect(citations[i]!.segmentEnd).toBeLessThanOrEqual(
          citations[i + 1]!.segmentStart,
        );
      }
    });

    it("each citation slice equals its block string", async () => {
      const res = await service.generate(
        makeRequest({ searchResponse: makeSearchResponse(results) }),
      );
      const { synthesizedText, citations } = res;
      citations.forEach((cit, i) => {
        const r = results[i]!;
        const expected = `[${r.rank.toString()}] ${r.title}\n${r.text}`;
        expect(synthesizedText.slice(cit.segmentStart, cit.segmentEnd)).toBe(expected);
      });
    });
  });

  // -------------------------------------------------------------------------
  // Token usage — independent component accounting
  // -------------------------------------------------------------------------

  describe("token usage", () => {
    it("promptTokens + completionTokens equals totalTokens", async () => {
      const res = await service.generate(
        makeRequest({ searchResponse: makeSearchResponse([makeResult()]) }),
      );
      const { promptTokens, completionTokens, totalTokens } = res.tokenUsage;
      expect(promptTokens + completionTokens).toBe(totalTokens);
    });

    it("completionTokens equals ceil(SYNTHESIS_SUFFIX.length / 4)", async () => {
      const expected = Math.ceil(SYNTHESIS_SUFFIX.length / CHARS_PER_TOKEN);
      const res = await service.generate(makeRequest());
      expect(res.tokenUsage.completionTokens).toBe(expected);
    });

    it("promptTokens reflects the actual prompt string length", async () => {
      const res = await service.generate(makeRequest({ query: "simple" }));
      // synthesizedText = promptText + SYNTHESIS_SUFFIX
      const promptText = res.synthesizedText.slice(
        0,
        res.synthesizedText.length - SYNTHESIS_SUFFIX.length,
      );
      const expected = Math.ceil(promptText.length / CHARS_PER_TOKEN);
      expect(res.tokenUsage.promptTokens).toBe(expected);
    });

    it("completionTokens is stable regardless of result count", async () => {
      const expected = Math.ceil(SYNTHESIS_SUFFIX.length / CHARS_PER_TOKEN);
      const [empty, withResults] = await Promise.all([
        service.generate(makeRequest()),
        service.generate(
          makeRequest({ searchResponse: makeSearchResponse([makeResult()]) }),
        ),
      ]);
      expect(empty.tokenUsage.completionTokens).toBe(expected);
      expect(withResults.tokenUsage.completionTokens).toBe(expected);
    });
  });

  // -------------------------------------------------------------------------
  // Truncation
  // -------------------------------------------------------------------------

  describe("truncation", () => {
    it("truncated=true when maxTokens is very small", async () => {
      const res = await service.generate(
        makeRequest({
          config: { maxTokens: 5, temperature: 0 },
          searchResponse: makeSearchResponse([makeResult()]),
        }),
      );
      expect(res.truncated).toBe(true);
    });

    it("synthesizedText contains '...' when truncated", async () => {
      const res = await service.generate(
        makeRequest({
          config: { maxTokens: 5, temperature: 0 },
          searchResponse: makeSearchResponse([makeResult()]),
        }),
      );
      expect(res.synthesizedText).toContain("...");
    });

    it("synthesis suffix still appended after truncation", async () => {
      const res = await service.generate(
        makeRequest({
          config: { maxTokens: 5, temperature: 0 },
          searchResponse: makeSearchResponse([makeResult()]),
        }),
      );
      expect(res.synthesizedText.endsWith(SYNTHESIS_SUFFIX)).toBe(true);
    });

    it("citations are empty when truncation removes all blocks", async () => {
      const res = await service.generate(
        makeRequest({
          config: { maxTokens: 5, temperature: 0 },
          searchResponse: makeSearchResponse([makeResult()]),
        }),
      );
      // With maxTokens=5 the prompt is cut to "...", so no block is findable.
      expect(res.citations).toHaveLength(0);
    });

    it("token usage remains consistent after truncation", async () => {
      const res = await service.generate(
        makeRequest({
          config: { maxTokens: 20, temperature: 0 },
          searchResponse: makeSearchResponse([makeResult({ text: "a".repeat(500) })]),
        }),
      );
      const { promptTokens, completionTokens, totalTokens } = res.tokenUsage;
      expect(promptTokens + completionTokens).toBe(totalTokens);
    });

    it("truncated=false when maxTokens is very large", async () => {
      const res = await service.generate(
        makeRequest({
          config: { maxTokens: 32000, temperature: 0 },
          searchResponse: makeSearchResponse([makeResult()]),
        }),
      );
      expect(res.truncated).toBe(false);
    });
  });

  // -------------------------------------------------------------------------
  // Metadata fields
  // -------------------------------------------------------------------------

  describe("metadata", () => {
    it("strategyUsed mirrors the searchResponse strategy", async () => {
      const res = await service.generate(
        makeRequest({ searchResponse: makeSearchResponse([], "hybrid") }),
      );
      expect(res.strategyUsed).toBe("hybrid");
    });

    it("totalSources equals searchResponse.results.length", async () => {
      const results = [
        makeResult({ rank: 1 }),
        makeResult({ chunkId: "c2", rank: 2, url: "https://example.com/doc/2" }),
      ];
      const res = await service.generate(
        makeRequest({ searchResponse: makeSearchResponse(results) }),
      );
      expect(res.totalSources).toBe(2);
    });

    it("query is echoed back in the response", async () => {
      const res = await service.generate(makeRequest({ query: "unique query string" }));
      expect(res.query).toBe("unique query string");
    });

    it("generatedAt is a valid ISO-8601 timestamp", async () => {
      const before = Date.now();
      const res = await service.generate(makeRequest());
      const after = Date.now();
      const ts = new Date(res.generatedAt).getTime();
      expect(ts).toBeGreaterThanOrEqual(before);
      expect(ts).toBeLessThanOrEqual(after);
    });

    it("config defaults applied when config is omitted — normal input not truncated", async () => {
      // Default maxTokens=4096; a typical short response is well under that.
      const res = await service.generate(
        makeRequest({ searchResponse: makeSearchResponse([makeResult()]) }),
      );
      expect(res.truncated).toBe(false);
    });
  });
});
