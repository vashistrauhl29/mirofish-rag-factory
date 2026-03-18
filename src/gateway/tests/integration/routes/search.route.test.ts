import Fastify from "fastify";
import { describe, expect, it, beforeAll, afterAll } from "vitest";

import { searchRoutes } from "../../../src/routes/search.js";
import { GenerationService } from "../../../src/services/generation.service.js";
import { SearchService } from "../../../src/services/search.service.js";
import type { ConnectorRecord } from "../../../src/connectors/types.js";
import type { GenerationResponse } from "../../../src/schemas/generation.schema.js";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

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

interface SuccessBody {
  success: boolean;
  data: GenerationResponse;
}

interface ErrorBody {
  success: boolean;
  error: string;
}

// ---------------------------------------------------------------------------
// Suite
// ---------------------------------------------------------------------------

describe("POST /search (search + generation pipeline)", () => {
  const app = Fastify();
  const searchService = new SearchService();
  const generationService = new GenerationService();

  beforeAll(async () => {
    searchService.load([
      makeRecord({ chunkId: "r1", text: "retrieval augmented generation" }),
      makeRecord({
        chunkId: "r2",
        text: "dense vector search embeddings",
        url: "https://arxiv.example.com/abs/001",
      }),
      makeRecord({
        chunkId: "r3",
        text: "transformer language model attention",
        url: "https://arxiv.example.com/abs/002",
      }),
    ]);
    await app.register(searchRoutes(app, searchService, generationService));
    await app.ready();
  });

  afterAll(async () => {
    await app.close();
  });

  // -------------------------------------------------------------------------
  // HTTP status and envelope
  // -------------------------------------------------------------------------

  it("returns 200 for a valid request", async () => {
    const res = await app.inject({
      method: "POST",
      url: "/search",
      payload: { query: "retrieval" },
    });
    expect(res.statusCode).toBe(200);
  });

  it("response envelope has success: true", async () => {
    const res = await app.inject({
      method: "POST",
      url: "/search",
      payload: { query: "retrieval" },
    });
    const body = JSON.parse(res.body) as { success: boolean };
    expect(body.success).toBe(true);
  });

  it("returns 400 for an empty query", async () => {
    const res = await app.inject({
      method: "POST",
      url: "/search",
      payload: { query: "" },
    });
    expect(res.statusCode).toBe(400);
  });

  it("returns 400 when query is missing", async () => {
    const res = await app.inject({
      method: "POST",
      url: "/search",
      payload: {},
    });
    expect(res.statusCode).toBe(400);
  });

  it("returns 400 for invalid topK (zero)", async () => {
    const res = await app.inject({
      method: "POST",
      url: "/search",
      payload: { query: "test", topK: 0 },
    });
    expect(res.statusCode).toBe(400);
  });

  it("error body has success: false and error message", async () => {
    const res = await app.inject({
      method: "POST",
      url: "/search",
      payload: { query: "" },
    });
    const body = JSON.parse(res.body) as ErrorBody;
    expect(body.success).toBe(false);
    expect(typeof body.error).toBe("string");
    expect(body.error.length).toBeGreaterThan(0);
  });

  // -------------------------------------------------------------------------
  // GenerationResponse shape
  // -------------------------------------------------------------------------

  it("response data contains synthesizedText string", async () => {
    const res = await app.inject({
      method: "POST",
      url: "/search",
      payload: { query: "retrieval augmented" },
    });
    const body = JSON.parse(res.body) as SuccessBody;
    expect(typeof body.data.synthesizedText).toBe("string");
    expect(body.data.synthesizedText.length).toBeGreaterThan(0);
  });

  it("synthesizedText contains the query string", async () => {
    const res = await app.inject({
      method: "POST",
      url: "/search",
      payload: { query: "retrieval augmented" },
    });
    const body = JSON.parse(res.body) as SuccessBody;
    expect(body.data.synthesizedText).toContain("retrieval augmented");
  });

  it("synthesizedText ends with the synthesis suffix", async () => {
    const suffix = "\n\nSynthesized answer based on the above sources.";
    const res = await app.inject({
      method: "POST",
      url: "/search",
      payload: { query: "retrieval" },
    });
    const body = JSON.parse(res.body) as SuccessBody;
    expect(body.data.synthesizedText.endsWith(suffix)).toBe(true);
  });

  it("response data echoes the query field", async () => {
    const res = await app.inject({
      method: "POST",
      url: "/search",
      payload: { query: "retrieval augmented" },
    });
    const body = JSON.parse(res.body) as SuccessBody;
    expect(body.data.query).toBe("retrieval augmented");
  });

  it("response data has a citations array", async () => {
    const res = await app.inject({
      method: "POST",
      url: "/search",
      payload: { query: "retrieval augmented", topK: 5, strategy: "semantic" },
    });
    const body = JSON.parse(res.body) as SuccessBody;
    expect(Array.isArray(body.data.citations)).toBe(true);
  });

  it("citations have correct shape when results are present", async () => {
    const res = await app.inject({
      method: "POST",
      url: "/search",
      payload: {
        query: "retrieval augmented generation",
        topK: 3,
        strategy: "semantic",
      },
    });
    const body = JSON.parse(res.body) as SuccessBody;
    for (const cit of body.data.citations) {
      expect(typeof cit.chunkId).toBe("string");
      expect(typeof cit.segmentStart).toBe("number");
      expect(typeof cit.segmentEnd).toBe("number");
      expect(cit.segmentEnd).toBeGreaterThanOrEqual(cit.segmentStart);
    }
  });

  // -------------------------------------------------------------------------
  // tokenUsage
  // -------------------------------------------------------------------------

  it("tokenUsage has promptTokens, completionTokens, totalTokens", async () => {
    const res = await app.inject({
      method: "POST",
      url: "/search",
      payload: { query: "retrieval" },
    });
    const body = JSON.parse(res.body) as SuccessBody;
    const { tokenUsage } = body.data;
    expect(typeof tokenUsage.promptTokens).toBe("number");
    expect(typeof tokenUsage.completionTokens).toBe("number");
    expect(typeof tokenUsage.totalTokens).toBe("number");
  });

  it("tokenUsage.totalTokens equals promptTokens + completionTokens", async () => {
    const res = await app.inject({
      method: "POST",
      url: "/search",
      payload: { query: "retrieval" },
    });
    const body = JSON.parse(res.body) as SuccessBody;
    const { promptTokens, completionTokens, totalTokens } = body.data.tokenUsage;
    expect(promptTokens + completionTokens).toBe(totalTokens);
  });

  // -------------------------------------------------------------------------
  // Strategy, metadata, truncation
  // -------------------------------------------------------------------------

  it("strategyUsed reflects the explicit strategy override", async () => {
    const res = await app.inject({
      method: "POST",
      url: "/search",
      payload: { query: "test", strategy: "keyword" },
    });
    const body = JSON.parse(res.body) as SuccessBody;
    expect(body.data.strategyUsed).toBe("keyword");
  });

  it("totalSources is a non-negative integer", async () => {
    const res = await app.inject({
      method: "POST",
      url: "/search",
      payload: { query: "retrieval" },
    });
    const body = JSON.parse(res.body) as SuccessBody;
    expect(typeof body.data.totalSources).toBe("number");
    expect(body.data.totalSources).toBeGreaterThanOrEqual(0);
  });

  it("truncated is false under default config for a short query", async () => {
    const res = await app.inject({
      method: "POST",
      url: "/search",
      payload: { query: "retrieval" },
    });
    const body = JSON.parse(res.body) as SuccessBody;
    expect(body.data.truncated).toBe(false);
  });

  it("generatedAt is a valid ISO-8601 timestamp", async () => {
    const before = Date.now();
    const res = await app.inject({
      method: "POST",
      url: "/search",
      payload: { query: "retrieval" },
    });
    const after = Date.now();
    const body = JSON.parse(res.body) as SuccessBody;
    const ts = new Date(body.data.generatedAt).getTime();
    expect(ts).toBeGreaterThanOrEqual(before);
    expect(ts).toBeLessThanOrEqual(after);
  });

  // -------------------------------------------------------------------------
  // Generation config passthrough
  // -------------------------------------------------------------------------

  it("accepts generation config in the request body without error", async () => {
    const res = await app.inject({
      method: "POST",
      url: "/search",
      payload: {
        query: "retrieval augmented generation",
        generation: { maxTokens: 500, temperature: 0.5 },
      },
    });
    expect(res.statusCode).toBe(200);
  });

  it("returns 400 for invalid generation config (maxTokens too high)", async () => {
    const res = await app.inject({
      method: "POST",
      url: "/search",
      payload: {
        query: "test",
        generation: { maxTokens: 99999 },
      },
    });
    expect(res.statusCode).toBe(400);
  });
});
