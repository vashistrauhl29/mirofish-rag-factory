import { describe, expect, it } from "vitest";

import {
  SearchRequestSchema,
  SearchResponseSchema,
} from "../../../src/schemas/search.schema.js";

describe("SearchRequestSchema", () => {
  it("parses a minimal valid request", () => {
    const result = SearchRequestSchema.parse({ query: "test" });
    expect(result.query).toBe("test");
    expect(result.topK).toBe(10); // default
  });

  it("accepts all search strategies", () => {
    for (const strategy of ["semantic", "keyword", "hybrid"] as const) {
      const result = SearchRequestSchema.parse({ query: "q", strategy });
      expect(result.strategy).toBe(strategy);
    }
  });

  it("rejects empty query", () => {
    expect(() => SearchRequestSchema.parse({ query: "" })).toThrow();
  });

  it("rejects query over 1000 chars", () => {
    expect(() => SearchRequestSchema.parse({ query: "a".repeat(1001) })).toThrow();
  });

  it("rejects topK < 1", () => {
    expect(() => SearchRequestSchema.parse({ query: "q", topK: 0 })).toThrow();
  });

  it("rejects topK > 50", () => {
    expect(() => SearchRequestSchema.parse({ query: "q", topK: 51 })).toThrow();
  });

  it("rejects invalid strategy", () => {
    expect(() =>
      SearchRequestSchema.parse({ query: "q", strategy: "fuzzy" }),
    ).toThrow();
  });

  it("accepts filters with language", () => {
    const result = SearchRequestSchema.parse({
      query: "q",
      filters: { language: "en" },
    });
    expect(result.filters?.language).toBe("en");
  });

  it("rejects language not exactly 2 chars", () => {
    expect(() =>
      SearchRequestSchema.parse({ query: "q", filters: { language: "eng" } }),
    ).toThrow();
  });

  it("accepts filters with valid dateFrom", () => {
    const result = SearchRequestSchema.parse({
      query: "q",
      filters: { dateFrom: "2024-01-01" },
    });
    expect(result.filters?.dateFrom).toBe("2024-01-01");
  });

  it("rejects filters with invalid dateFrom format", () => {
    expect(() =>
      SearchRequestSchema.parse({
        query: "q",
        filters: { dateFrom: "01-01-2024" },
      }),
    ).toThrow();
  });

  it("accepts filters with sourceTypes array", () => {
    const result = SearchRequestSchema.parse({
      query: "q",
      filters: { sourceTypes: ["arxiv", "blog"] },
    });
    expect(result.filters?.sourceTypes).toEqual(["arxiv", "blog"]);
  });

  it("accepts authors array", () => {
    const result = SearchRequestSchema.parse({
      query: "q",
      filters: { authors: ["Lewis"] },
    });
    expect(result.filters?.authors).toEqual(["Lewis"]);
  });
});

describe("SearchResponseSchema", () => {
  it("parses a valid response", () => {
    const raw = {
      query: "test",
      strategyUsed: "semantic",
      results: [],
      citations: [],
      tokenUsage: { promptTokens: 10, completionTokens: 5, totalTokens: 15 },
      totalCandidates: 50,
      filtersApplied: false,
      retrievedAt: new Date().toISOString(),
    };
    const result = SearchResponseSchema.parse(raw);
    expect(result.query).toBe("test");
  });

  it("rejects invalid strategyUsed", () => {
    const raw = {
      query: "test",
      strategyUsed: "invalid",
      results: [],
      citations: [],
      tokenUsage: { promptTokens: 0, completionTokens: 0, totalTokens: 0 },
      totalCandidates: 0,
      filtersApplied: false,
      retrievedAt: new Date().toISOString(),
    };
    expect(() => SearchResponseSchema.parse(raw)).toThrow();
  });
});
