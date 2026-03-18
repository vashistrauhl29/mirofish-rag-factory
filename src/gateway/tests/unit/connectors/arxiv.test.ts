import { describe, expect, it } from "vitest";

import { ArxivConnector } from "../../../src/connectors/arxiv.js";

describe("ArxivConnector", () => {
  const connector = new ArxivConnector();

  it("has sourcePrefix 'arxiv'", () => {
    expect(connector.sourcePrefix).toBe("arxiv");
  });

  it("returns up to the requested limit", async () => {
    const result = await connector.fetch({ limit: 5 });
    expect(result.records).toHaveLength(5);
  });

  it("returns all 10 records when limit >= 10", async () => {
    const result = await connector.fetch({ limit: 50 });
    expect(result.records).toHaveLength(10);
  });

  it("all records have language 'en'", async () => {
    const result = await connector.fetch({ limit: 10 });
    for (const r of result.records) {
      expect(r.language).toBe("en");
    }
  });

  it("all records have non-empty authors", async () => {
    const result = await connector.fetch({ limit: 10 });
    for (const r of result.records) {
      expect(r.authors.length).toBeGreaterThan(0);
    }
  });

  it("all records have embeddingDim 16", async () => {
    const result = await connector.fetch({ limit: 10 });
    for (const r of result.records) {
      expect(r.embeddingDim).toBe(16);
    }
  });

  it("all chunk IDs are 64-char hex strings", async () => {
    const result = await connector.fetch({ limit: 10 });
    for (const r of result.records) {
      expect(r.chunkId).toMatch(/^[0-9a-f]{64}$/);
    }
  });

  it("all chunk IDs are unique", async () => {
    const result = await connector.fetch({ limit: 10 });
    const ids = result.records.map((r) => r.chunkId);
    expect(new Set(ids).size).toBe(ids.length);
  });

  it("sourcePrefix field matches connector prefix", async () => {
    const result = await connector.fetch({ limit: 3 });
    expect(result.sourcePrefix).toBe("arxiv");
  });

  it("fetchedAt is an ISO-8601 string", async () => {
    const result = await connector.fetch({ limit: 1 });
    expect(() => new Date(result.fetchedAt)).not.toThrow();
    expect(new Date(result.fetchedAt).toISOString()).toBe(result.fetchedAt);
  });

  it("all source IDs start with arxiv prefix", async () => {
    const result = await connector.fetch({ limit: 10 });
    for (const r of result.records) {
      expect(r.sourceId).toMatch(/^arxiv-/);
    }
  });

  it("all URLs start with https://arxiv.example.com", async () => {
    const result = await connector.fetch({ limit: 10 });
    for (const r of result.records) {
      expect(r.url).toMatch(/^https:\/\/arxiv\.example\.com/);
    }
  });
});
