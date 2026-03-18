import { readFile, writeFile, mkdir } from "fs/promises";
import { join } from "path";
import { tmpdir } from "os";
import { describe, expect, it, beforeAll } from "vitest";

import { BlueprintService } from "../../../src/services/blueprint.service.js";

const VALID_BLUEPRINT = {
  schema_version: "1.0",
  generated_at: "2026-03-17T02:54:52.295380+00:00",
  pipeline: {
    vector_store: { records_ingested: 50, records_skipped: 0, embedding_dim: 16 },
    orchestrator: { semantic_weight: 0.7, keyword_weight: 0.3, overfetch_factor: 20 },
    generator: { max_tokens: 256, model_name: "gpt-3.5-turbo", template: "default" },
  },
  dataset: {
    total_chunks: 50,
    source_groups: { arxiv: 10, blog: 10, docs: 10, news: 10, research: 10 },
    languages: { en: 35, fr: 5, de: 3, es: 3, zh: 4 },
    date_range: { earliest: "2023-03-01", latest: "2025-07-01" },
  },
  query_results: [],
  aggregate_metrics: {
    total_queries: 20,
    strategy_distribution: { semantic: 5, hybrid: 8, keyword: 7 },
    strategy_accuracy: 0.8,
    total_tokens: 3373,
    mean_prompt_tokens: 162.35,
    mean_completion_tokens: 6.3,
    mean_results_returned: 5.45,
    mean_citations_per_query: 5.2,
    filters_applied_count: 9,
    queries_with_zero_results: 1,
  },
  architecture_spec: {
    retrieval_pattern: "RAG",
    chunking_strategy: "SemanticChunker(512 tokens, 64 overlap)",
    embedding_model: "stub-minilm-16d (query-hash seeded)",
    search_strategies: ["SEMANTIC", "KEYWORD", "HYBRID"],
    normalisation: "min-max per dimension in hybrid mode",
    metadata_filtering: "post-search over-fetch (factor=20)",
    generation: "template-fill with tiktoken cl100k_base accounting",
    citation_tracking: "character-offset mapping",
  },
};

describe("BlueprintService", () => {
  let tmpDir: string;
  let validPath: string;

  beforeAll(async () => {
    tmpDir = join(tmpdir(), `gateway-test-${Date.now().toString()}`);
    await mkdir(tmpDir, { recursive: true });
    validPath = join(tmpDir, "blueprint.json");
    await writeFile(validPath, JSON.stringify(VALID_BLUEPRINT));
  });

  it("isLoaded() returns false before load()", () => {
    const svc = new BlueprintService();
    expect(svc.isLoaded()).toBe(false);
  });

  it("load() returns a Blueprint object", async () => {
    const svc = new BlueprintService();
    const bp = await svc.load(validPath);
    expect(bp.schema_version).toBe("1.0");
  });

  it("isLoaded() returns true after load()", async () => {
    const svc = new BlueprintService();
    await svc.load(validPath);
    expect(svc.isLoaded()).toBe(true);
  });

  it("getBlueprint() returns full blueprint", async () => {
    const svc = new BlueprintService();
    await svc.load(validPath);
    const bp = svc.getBlueprint();
    expect(bp.dataset.total_chunks).toBe(50);
  });

  it("getArchitectureSpec() exposes retrieval_pattern", async () => {
    const svc = new BlueprintService();
    await svc.load(validPath);
    expect(svc.getArchitectureSpec().retrieval_pattern).toBe("RAG");
  });

  it("getAggregateMetrics() exposes strategy_accuracy", async () => {
    const svc = new BlueprintService();
    await svc.load(validPath);
    expect(svc.getAggregateMetrics().strategy_accuracy).toBe(0.8);
  });

  it("getDataset() exposes total_chunks", async () => {
    const svc = new BlueprintService();
    await svc.load(validPath);
    expect(svc.getDataset().total_chunks).toBe(50);
  });

  it("getPipeline() exposes embedding_dim", async () => {
    const svc = new BlueprintService();
    await svc.load(validPath);
    expect(svc.getPipeline().vector_store.embedding_dim).toBe(16);
  });

  it("getBlueprint() throws if not loaded", () => {
    const svc = new BlueprintService();
    expect(() => svc.getBlueprint()).toThrow();
  });

  it("load() throws on invalid JSON", async () => {
    const badPath = join(tmpDir, "bad.json");
    await writeFile(badPath, "not-json");
    const svc = new BlueprintService();
    await expect(svc.load(badPath)).rejects.toThrow();
  });

  it("load() throws on schema mismatch", async () => {
    const badSchemaPath = join(tmpDir, "bad-schema.json");
    await writeFile(badSchemaPath, JSON.stringify({ schema_version: 1 }));
    const svc = new BlueprintService();
    await expect(svc.load(badSchemaPath)).rejects.toThrow();
  });

  it("load() throws on missing file", async () => {
    const svc = new BlueprintService();
    await expect(svc.load("/nonexistent/blueprint.json")).rejects.toThrow();
  });

  it("loads the real blueprint.json successfully", async () => {
    // Read the actual blueprint.json written by Phase 1 run_assessment
    const projectRoot = new URL("../../../../..", import.meta.url).pathname;
    const realPath = join(projectRoot, "blueprint.json");
    let exists = true;
    try {
      await readFile(realPath);
    } catch {
      exists = false;
    }
    if (!exists) return; // skip if not present in CI

    const svc = new BlueprintService();
    const bp = await svc.load(realPath);
    expect(bp.schema_version).toBe("1.0");
    expect(bp.dataset.total_chunks).toBeGreaterThan(0);
  });
});
