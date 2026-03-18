/**
 * Unit and integration tests for system_validation.ts.
 *
 * Pure function tests (parseFiltersFromQuery, calculateLeapfrogIndex) run
 * without any I/O. Integration tests for runValidation mock the file system
 * and connector fetches via vi.mock / vi.spyOn.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { writeFileSync, readFileSync } from "fs";

import {
  parseFiltersFromQuery,
  calculateLeapfrogIndex,
  runValidation,
  type ParsedQuery,
  type LeapfrogIndex,
} from "../../../src/scripts/system_validation.js";

// ---------------------------------------------------------------------------
// parseFiltersFromQuery — 10 tests
// ---------------------------------------------------------------------------

describe("parseFiltersFromQuery — no tokens", () => {
  it("returns empty filters for a plain semantic query", () => {
    const result: ParsedQuery = parseFiltersFromQuery(
      "What is retrieval augmented generation?",
    );
    expect(result.rawQuery).toBe("What is retrieval augmented generation?");
    expect(result.filters).toEqual({});
  });

  it("preserves the original raw query string unchanged", () => {
    const q = "dense OR sparse retrieval ranking";
    expect(parseFiltersFromQuery(q).rawQuery).toBe(q);
  });
});

describe("parseFiltersFromQuery — author token", () => {
  it("extracts a single author into filters.authors", () => {
    const { filters } = parseFiltersFromQuery(
      "retrieval augmented generation author:Lewis",
    );
    expect(filters.authors).toEqual(["Lewis"]);
  });

  it("extracts multiple author tokens into filters.authors", () => {
    const { filters } = parseFiltersFromQuery(
      "embeddings author:Lewis author:Reimers",
    );
    expect(filters.authors).toEqual(["Lewis", "Reimers"]);
  });
});

describe("parseFiltersFromQuery — lang token", () => {
  it("extracts lang:fr into filters.language", () => {
    const { filters } = parseFiltersFromQuery("modèles langage génération lang:fr");
    expect(filters.language).toBe("fr");
  });

  it("extracts lang:de correctly", () => {
    const { filters } = parseFiltersFromQuery("Sprachmodelle lang:de");
    expect(filters.language).toBe("de");
  });
});

describe("parseFiltersFromQuery — type token", () => {
  it("extracts type:arxiv into filters.sourceTypes", () => {
    const { filters } = parseFiltersFromQuery("dense retrieval type:arxiv");
    expect(filters.sourceTypes).toEqual(["arxiv"]);
  });

  it("extracts multiple type tokens", () => {
    const { filters } = parseFiltersFromQuery("RAG type:arxiv type:news");
    expect(filters.sourceTypes).toEqual(["arxiv", "news"]);
  });
});

describe("parseFiltersFromQuery — date range tokens", () => {
  it("extracts from: and to: into dateFrom / dateTo", () => {
    const { filters } = parseFiltersFromQuery(
      "large language model advances from:2024-01-01 to:2025-12-31",
    );
    expect(filters.dateFrom).toBe("2024-01-01");
    expect(filters.dateTo).toBe("2025-12-31");
  });

  it("extracts only from: when to: is absent", () => {
    const { filters } = parseFiltersFromQuery("embedding fine-tuning from:2023-01-01");
    expect(filters.dateFrom).toBe("2023-01-01");
    expect(filters.dateTo).toBeUndefined();
  });
});

describe("parseFiltersFromQuery — combined tokens", () => {
  it("extracts all five filter types simultaneously", () => {
    const { filters } = parseFiltersFromQuery(
      "retrieval generation author:Lewis lang:en type:arxiv from:2023-01-01 to:2025-12-31",
    );
    expect(filters.authors).toEqual(["Lewis"]);
    expect(filters.language).toBe("en");
    expect(filters.sourceTypes).toEqual(["arxiv"]);
    expect(filters.dateFrom).toBe("2023-01-01");
    expect(filters.dateTo).toBe("2025-12-31");
  });
});

// ---------------------------------------------------------------------------
// calculateLeapfrogIndex — 8 tests
// ---------------------------------------------------------------------------

describe("calculateLeapfrogIndex — formula correctness", () => {
  it("returns PARITY when p2 matches p1 exactly with perfect citation precision", () => {
    const result: LeapfrogIndex = calculateLeapfrogIndex(0.8, 0.8, 1.0);
    // ratio = 1.0, precision = 1.0 → index = 0.6 * 1.0 + 0.4 * 1.0 = 1.0
    expect(result.index).toBeCloseTo(1.0);
    expect(result.verdict).toBe("PARITY");
  });

  it("returns LEAPFROG when p2 accuracy exceeds p1 with good citations", () => {
    // ratio = min(1.0/0.8, 2) = 1.25, precision = 1.2 → index = 0.75 + 0.48 = 1.23
    const result = calculateLeapfrogIndex(0.8, 1.0, 1.2);
    expect(result.index).toBeGreaterThan(1.05);
    expect(result.verdict).toBe("LEAPFROG");
  });

  it("returns REGRESSION when p2 accuracy is significantly lower than p1", () => {
    // ratio = 0.5/0.8 = 0.625, precision = 0.8 → index = 0.375 + 0.32 = 0.695
    const result = calculateLeapfrogIndex(0.8, 0.5, 0.8);
    expect(result.index).toBeLessThan(0.95);
    expect(result.verdict).toBe("REGRESSION");
  });

  it("caps strategyAccuracyRatio at 2.0", () => {
    const result = calculateLeapfrogIndex(0.1, 1.0, 1.0);
    expect(result.strategyAccuracyRatio).toBe(2.0);
  });

  it("handles p1Accuracy === 0 without division by zero", () => {
    const result = calculateLeapfrogIndex(0, 0.9, 1.0);
    expect(result.strategyAccuracyRatio).toBe(2.0);
    expect(result.verdict).toBe("LEAPFROG");
  });

  it("index is exactly at PARITY lower boundary (0.95)", () => {
    // Need: 0.6 * ratio + 0.4 * precision = 0.95
    // With ratio = 1.0, precision = 0.875: 0.6 + 0.35 = 0.95
    const result = calculateLeapfrogIndex(1.0, 1.0, 0.875);
    expect(result.index).toBeCloseTo(0.95, 5);
    expect(result.verdict).toBe("PARITY");
  });

  it("correctly computes strategyAccuracyRatio and citationOffsetPrecision", () => {
    const result = calculateLeapfrogIndex(0.8, 0.8, 1.15);
    expect(result.strategyAccuracyRatio).toBeCloseTo(1.0);
    expect(result.citationOffsetPrecision).toBeCloseTo(1.15);
  });

  it("returns PARITY at the upper boundary (exactly 1.05)", () => {
    // 0.6 * 1.0 + 0.4 * 1.125 = 0.6 + 0.45 = 1.05
    const result = calculateLeapfrogIndex(1.0, 1.0, 1.125);
    expect(result.index).toBeCloseTo(1.05, 5);
    // 1.05 is NOT > 1.05, so verdict is PARITY
    expect(result.verdict).toBe("PARITY");
  });
});

// ---------------------------------------------------------------------------
// runValidation — 4 integration tests
// ---------------------------------------------------------------------------

vi.mock("fs", async (importOriginal) => {
  const actual = await importOriginal<typeof import("fs")>();
  return {
    ...actual,
    readFileSync: vi.fn(actual.readFileSync),
    writeFileSync: vi.fn(),
  };
});

const MINIMAL_BLUEPRINT = {
  schema_version: "1.0",
  generated_at: "2026-03-18T00:00:00.000Z",
  pipeline: {
    vector_store: { records_ingested: 10, records_skipped: 0, embedding_dim: 16 },
    orchestrator: { semantic_weight: 0.7, keyword_weight: 0.3, overfetch_factor: 20 },
    generator: { max_tokens: 256, model_name: "gpt-3.5-turbo", template: "default" },
  },
  dataset: {
    total_chunks: 10,
    source_groups: { arxiv: 10 },
    languages: { en: 10 },
    date_range: { earliest: "2023-01-01", latest: "2025-01-01" },
  },
  aggregate_metrics: {
    total_queries: 2,
    strategy_distribution: { semantic: 2 },
    strategy_accuracy: 0.8,
    total_tokens: 512,
    mean_prompt_tokens: 200,
    mean_completion_tokens: 10,
    mean_results_returned: 5,
    mean_citations_per_query: 5.0,
    filters_applied_count: 0,
    queries_with_zero_results: 0,
  },
  architecture_spec: {
    retrieval_pattern: "RAG",
    chunking_strategy: "512t",
    embedding_model: "stub",
    search_strategies: ["SEMANTIC"],
    normalisation: "min-max",
    metadata_filtering: "post-search",
    generation: "template",
    citation_tracking: "char-offset",
  },
  query_results: [
    {
      label: "sem_01",
      raw_query: "What is retrieval augmented generation?",
      top_k: 5,
      expected_strategy: "semantic",
      actual_strategy: "semantic",
      strategy_match: true,
      filters_applied: false,
      results_returned: 5,
      top1_score: 0.9,
      total_candidates: 10,
      token_usage: { prompt_tokens: 200, completion_tokens: 10, total_tokens: 210 },
      citation_count: 5,
      mean_segment_length: 90,
      retrieval_strategy: "semantic",
    },
    {
      label: "sem_02",
      raw_query: "How do dense retrieval models compare to sparse methods?",
      top_k: 5,
      expected_strategy: "semantic",
      actual_strategy: "semantic",
      strategy_match: true,
      filters_applied: false,
      results_returned: 5,
      top1_score: 0.85,
      total_candidates: 10,
      token_usage: { prompt_tokens: 195, completion_tokens: 10, total_tokens: 205 },
      citation_count: 5,
      mean_segment_length: 95,
      retrieval_strategy: "semantic",
    },
  ],
};

describe("runValidation — integration", () => {
  beforeEach(() => {
    vi.mocked(readFileSync).mockImplementation((path, encoding) => {
      if (typeof path === "string" && path.includes("blueprint")) {
        return JSON.stringify(MINIMAL_BLUEPRINT);
      }
      // Fall through to real readFileSync for other paths
      const actual = vi.importActual<typeof import("fs")>("fs");
      return String(actual);
    });
    vi.mocked(writeFileSync).mockImplementation(() => undefined);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("produces a ValidationReport with correct structure", async () => {
    vi.mocked(readFileSync).mockReturnValue(JSON.stringify(MINIMAL_BLUEPRINT));

    const report = await runValidation({
      blueprintPath: "blueprint.json",
      outputPath: "validation_report.json",
    });

    expect(report).toHaveProperty("generatedAt");
    expect(report).toHaveProperty("leapfrogIndex");
    expect(report).toHaveProperty("queryResults");
    expect(report.queryResults).toHaveLength(2);
    expect(report.p1Baseline.strategyAccuracy).toBe(0.8);
    expect(report.p1Baseline.meanCitationsPerQuery).toBe(5.0);
  });

  it("writes the report to the output path", async () => {
    vi.mocked(readFileSync).mockReturnValue(JSON.stringify(MINIMAL_BLUEPRINT));

    await runValidation({
      blueprintPath: "blueprint.json",
      outputPath: "validation_report.json",
    });

    expect(vi.mocked(writeFileSync)).toHaveBeenCalledOnce();
    const [, content] = vi.mocked(writeFileSync).mock.calls[0]!;
    const report = JSON.parse(String(content));
    expect(report).toHaveProperty("leapfrogIndex");
  });

  it("computes p2Results.queriesRun equal to the number of query_results", async () => {
    vi.mocked(readFileSync).mockReturnValue(JSON.stringify(MINIMAL_BLUEPRINT));

    const report = await runValidation({
      blueprintPath: "blueprint.json",
      outputPath: "validation_report.json",
    });

    expect(report.p2Results.queriesRun).toBe(2);
  });

  it("produces a leapfrogIndex verdict that is one of the three allowed values", async () => {
    vi.mocked(readFileSync).mockReturnValue(JSON.stringify(MINIMAL_BLUEPRINT));

    const report = await runValidation({
      blueprintPath: "blueprint.json",
      outputPath: "validation_report.json",
    });

    expect(["LEAPFROG", "PARITY", "REGRESSION"]).toContain(
      report.leapfrogIndex.verdict,
    );
  });
});
