/**
 * system_validation.ts — Phase 2 Leapfrog Index validation script.
 *
 * Loads blueprint.json, extracts the 20-query matrix, executes each query
 * through the SearchService → GenerationService pipeline, and produces a
 * validation_report.json that includes the Leapfrog Index score.
 *
 * Leapfrog Index formula:
 *   strategyAccuracyRatio = min(p2Accuracy / p1Accuracy, 2.0)
 *   index = 0.6 × strategyAccuracyRatio + 0.4 × citationOffsetPrecision
 *
 * Verdicts: LEAPFROG > 1.05 | PARITY [0.95, 1.05] | REGRESSION < 0.95
 *
 * CLI:
 *   tsx src/scripts/system_validation.ts [--blueprint PATH] [--output PATH]
 *
 * Exit code 1 when verdict is REGRESSION.
 */
import { readFileSync, writeFileSync } from "fs";
import { resolve } from "path";

import { z } from "zod";

import { createDefaultRegistry } from "../connectors/registry.js";
import type { SearchStrategy } from "../schemas/shared.schema.js";
import { SearchStrategySchema } from "../schemas/shared.schema.js";
import { GenerationService } from "../services/generation.service.js";
import { SearchService } from "../services/search.service.js";
import { logger } from "../utils/logger.js";

// ---------------------------------------------------------------------------
// Blueprint query result schema (not included in BlueprintSchema — kept here)
// ---------------------------------------------------------------------------

const BlueprintTokenUsageSchema = z.object({
  prompt_tokens: z.number().int().min(0),
  completion_tokens: z.number().int().min(0),
  total_tokens: z.number().int().min(0),
});

export const BlueprintQueryResultSchema = z.object({
  label: z.string(),
  raw_query: z.string().min(1),
  top_k: z.number().int().min(1),
  expected_strategy: SearchStrategySchema,
  actual_strategy: z.string(),
  strategy_match: z.boolean(),
  filters_applied: z.boolean(),
  results_returned: z.number().int().min(0),
  top1_score: z.number(),
  total_candidates: z.number().int().min(0),
  token_usage: BlueprintTokenUsageSchema,
  citation_count: z.number().int().min(0),
  mean_segment_length: z.number(),
  retrieval_strategy: z.string(),
});
export type BlueprintQueryResult = z.infer<typeof BlueprintQueryResultSchema>;

const RawBlueprintWithQueriesSchema = z.object({
  aggregate_metrics: z.object({
    strategy_accuracy: z.number().min(0).max(1),
    mean_citations_per_query: z.number().min(0),
  }),
  query_results: z.array(BlueprintQueryResultSchema),
});

// ---------------------------------------------------------------------------
// Exported pure types
// ---------------------------------------------------------------------------

import type { MetadataFilters } from "../schemas/shared.schema.js";

export interface ParsedQuery {
  rawQuery: string;
  filters: MetadataFilters;
}

export interface LeapfrogIndex {
  strategyAccuracyRatio: number;
  citationOffsetPrecision: number;
  index: number;
  verdict: "LEAPFROG" | "PARITY" | "REGRESSION";
}

export interface QueryValidationResult {
  label: string;
  rawQuery: string;
  expectedStrategy: SearchStrategy;
  actualStrategy: SearchStrategy;
  strategyMatch: boolean;
  citationCount: number;
  tokenUsage: {
    promptTokens: number;
    completionTokens: number;
    totalTokens: number;
  };
}

export interface ValidationReport {
  generatedAt: string;
  blueprintPath: string;
  p1Baseline: {
    strategyAccuracy: number;
    meanCitationsPerQuery: number;
  };
  p2Results: {
    strategyAccuracy: number;
    meanCitationsPerQuery: number;
    totalTokens: number;
    queriesRun: number;
  };
  leapfrogIndex: LeapfrogIndex;
  queryResults: QueryValidationResult[];
}

export interface ValidationOptions {
  blueprintPath: string;
  outputPath: string;
}

// ---------------------------------------------------------------------------
// parseFiltersFromQuery — exported pure function
// ---------------------------------------------------------------------------

/**
 * Extracts inline filter tokens from a raw query string and returns a
 * ParsedQuery with the original rawQuery preserved (for strategy routing)
 * and a MetadataFilters object constructed from the extracted tokens.
 *
 * Supported tokens: author:Name  lang:XX  type:source  from:YYYY-MM-DD  to:YYYY-MM-DD
 */
export function parseFiltersFromQuery(rawQuery: string): ParsedQuery {
  const authors: string[] = [];
  const authorRe = /\bauthor:(\S+)/g;
  let m: RegExpExecArray | null;
  while ((m = authorRe.exec(rawQuery)) !== null) {
    if (m[1] !== undefined) authors.push(m[1]);
  }

  const sourceTypes: string[] = [];
  const typeRe = /\btype:(\S+)/g;
  while ((m = typeRe.exec(rawQuery)) !== null) {
    if (m[1] !== undefined) sourceTypes.push(m[1]);
  }

  const langMatch = /\blang:([a-z]{2})\b/.exec(rawQuery);
  const fromMatch = /\bfrom:(\d{4}-\d{2}-\d{2})\b/.exec(rawQuery);
  const toMatch = /\bto:(\d{4}-\d{2}-\d{2})\b/.exec(rawQuery);

  const filters: MetadataFilters = {
    ...(authors.length > 0 && { authors }),
    ...(langMatch?.[1] !== undefined && { language: langMatch[1] }),
    ...(sourceTypes.length > 0 && { sourceTypes }),
    ...(fromMatch?.[1] !== undefined && { dateFrom: fromMatch[1] }),
    ...(toMatch?.[1] !== undefined && { dateTo: toMatch[1] }),
  };

  return { rawQuery, filters };
}

// ---------------------------------------------------------------------------
// calculateLeapfrogIndex — exported pure function
// ---------------------------------------------------------------------------

/**
 * Computes the Leapfrog Index from Phase 1 and Phase 2 metrics.
 *
 * @param p1Accuracy - Phase 1 strategy_accuracy (0–1)
 * @param p2Accuracy - Phase 2 strategy_accuracy (0–1)
 * @param citationPrecision - p2_mean_citations / p1_mean_citations (uncapped)
 */
export function calculateLeapfrogIndex(
  p1Accuracy: number,
  p2Accuracy: number,
  citationPrecision: number,
): LeapfrogIndex {
  const strategyAccuracyRatio =
    p1Accuracy === 0 ? 2.0 : Math.min(p2Accuracy / p1Accuracy, 2.0);

  const index = 0.6 * strategyAccuracyRatio + 0.4 * citationPrecision;

  let verdict: "LEAPFROG" | "PARITY" | "REGRESSION";
  if (index > 1.05) {
    verdict = "LEAPFROG";
  } else if (index >= 0.95) {
    verdict = "PARITY";
  } else {
    verdict = "REGRESSION";
  }

  return { strategyAccuracyRatio, citationOffsetPrecision: citationPrecision, index, verdict };
}

// ---------------------------------------------------------------------------
// runValidation — orchestration
// ---------------------------------------------------------------------------

/**
 * Loads blueprint.json, seeds all connectors, runs the 20-query matrix
 * through SearchService → GenerationService, and writes validation_report.json.
 */
export async function runValidation(opts: ValidationOptions): Promise<ValidationReport> {
  logger.info({ blueprintPath: opts.blueprintPath }, "Loading blueprint");

  const raw = JSON.parse(readFileSync(resolve(opts.blueprintPath), "utf8")) as unknown;
  const parsed = RawBlueprintWithQueriesSchema.parse(raw);

  const p1Accuracy = parsed.aggregate_metrics.strategy_accuracy;
  const p1MeanCitations = parsed.aggregate_metrics.mean_citations_per_query;

  // Seed all connectors into SearchService
  const registry = createDefaultRegistry();
  const searchService = new SearchService();
  const generationService = new GenerationService();

  logger.info("Seeding connectors");
  for (const connector of registry.all()) {
    const result = await connector.fetch({ limit: 50 });
    searchService.append(result.records as import("../connectors/types.js").ConnectorRecord[]);
  }
  logger.info({ storeSize: searchService.storeSize() }, "Store seeded");

  // Run each query
  const queryResults: QueryValidationResult[] = [];
  let totalTokens = 0;

  for (const qr of parsed.query_results) {
    const { filters } = parseFiltersFromQuery(qr.raw_query);

    const searchResponse = await searchService.search({
      query: qr.raw_query,
      topK: qr.top_k,
      filters: Object.keys(filters).length > 0 ? filters : undefined,
    });

    const genResponse = await generationService.generate({
      query: qr.raw_query,
      searchResponse,
    });

    const strategyMatch = searchResponse.strategyUsed === qr.expected_strategy;
    totalTokens += genResponse.tokenUsage.totalTokens;

    queryResults.push({
      label: qr.label,
      rawQuery: qr.raw_query,
      expectedStrategy: qr.expected_strategy,
      actualStrategy: searchResponse.strategyUsed,
      strategyMatch,
      citationCount: genResponse.citations.length,
      tokenUsage: {
        promptTokens: genResponse.tokenUsage.promptTokens,
        completionTokens: genResponse.tokenUsage.completionTokens,
        totalTokens: genResponse.tokenUsage.totalTokens,
      },
    });

    logger.debug(
      {
        label: qr.label,
        expected: qr.expected_strategy,
        actual: searchResponse.strategyUsed,
        match: strategyMatch,
        citations: genResponse.citations.length,
      },
      "query validated",
    );
  }

  const matchCount = queryResults.filter((r) => r.strategyMatch).length;
  const p2Accuracy = queryResults.length > 0 ? matchCount / queryResults.length : 0;
  const totalCitations = queryResults.reduce((acc, r) => acc + r.citationCount, 0);
  const p2MeanCitations = queryResults.length > 0 ? totalCitations / queryResults.length : 0;

  const citationPrecision = p1MeanCitations === 0 ? 1.0 : p2MeanCitations / p1MeanCitations;
  const leapfrogIndex = calculateLeapfrogIndex(p1Accuracy, p2Accuracy, citationPrecision);

  const report: ValidationReport = {
    generatedAt: new Date().toISOString(),
    blueprintPath: resolve(opts.blueprintPath),
    p1Baseline: {
      strategyAccuracy: p1Accuracy,
      meanCitationsPerQuery: p1MeanCitations,
    },
    p2Results: {
      strategyAccuracy: p2Accuracy,
      meanCitationsPerQuery: p2MeanCitations,
      totalTokens,
      queriesRun: queryResults.length,
    },
    leapfrogIndex,
    queryResults,
  };

  writeFileSync(resolve(opts.outputPath), JSON.stringify(report, null, 2), "utf8");
  logger.info(
    {
      outputPath: opts.outputPath,
      verdict: leapfrogIndex.verdict,
      index: leapfrogIndex.index.toFixed(4),
    },
    "Validation complete",
  );

  return report;
}

// ---------------------------------------------------------------------------
// CLI entry point
// ---------------------------------------------------------------------------

function parseCliArgs(args: string[]): ValidationOptions {
  let blueprintPath = "blueprint.json";
  let outputPath = "validation_report.json";

  for (let i = 0; i < args.length; i++) {
    if (args[i] === "--blueprint" && args[i + 1] !== undefined) {
      blueprintPath = args[i + 1] as string;
      i++;
    } else if (args[i] === "--output" && args[i + 1] !== undefined) {
      outputPath = args[i + 1] as string;
      i++;
    }
  }

  return { blueprintPath, outputPath };
}

// Run when executed directly (not imported as a module)
const isMain =
  typeof process !== "undefined" &&
  process.argv[1] !== undefined &&
  process.argv[1].endsWith("system_validation.ts") ||
  (typeof process !== "undefined" &&
    process.argv[1] !== undefined &&
    process.argv[1].endsWith("system_validation.js"));

if (isMain) {
  const opts = parseCliArgs(process.argv.slice(2));

  runValidation(opts)
    .then((report) => {
      if (report.leapfrogIndex.verdict === "REGRESSION") {
        process.exit(1);
      }
    })
    .catch((err: unknown) => {
      logger.error(err, "Validation failed");
      process.exit(1);
    });
}
