/**
 * Zod schema for validating the blueprint.json architecture specification
 * produced by Phase 1 run_assessment.py.
 */
import { z } from "zod";

export const BlueprintPipelineSchema = z.object({
  vector_store: z.object({
    records_ingested: z.number().int().min(0),
    records_skipped: z.number().int().min(0),
    embedding_dim: z.number().int().min(1),
  }),
  orchestrator: z.object({
    semantic_weight: z.number().min(0).max(1),
    keyword_weight: z.number().min(0).max(1),
    overfetch_factor: z.number().int().min(1),
  }),
  generator: z.object({
    max_tokens: z.number().int().min(1),
    model_name: z.string(),
    template: z.string(),
  }),
});

export const BlueprintDatasetSchema = z.object({
  total_chunks: z.number().int().min(0),
  source_groups: z.record(z.string(), z.number().int().min(0)),
  languages: z.record(z.string(), z.number().int().min(0)),
  date_range: z.object({
    earliest: z.string().nullable(),
    latest: z.string().nullable(),
  }),
});

export const BlueprintAggregateMetricsSchema = z.object({
  total_queries: z.number().int().min(0),
  strategy_distribution: z.record(z.string(), z.number().int().min(0)),
  strategy_accuracy: z.number().min(0).max(1),
  total_tokens: z.number().int().min(0),
  mean_prompt_tokens: z.number().min(0),
  mean_completion_tokens: z.number().min(0),
  mean_results_returned: z.number().min(0),
  mean_citations_per_query: z.number().min(0),
  filters_applied_count: z.number().int().min(0),
  queries_with_zero_results: z.number().int().min(0),
});

export const BlueprintArchitectureSpecSchema = z.object({
  retrieval_pattern: z.string(),
  chunking_strategy: z.string(),
  embedding_model: z.string(),
  search_strategies: z.array(z.string()),
  normalisation: z.string(),
  metadata_filtering: z.string(),
  generation: z.string(),
  citation_tracking: z.string(),
});

export const BlueprintSchema = z.object({
  schema_version: z.string(),
  generated_at: z.string(),
  pipeline: BlueprintPipelineSchema,
  dataset: BlueprintDatasetSchema,
  aggregate_metrics: BlueprintAggregateMetricsSchema,
  architecture_spec: BlueprintArchitectureSpecSchema,
});

export type Blueprint = z.infer<typeof BlueprintSchema>;
export type BlueprintPipeline = z.infer<typeof BlueprintPipelineSchema>;
export type BlueprintDataset = z.infer<typeof BlueprintDatasetSchema>;
export type BlueprintAggregateMetrics = z.infer<typeof BlueprintAggregateMetricsSchema>;
export type BlueprintArchitectureSpec = z.infer<typeof BlueprintArchitectureSpecSchema>;
