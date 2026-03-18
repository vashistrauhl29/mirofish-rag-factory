/**
 * Zod schemas for the POST /search endpoint.
 */
import { z } from "zod";

import {
  CitationSchema,
  MetadataFiltersSchema,
  SearchStrategySchema,
  TokenUsageSchema,
} from "./shared.schema.js";

export const SearchRequestSchema = z.object({
  query: z.string().min(1, "Query must not be empty").max(1000),
  topK: z.number().int().min(1).max(50).default(10),
  strategy: SearchStrategySchema.optional(),
  filters: MetadataFiltersSchema.optional(),
});
export type SearchRequest = z.infer<typeof SearchRequestSchema>;

export const SearchResultItemSchema = z.object({
  chunkId: z.string(),
  score: z.number().min(-1).max(1),
  rank: z.number().int().min(1),
  text: z.string(),
  title: z.string(),
  sourceId: z.string(),
  url: z.string().url(),
});
export type SearchResultItem = z.infer<typeof SearchResultItemSchema>;

export const SearchResponseSchema = z.object({
  query: z.string(),
  strategyUsed: SearchStrategySchema,
  results: z.array(SearchResultItemSchema),
  citations: z.array(CitationSchema),
  tokenUsage: TokenUsageSchema,
  totalCandidates: z.number().int().min(0),
  filtersApplied: z.boolean(),
  retrievedAt: z.string(),
});
export type SearchResponse = z.infer<typeof SearchResponseSchema>;
