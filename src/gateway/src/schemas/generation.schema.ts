/**
 * Zod schemas for the GenerationService.
 *
 * Defines request, config, citation, and response types for the
 * deterministic text synthesis pipeline. No Phase 1 Python dependencies.
 */
import { z } from "zod";

import { SearchResponseSchema } from "./search.schema.js";
import { SearchStrategySchema, TokenUsageSchema } from "./shared.schema.js";

export const GenerationConfigSchema = z.object({
  maxTokens: z.number().int().min(1).max(32000).default(4096),
  /** Placeholder — recorded in response but does not affect synthesis. */
  temperature: z.number().min(0).max(2).default(0),
});
export type GenerationConfig = z.infer<typeof GenerationConfigSchema>;

export const GenerationRequestSchema = z.object({
  query: z.string().min(1).max(1000),
  searchResponse: SearchResponseSchema,
  config: GenerationConfigSchema.optional(),
});
export type GenerationRequest = z.infer<typeof GenerationRequestSchema>;

export const GenerationCitationSchema = z.object({
  chunkId: z.string(),
  sourceId: z.string(),
  url: z.string().url(),
  title: z.string(),
  rank: z.number().int().min(1),
  /** Byte offset of the opening `[N]` in synthesizedText. */
  segmentStart: z.number().int().min(0),
  /** Byte offset immediately after the last character of the block. */
  segmentEnd: z.number().int().min(0),
});
export type GenerationCitation = z.infer<typeof GenerationCitationSchema>;

export const GenerationResponseSchema = z.object({
  query: z.string(),
  synthesizedText: z.string(),
  citations: z.array(GenerationCitationSchema),
  tokenUsage: TokenUsageSchema,
  strategyUsed: SearchStrategySchema,
  totalSources: z.number().int().min(0),
  /** True when promptText was cut to fit within maxTokens. */
  truncated: z.boolean(),
  generatedAt: z.string(),
});
export type GenerationResponse = z.infer<typeof GenerationResponseSchema>;
