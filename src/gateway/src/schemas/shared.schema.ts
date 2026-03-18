/**
 * Shared Zod schemas and inferred TypeScript types used across
 * search, ingest, and blueprint responses.
 */
import { z } from "zod";

export const CitationSchema = z.object({
  chunkId: z.string(),
  sourceId: z.string(),
  url: z.string().url(),
  title: z.string(),
  rank: z.number().int().min(1),
  segmentStart: z.number().int().min(0),
  segmentEnd: z.number().int().min(0),
});
export type Citation = z.infer<typeof CitationSchema>;

export const TokenUsageSchema = z.object({
  promptTokens: z.number().int().min(0),
  completionTokens: z.number().int().min(0),
  totalTokens: z.number().int().min(0),
});
export type TokenUsage = z.infer<typeof TokenUsageSchema>;

export const SearchStrategySchema = z.enum(["semantic", "keyword", "hybrid"]);
export type SearchStrategy = z.infer<typeof SearchStrategySchema>;

export const MetadataFiltersSchema = z.object({
  authors: z.array(z.string().min(1)).optional(),
  language: z.string().length(2).optional(),
  dateFrom: z
    .string()
    .regex(/^\d{4}-\d{2}-\d{2}$/, "Must be YYYY-MM-DD")
    .optional(),
  dateTo: z
    .string()
    .regex(/^\d{4}-\d{2}-\d{2}$/, "Must be YYYY-MM-DD")
    .optional(),
  sourceTypes: z.array(z.string().min(1)).optional(),
});
export type MetadataFilters = z.infer<typeof MetadataFiltersSchema>;

// eslint-disable-next-line @typescript-eslint/explicit-function-return-type
export const ApiResponseSchema = <T extends z.ZodTypeAny>(dataSchema: T) =>
  z.object({
    success: z.boolean(),
    data: dataSchema.optional(),
    error: z.string().optional(),
    meta: z
      .object({
        total: z.number().int().min(0),
        page: z.number().int().min(1),
        limit: z.number().int().min(1),
      })
      .optional(),
  });

export interface ApiResponse<T> {
  success: boolean;
  data?: T;
  error?: string;
  meta?: { total: number; page: number; limit: number };
}
