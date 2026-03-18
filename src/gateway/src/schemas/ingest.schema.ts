/**
 * Zod schemas for the POST /ingest endpoint.
 */
import { z } from "zod";

export const IngestRequestSchema = z.object({
  sourcePrefix: z.enum(["arxiv", "blog", "docs", "news", "research"]).optional(),
  limit: z.number().int().min(1).max(200).default(50),
});
export type IngestRequest = z.infer<typeof IngestRequestSchema>;

export const IngestResponseSchema = z.object({
  recordsIngested: z.number().int().min(0),
  recordsSkipped: z.number().int().min(0),
  errors: z.array(z.string()),
  ingestedAt: z.string(),
});
export type IngestResponse = z.infer<typeof IngestResponseSchema>;
