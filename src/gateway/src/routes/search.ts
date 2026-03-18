/**
 * POST /search — retrieve and synthesize via the search + generation pipeline.
 *
 * Request body: SearchRequestSchema fields + optional `generation` config.
 * Responds with ApiResponse<GenerationResponse>.
 *
 * Pipeline: SearchService (retrieval) → GenerationService (synthesis).
 * No Phase 1 Python code is invoked.
 */
import type { FastifyInstance } from "fastify";
import { ZodError } from "zod";

import { AppError, getErrorMessage } from "../errors/AppError.js";
import {
  GenerationConfigSchema,
  type GenerationResponse,
} from "../schemas/generation.schema.js";
import { SearchRequestSchema } from "../schemas/search.schema.js";
import type { ApiResponse } from "../schemas/shared.schema.js";
import type { GenerationService } from "../services/generation.service.js";
import type { SearchService } from "../services/search.service.js";

/**
 * Route-level schema: SearchRequest fields + optional generation config.
 * Kept in the route module to avoid a circular dependency between
 * search.schema.ts and generation.schema.ts.
 */
const SearchRouteRequestSchema = SearchRequestSchema.extend({
  generation: GenerationConfigSchema.optional(),
});

export function searchRoutes(
  _app: FastifyInstance,
  searchService: SearchService,
  generationService: GenerationService,
): (app: FastifyInstance) => Promise<void> {
  return (fastify: FastifyInstance): Promise<void> => {
    fastify.post<{ Reply: ApiResponse<GenerationResponse> }>(
      "/search",
      async (req, reply) => {
        try {
          const body = SearchRouteRequestSchema.parse(req.body);
          const { generation: generationConfig, ...searchBody } = body;

          const searchResponse = await searchService.search(searchBody);
          const data = await generationService.generate({
            query: body.query,
            searchResponse,
            config: generationConfig,
          });

          await reply.status(200).send({ success: true, data });
        } catch (err: unknown) {
          if (err instanceof ZodError) {
            await reply.status(400).send({
              success: false,
              error: err.errors.map((e) => e.message).join("; "),
            });
            return;
          }
          if (err instanceof AppError) {
            await reply
              .status(err.statusCode)
              .send({ success: false, error: err.message });
            return;
          }
          await reply.status(500).send({ success: false, error: getErrorMessage(err) });
        }
      },
    );
    return Promise.resolve();
  };
}
