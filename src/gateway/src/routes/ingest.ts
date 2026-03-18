/**
 * POST /ingest — trigger an enterprise connector fetch.
 *
 * Request body is validated with IngestRequestSchema (Zod).
 * Responds with ApiResponse<IngestResponse>.
 */
import type { FastifyInstance } from "fastify";
import { ZodError } from "zod";

import { AppError, getErrorMessage } from "../errors/AppError.js";
import { IngestRequestSchema, type IngestResponse } from "../schemas/ingest.schema.js";
import type { ApiResponse } from "../schemas/shared.schema.js";
import type { IngestService } from "../services/ingest.service.js";

export function ingestRoutes(
  _app: FastifyInstance,
  ingestService: IngestService,
): (app: FastifyInstance) => Promise<void> {
  return (fastify: FastifyInstance): Promise<void> => {
    fastify.post<{ Reply: ApiResponse<IngestResponse> }>(
      "/ingest",
      async (req, reply) => {
        try {
          const body = IngestRequestSchema.parse(req.body);
          const data = await ingestService.ingest(body);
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
