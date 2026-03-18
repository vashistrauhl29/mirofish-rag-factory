/**
 * GET /health — liveness probe.
 */
import type { FastifyInstance } from "fastify";

interface HealthResponse {
  status: "ok";
  timestamp: string;
  version: string;
}

export function healthRoutes(app: FastifyInstance): Promise<void> {
  app.get<{ Reply: HealthResponse }>("/health", async (_req, reply) => {
    await reply.status(200).send({
      status: "ok",
      timestamp: new Date().toISOString(),
      version: "0.1.0",
    });
  });
  return Promise.resolve();
}
