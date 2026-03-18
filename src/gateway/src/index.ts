/**
 * MiroFish Phase 2 — API Gateway entry point.
 *
 * Wires all Fastify plugins, registers routes, and starts the server.
 * No Phase 1 Python code is invoked from this module or any dependency.
 */
import cors from "@fastify/cors";
import helmet from "@fastify/helmet";
import Fastify, { type FastifyInstance } from "fastify";

import { createDefaultRegistry } from "./connectors/registry.js";
import { healthRoutes } from "./routes/health.js";
import { ingestRoutes } from "./routes/ingest.js";
import { searchRoutes } from "./routes/search.js";
import { GenerationService } from "./services/generation.service.js";
import { IngestService } from "./services/ingest.service.js";
import { SearchService } from "./services/search.service.js";
import { logger } from "./utils/logger.js";

const PORT = Number(process.env["PORT"] ?? 3000);
const HOST = process.env["HOST"] ?? "0.0.0.0";

async function buildApp(): Promise<FastifyInstance> {
  const app = Fastify({ logger: false });

  await app.register(helmet);
  await app.register(cors, { origin: false });

  // Wire dependencies
  const registry = createDefaultRegistry();
  const searchService = new SearchService();
  const generationService = new GenerationService();
  const ingestService = new IngestService(registry);

  // Bootstrap: ingest all connectors into the search store on startup
  const bootstrapResult = await ingestService.ingest({ limit: 50 });
  const allRecords = await Promise.all(
    registry.all().map((c) => c.fetch({ limit: 50 })),
  );
  searchService.load(allRecords.flatMap((r) => [...r.records]));
  logger.info(
    { ingested: bootstrapResult.recordsIngested },
    "bootstrap ingest complete",
  );

  // Routes
  await app.register(healthRoutes);
  await app.register(searchRoutes(app, searchService, generationService));
  await app.register(ingestRoutes(app, ingestService));

  return app;
}

async function start(): Promise<void> {
  const app = await buildApp();
  await app.listen({ port: PORT, host: HOST });
  logger.info({ port: PORT }, "MiroFish gateway listening");
}

start().catch((err: unknown) => {
  logger.error(err, "failed to start gateway");
  process.exit(1);
});
