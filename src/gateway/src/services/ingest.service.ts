/**
 * IngestService — orchestrates enterprise connector fetching.
 *
 * Delegates to the ConnectorRegistry to fetch records from one or all
 * source connectors and returns an aggregated IngestResponse.
 * No Phase 1 Python code is invoked.
 */
import { ConnectorError } from "../errors/AppError.js";
import type { IngestRequest, IngestResponse } from "../schemas/ingest.schema.js";
import { logger } from "../utils/logger.js";
import type { ConnectorRegistry } from "../connectors/registry.js";
import type { ConnectorRecord } from "../connectors/types.js";

export class IngestService {
  public constructor(private readonly registry: ConnectorRegistry) {}

  public async ingest(request: IngestRequest): Promise<IngestResponse> {
    const { sourcePrefix, limit } = request;

    const targets = sourcePrefix ? [sourcePrefix] : this.registry.prefixes();

    const allRecords: ConnectorRecord[] = [];
    const errors: string[] = [];

    for (const prefix of targets) {
      try {
        const result = await this.registry.get(prefix).fetch({ limit });
        allRecords.push(...result.records);
        logger.info(
          { connector: prefix, count: result.records.length },
          "connector fetch complete",
        );
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : String(err);
        errors.push(`${prefix}: ${msg}`);
        logger.error({ connector: prefix, err }, "connector fetch failed");
      }
    }

    if (allRecords.length === 0 && errors.length > 0) {
      throw new ConnectorError("all", errors.join("; "));
    }

    return {
      recordsIngested: allRecords.length,
      recordsSkipped: 0,
      errors,
      ingestedAt: new Date().toISOString(),
    };
  }
}
