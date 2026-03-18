/**
 * ApiService — HTTP client for the Phase 2 MiroFish gateway.
 *
 * Manages POST /search and POST /ingest requests. Every response is
 * validated with an independent Zod schema before being returned to
 * callers. Errors are classified into typed subclasses so UI layers
 * can branch on connectivity vs. API-level vs. data-shape failures.
 *
 * Isolation contract: no imports from src/gateway/, src/harvester/,
 * or src/dashboard/. All schemas are defined locally and mirror the
 * gateway contract without sharing source.
 */
import { z, type ZodError } from "zod";

// ---------------------------------------------------------------------------
// Error hierarchy
// ---------------------------------------------------------------------------

/**
 * Thrown when the network request itself fails (DNS, refused connection,
 * CORS pre-flight blocked, or AbortController timeout).
 */
export class ApiNetworkError extends Error {
  public override readonly name = "ApiNetworkError";

  public constructor(
    message: string,
    public readonly cause?: Error,
  ) {
    super(message);
  }
}

/**
 * Thrown when the gateway returns a non-2xx HTTP status before the
 * response body is examined.
 */
export class ApiHttpError extends Error {
  public override readonly name = "ApiHttpError";

  public constructor(
    public readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

/** Thrown when the response body cannot be parsed as JSON. */
export class ApiParseError extends Error {
  public override readonly name = "ApiParseError";

  public constructor(message: string) {
    super(message);
  }
}

/**
 * Thrown when the JSON response does not match the expected Zod schema.
 * The full ZodError issue list is preserved for diagnostic logging.
 */
export class ApiValidationError extends Error {
  public override readonly name = "ApiValidationError";

  public constructor(public readonly issues: ZodError["issues"]) {
    super(
      `Response validation failed: ${issues.map((i) => `${i.path.join(".")}: ${i.message}`).join("; ")}`,
    );
  }
}

/**
 * Thrown when the gateway returns HTTP 200 with `{ success: false }`.
 * The gateway's error string is preserved as the message.
 */
export class ApiServiceError extends Error {
  public override readonly name = "ApiServiceError";

  public constructor(
    message: string,
    public readonly httpStatus?: number,
  ) {
    super(message);
  }
}

// ---------------------------------------------------------------------------
// Response schemas — defined independently, not imported from src/gateway/
// ---------------------------------------------------------------------------

const SearchStrategySchema = z.enum(["semantic", "keyword", "hybrid"]);
export type SearchStrategy = z.infer<typeof SearchStrategySchema>;

const TokenUsageSchema = z.object({
  promptTokens: z.number().int().min(0),
  completionTokens: z.number().int().min(0),
  totalTokens: z.number().int().min(0),
});
export type TokenUsage = z.infer<typeof TokenUsageSchema>;

const GenerationCitationSchema = z.object({
  chunkId: z.string(),
  sourceId: z.string(),
  url: z.string().url(),
  title: z.string(),
  rank: z.number().int().min(1),
  segmentStart: z.number().int().min(0),
  segmentEnd: z.number().int().min(0),
});
export type GenerationCitation = z.infer<typeof GenerationCitationSchema>;

/**
 * Mirrors the gateway's GenerationResponseSchema.
 * The /search route returns this shape inside ApiResponse.data.
 */
export const SearchResponseSchema = z.object({
  query: z.string(),
  synthesizedText: z.string(),
  citations: z.array(GenerationCitationSchema),
  tokenUsage: TokenUsageSchema,
  strategyUsed: SearchStrategySchema,
  totalSources: z.number().int().min(0),
  truncated: z.boolean(),
  generatedAt: z.string(),
});
export type SearchApiResponse = z.infer<typeof SearchResponseSchema>;

/**
 * Mirrors the gateway's IngestResponseSchema.
 * The /ingest route returns this shape inside ApiResponse.data.
 */
export const IngestResponseSchema = z.object({
  recordsIngested: z.number().int().min(0),
  recordsSkipped: z.number().int().min(0),
  errors: z.array(z.string()),
  ingestedAt: z.string(),
});
export type IngestApiResponse = z.infer<typeof IngestResponseSchema>;

// ---------------------------------------------------------------------------
// Request types (interfaces — not Zod, since the client constructs them)
// ---------------------------------------------------------------------------

export interface MetadataFilters {
  authors?: string[];
  language?: string;
  dateFrom?: string;
  dateTo?: string;
  sourceTypes?: string[];
}

export interface GenerationConfig {
  maxTokens?: number;
  temperature?: number;
}

export interface SearchRequest {
  query: string;
  topK?: number;
  strategy?: SearchStrategy;
  filters?: MetadataFilters;
  generation?: GenerationConfig;
}

export type SourcePrefix = "arxiv" | "blog" | "docs" | "news" | "research";

export interface IngestRequest {
  sourcePrefix?: SourcePrefix;
  limit?: number;
}

// ---------------------------------------------------------------------------
// Logger interface — defaults to console; injectable for testing
// ---------------------------------------------------------------------------

export interface ApiLogger {
  debug(message: string, data?: unknown): void;
  info(message: string, data?: unknown): void;
  warn(message: string, data?: unknown): void;
  error(message: string, data?: unknown): void;
}

function makeConsoleLogger(): ApiLogger {
  return {
    debug: (msg, data) => {
      if (data !== undefined) console.debug(`[ApiService] ${msg}`, data);
      else console.debug(`[ApiService] ${msg}`);
    },
    info: (msg, data) => {
      if (data !== undefined) console.info(`[ApiService] ${msg}`, data);
      else console.info(`[ApiService] ${msg}`);
    },
    warn: (msg, data) => {
      if (data !== undefined) console.warn(`[ApiService] ${msg}`, data);
      else console.warn(`[ApiService] ${msg}`);
    },
    error: (msg, data) => {
      if (data !== undefined) console.error(`[ApiService] ${msg}`, data);
      else console.error(`[ApiService] ${msg}`);
    },
  };
}

// ---------------------------------------------------------------------------
// ApiServiceConfig
// ---------------------------------------------------------------------------

export interface ApiServiceConfig {
  /** Base URL of the gateway, e.g. "http://localhost:3000". Trailing slash is stripped. */
  baseUrl: string;
  /** Milliseconds before an in-flight request is aborted. Default: 30 000. */
  timeoutMs?: number;
  /** Injectable logger. Defaults to a console-backed implementation. */
  logger?: ApiLogger;
}

// ---------------------------------------------------------------------------
// ApiService
// ---------------------------------------------------------------------------

export class ApiService {
  private readonly baseUrl: string;
  private readonly timeoutMs: number;
  private readonly logger: ApiLogger;

  public constructor(config: ApiServiceConfig) {
    this.baseUrl = config.baseUrl.replace(/\/$/, "");
    this.timeoutMs = config.timeoutMs ?? 30_000;
    this.logger = config.logger ?? makeConsoleLogger();
  }

  // -------------------------------------------------------------------------
  // Public methods
  // -------------------------------------------------------------------------

  /**
   * POST /search
   *
   * Retrieves and synthesizes results for the given query via the gateway's
   * search + generation pipeline. Returns a validated GenerationResponse.
   *
   * @throws {ApiNetworkError} on connection failure or timeout
   * @throws {ApiHttpError} on non-2xx HTTP status
   * @throws {ApiParseError} on malformed JSON
   * @throws {ApiValidationError} on schema mismatch
   * @throws {ApiServiceError} on `{ success: false }` envelope
   */
  public async search(request: SearchRequest): Promise<SearchApiResponse> {
    this.logger.debug("search request", {
      query: request.query,
      strategy: request.strategy,
      topK: request.topK,
    });

    const data = await this.post("/search", request, SearchResponseSchema);

    this.logger.info("search complete", {
      query: data.query,
      strategy: data.strategyUsed,
      totalSources: data.totalSources,
      truncated: data.truncated,
    });

    return data;
  }

  /**
   * POST /ingest
   *
   * Triggers a connector fetch on the gateway. Optionally scoped to a
   * single source prefix. Returns the ingestion summary.
   *
   * @throws {ApiNetworkError} on connection failure or timeout
   * @throws {ApiHttpError} on non-2xx HTTP status
   * @throws {ApiParseError} on malformed JSON
   * @throws {ApiValidationError} on schema mismatch
   * @throws {ApiServiceError} on `{ success: false }` envelope
   */
  public async ingest(request: IngestRequest = {}): Promise<IngestApiResponse> {
    this.logger.debug("ingest request", {
      sourcePrefix: request.sourcePrefix,
      limit: request.limit,
    });

    const data = await this.post("/ingest", request, IngestResponseSchema);

    this.logger.info("ingest complete", {
      recordsIngested: data.recordsIngested,
      recordsSkipped: data.recordsSkipped,
      errors: data.errors.length,
    });

    return data;
  }

  // -------------------------------------------------------------------------
  // Private helpers
  // -------------------------------------------------------------------------

  /**
   * Core POST helper. Handles the full lifecycle:
   *   1. Send request with AbortController timeout
   *   2. Classify network-level failures
   *   3. Reject non-2xx HTTP status codes
   *   4. Parse JSON body
   *   5. Validate against ApiResponse<T> envelope schema
   *   6. Check `success` flag and unwrap `data`
   */
  private async post<T>(
    path: string,
    body: unknown,
    dataSchema: z.ZodType<T>,
  ): Promise<T> {
    const url = `${this.baseUrl}${path}`;
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), this.timeoutMs);

    let response: Response;
    try {
      response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: controller.signal,
      });
    } catch (err: unknown) {
      const isAbort =
        err instanceof DOMException && err.name === "AbortError";
      const message = isAbort
        ? `Request to ${path} timed out after ${this.timeoutMs.toString()}ms`
        : `Network error on ${path}: ${err instanceof Error ? err.message : String(err)}`;
      this.logger.error(message, err);
      throw new ApiNetworkError(message, err instanceof Error ? err : undefined);
    } finally {
      clearTimeout(timeoutId);
    }

    if (!response.ok) {
      const message = `HTTP ${response.status.toString()} ${response.statusText} from ${path}`;
      this.logger.error(message);
      throw new ApiHttpError(response.status, message);
    }

    let json: unknown;
    try {
      json = await response.json();
    } catch (err: unknown) {
      const message = `Failed to parse JSON response from ${path}`;
      this.logger.error(message, err);
      throw new ApiParseError(message);
    }

    // Validate the ApiResponse<T> envelope.
    const envelopeSchema = z.object({
      success: z.boolean(),
      data: dataSchema.optional(),
      error: z.string().optional(),
    });

    const envelopeResult = envelopeSchema.safeParse(json);
    if (!envelopeResult.success) {
      this.logger.error("Response envelope validation failed", envelopeResult.error.issues);
      throw new ApiValidationError(envelopeResult.error.issues);
    }

    const envelope = envelopeResult.data;

    if (!envelope.success) {
      const message =
        envelope.error ?? `Gateway returned success: false from ${path}`;
      this.logger.error("API-level error", { path, message });
      throw new ApiServiceError(message, response.status);
    }

    if (envelope.data === undefined) {
      const message = `Gateway returned success: true but no data from ${path}`;
      this.logger.error(message);
      throw new ApiServiceError(message, response.status);
    }

    return envelope.data;
  }
}
