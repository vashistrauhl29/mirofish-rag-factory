import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";

import {
  ApiService,
  ApiNetworkError,
  ApiHttpError,
  ApiParseError,
  ApiValidationError,
  ApiServiceError,
  type SearchRequest,
  type IngestRequest,
  type SearchApiResponse,
  type IngestApiResponse,
  type ApiLogger,
} from "../../../src/services/api.service.js";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const BASE_URL = "http://localhost:3000";

function makeLogger(): ApiLogger {
  return {
    debug: vi.fn(),
    info: vi.fn(),
    warn: vi.fn(),
    error: vi.fn(),
  };
}

function makeService(overrides: { timeoutMs?: number; logger?: ApiLogger } = {}): {
  service: ApiService;
  logger: ApiLogger;
} {
  const logger = overrides.logger ?? makeLogger();
  const service = new ApiService({
    baseUrl: BASE_URL,
    timeoutMs: overrides.timeoutMs,
    logger,
  });
  return { service, logger };
}

// Minimal valid gateway response payloads.
const SEARCH_DATA: SearchApiResponse = {
  query: "what is RAG",
  synthesizedText:
    "Query: what is RAG\n\nStrategy: semantic\n\nSources (1):\n[1] RAG Paper\nretrieval text\n\nSynthesized answer based on the above sources.",
  citations: [
    {
      chunkId: "abc123",
      sourceId: "arxiv-001",
      url: "https://arxiv.example.com/abs/001",
      title: "RAG Paper",
      rank: 1,
      segmentStart: 50,
      segmentEnd: 80,
    },
  ],
  tokenUsage: { promptTokens: 120, completionTokens: 12, totalTokens: 132 },
  strategyUsed: "semantic",
  totalSources: 1,
  truncated: false,
  generatedAt: new Date().toISOString(),
};

const INGEST_DATA: IngestApiResponse = {
  recordsIngested: 50,
  recordsSkipped: 0,
  errors: [],
  ingestedAt: new Date().toISOString(),
};

function mockFetch(status: number, body: unknown): void {
  vi.stubGlobal(
    "fetch",
    vi.fn().mockResolvedValue({
      ok: status >= 200 && status < 300,
      status,
      statusText: status === 200 ? "OK" : "Error",
      json: () => Promise.resolve(body),
    } satisfies Partial<Response>),
  );
}

function mockFetchNetworkError(error: Error): void {
  vi.stubGlobal("fetch", vi.fn().mockRejectedValue(error));
}

function mockFetchBadJson(): void {
  vi.stubGlobal(
    "fetch",
    vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      statusText: "OK",
      json: () => Promise.reject(new SyntaxError("Unexpected token")),
    } satisfies Partial<Response>),
  );
}

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------

describe("ApiService constructor", () => {
  it("strips trailing slash from baseUrl", async () => {
    const logger = makeLogger();
    const service = new ApiService({ baseUrl: `${BASE_URL}/`, logger });
    mockFetch(200, { success: true, data: SEARCH_DATA });
    await service.search({ query: "test" });
    const calls = vi.mocked(fetch).mock.calls;
    expect(calls[0]?.[0]).toBe(`${BASE_URL}/search`);
  });

  it("accepts baseUrl without trailing slash unchanged", async () => {
    const { service } = makeService();
    mockFetch(200, { success: true, data: SEARCH_DATA });
    await service.search({ query: "test" });
    expect(vi.mocked(fetch).mock.calls[0]?.[0]).toBe(`${BASE_URL}/search`);
  });
});

// ---------------------------------------------------------------------------
// search() — happy path
// ---------------------------------------------------------------------------

describe("ApiService.search — happy path", () => {
  const { service, logger } = makeService();

  beforeEach(() => {
    mockFetch(200, { success: true, data: SEARCH_DATA });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("returns a validated SearchApiResponse", async () => {
    const result = await service.search({ query: "what is RAG" });
    expect(result.query).toBe("what is RAG");
    expect(result.strategyUsed).toBe("semantic");
    expect(result.citations).toHaveLength(1);
  });

  it("sends POST to /search with JSON body", async () => {
    const request: SearchRequest = { query: "RAG", topK: 5, strategy: "keyword" };
    await service.search(request);
    const [url, init] = vi.mocked(fetch).mock.calls[0] ?? [];
    expect(url).toBe(`${BASE_URL}/search`);
    expect((init as RequestInit).method).toBe("POST");
    expect(JSON.parse((init as RequestInit).body as string)).toMatchObject({
      query: "RAG",
      topK: 5,
      strategy: "keyword",
    });
  });

  it("sets Content-Type: application/json", async () => {
    await service.search({ query: "test" });
    const [, init] = vi.mocked(fetch).mock.calls[0] ?? [];
    expect((init as RequestInit).headers).toMatchObject({
      "Content-Type": "application/json",
    });
  });

  it("calls logger.debug then logger.info on success", async () => {
    await service.search({ query: "test" });
    expect(logger.debug).toHaveBeenCalledWith("search request", expect.objectContaining({ query: "test" }));
    expect(logger.info).toHaveBeenCalledWith("search complete", expect.objectContaining({ totalSources: 1 }));
  });

  it("forwards optional filters and generation config", async () => {
    const request: SearchRequest = {
      query: "RAG",
      filters: { language: "en", authors: ["Lewis"] },
      generation: { maxTokens: 500 },
    };
    await service.search(request);
    const [, init] = vi.mocked(fetch).mock.calls[0] ?? [];
    const body = JSON.parse((init as RequestInit).body as string) as SearchRequest;
    expect(body.filters?.language).toBe("en");
    expect(body.generation?.maxTokens).toBe(500);
  });
});

// ---------------------------------------------------------------------------
// ingest() — happy path
// ---------------------------------------------------------------------------

describe("ApiService.ingest — happy path", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("returns a validated IngestApiResponse", async () => {
    const { service } = makeService();
    mockFetch(200, { success: true, data: INGEST_DATA });
    const result = await service.ingest();
    expect(result.recordsIngested).toBe(50);
    expect(result.errors).toHaveLength(0);
  });

  it("sends POST to /ingest", async () => {
    const { service } = makeService();
    mockFetch(200, { success: true, data: INGEST_DATA });
    await service.ingest({ sourcePrefix: "arxiv", limit: 10 });
    const [url, init] = vi.mocked(fetch).mock.calls[0] ?? [];
    expect(url).toBe(`${BASE_URL}/ingest`);
    const body = JSON.parse((init as RequestInit).body as string) as IngestRequest;
    expect(body.sourcePrefix).toBe("arxiv");
    expect(body.limit).toBe(10);
  });

  it("sends empty body when called with no arguments", async () => {
    const { service } = makeService();
    mockFetch(200, { success: true, data: INGEST_DATA });
    await service.ingest();
    const [, init] = vi.mocked(fetch).mock.calls[0] ?? [];
    expect(JSON.parse((init as RequestInit).body as string)).toEqual({});
  });

  it("logs debug then info on success", async () => {
    const { service, logger } = makeService();
    mockFetch(200, { success: true, data: INGEST_DATA });
    await service.ingest();
    expect(logger.debug).toHaveBeenCalledWith("ingest request", expect.anything());
    expect(logger.info).toHaveBeenCalledWith("ingest complete", expect.objectContaining({ recordsIngested: 50 }));
  });
});

// ---------------------------------------------------------------------------
// ApiNetworkError
// ---------------------------------------------------------------------------

describe("ApiNetworkError — network failures", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("throws ApiNetworkError on fetch rejection", async () => {
    const { service } = makeService();
    mockFetchNetworkError(new TypeError("Failed to fetch"));
    await expect(service.search({ query: "test" })).rejects.toBeInstanceOf(ApiNetworkError);
  });

  it("error message describes the endpoint path", async () => {
    const { service } = makeService();
    mockFetchNetworkError(new TypeError("ECONNREFUSED"));
    await expect(service.search({ query: "test" })).rejects.toThrow("/search");
  });

  it("wraps the underlying Error as .cause", async () => {
    const { service } = makeService();
    const original = new TypeError("Failed to fetch");
    mockFetchNetworkError(original);
    try {
      await service.search({ query: "test" });
      expect.fail("should throw");
    } catch (err: unknown) {
      expect(err).toBeInstanceOf(ApiNetworkError);
      expect((err as ApiNetworkError).cause).toBe(original);
    }
  });

  it("throws ApiNetworkError for /ingest as well", async () => {
    const { service } = makeService();
    mockFetchNetworkError(new TypeError("network down"));
    await expect(service.ingest()).rejects.toBeInstanceOf(ApiNetworkError);
  });

  it("logs the error before throwing", async () => {
    const { service, logger } = makeService();
    mockFetchNetworkError(new TypeError("down"));
    await expect(service.search({ query: "x" })).rejects.toBeInstanceOf(ApiNetworkError);
    expect(logger.error).toHaveBeenCalled();
  });
});

// ---------------------------------------------------------------------------
// ApiHttpError
// ---------------------------------------------------------------------------

describe("ApiHttpError — non-2xx HTTP status", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("throws ApiHttpError for 400", async () => {
    const { service } = makeService();
    mockFetch(400, { success: false, error: "bad input" });
    await expect(service.search({ query: "x" })).rejects.toBeInstanceOf(ApiHttpError);
  });

  it("preserves status code on ApiHttpError", async () => {
    const { service } = makeService();
    mockFetch(502, { success: false, error: "gateway down" });
    try {
      await service.search({ query: "x" });
      expect.fail("should throw");
    } catch (err: unknown) {
      expect(err).toBeInstanceOf(ApiHttpError);
      expect((err as ApiHttpError).status).toBe(502);
    }
  });

  it("throws ApiHttpError for 500", async () => {
    const { service } = makeService();
    mockFetch(500, {});
    await expect(service.ingest()).rejects.toBeInstanceOf(ApiHttpError);
  });

  it("includes status in error message", async () => {
    const { service } = makeService();
    mockFetch(404, {});
    await expect(service.search({ query: "x" })).rejects.toThrow("404");
  });
});

// ---------------------------------------------------------------------------
// ApiParseError
// ---------------------------------------------------------------------------

describe("ApiParseError — malformed JSON", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("throws ApiParseError when response body is not valid JSON", async () => {
    const { service } = makeService();
    mockFetchBadJson();
    await expect(service.search({ query: "x" })).rejects.toBeInstanceOf(ApiParseError);
  });

  it("logs the parse failure", async () => {
    const { service, logger } = makeService();
    mockFetchBadJson();
    await expect(service.search({ query: "x" })).rejects.toBeInstanceOf(ApiParseError);
    expect(logger.error).toHaveBeenCalled();
  });
});

// ---------------------------------------------------------------------------
// ApiValidationError
// ---------------------------------------------------------------------------

describe("ApiValidationError — schema mismatch", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("throws ApiValidationError when response shape is wrong", async () => {
    const { service } = makeService();
    // Return a completely unexpected shape
    mockFetch(200, { success: true, data: { unexpected: true } });
    await expect(service.search({ query: "x" })).rejects.toBeInstanceOf(ApiValidationError);
  });

  it("exposes ZodError issues on the thrown error", async () => {
    const { service } = makeService();
    mockFetch(200, { success: true, data: { query: 999 } }); // query must be string
    try {
      await service.search({ query: "x" });
      expect.fail("should throw");
    } catch (err: unknown) {
      expect(err).toBeInstanceOf(ApiValidationError);
      expect((err as ApiValidationError).issues.length).toBeGreaterThan(0);
    }
  });

  it("throws ApiValidationError for malformed ingest response", async () => {
    const { service } = makeService();
    mockFetch(200, { success: true, data: { recordsIngested: "not-a-number" } });
    await expect(service.ingest()).rejects.toBeInstanceOf(ApiValidationError);
  });

  it("logs the validation failure", async () => {
    const { service, logger } = makeService();
    mockFetch(200, { success: true, data: { bad: "shape" } });
    await expect(service.search({ query: "x" })).rejects.toBeInstanceOf(ApiValidationError);
    expect(logger.error).toHaveBeenCalled();
  });
});

// ---------------------------------------------------------------------------
// ApiServiceError
// ---------------------------------------------------------------------------

describe("ApiServiceError — success: false envelope", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("throws ApiServiceError when success is false", async () => {
    const { service } = makeService();
    mockFetch(200, { success: false, error: "all connectors failed" });
    await expect(service.search({ query: "x" })).rejects.toBeInstanceOf(ApiServiceError);
  });

  it("preserves the gateway error message", async () => {
    const { service } = makeService();
    mockFetch(200, { success: false, error: "connector timeout" });
    await expect(service.search({ query: "x" })).rejects.toThrow("connector timeout");
  });

  it("throws ApiServiceError when success is true but data is missing", async () => {
    const { service } = makeService();
    mockFetch(200, { success: true }); // no data field
    await expect(service.search({ query: "x" })).rejects.toBeInstanceOf(ApiServiceError);
  });

  it("logs the service-level error", async () => {
    const { service, logger } = makeService();
    mockFetch(200, { success: false, error: "oops" });
    await expect(service.search({ query: "x" })).rejects.toBeInstanceOf(ApiServiceError);
    expect(logger.error).toHaveBeenCalled();
  });
});

// ---------------------------------------------------------------------------
// Timeout (AbortController)
// ---------------------------------------------------------------------------

describe("ApiNetworkError — timeout", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it("throws ApiNetworkError with timeout message when AbortError fires", async () => {
    vi.useFakeTimers();
    const { service } = makeService({ timeoutMs: 100 });

    const abortError = new DOMException("The user aborted a request.", "AbortError");
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation(
        () =>
          new Promise<Response>((_, reject) => {
            setTimeout(() => reject(abortError), 200);
          }),
      ),
    );

    // Attach the catch handler BEFORE advancing timers so the rejection
    // is never unhandled.
    const searchPromise = service.search({ query: "slow" });
    const settled = searchPromise.then(
      (v) => ({ ok: true as const, value: v }),
      (e: unknown) => ({ ok: false as const, error: e }),
    );

    await vi.advanceTimersByTimeAsync(201);

    const result = await settled;
    expect(result.ok).toBe(false);
    expect((result as { ok: false; error: unknown }).error).toBeInstanceOf(ApiNetworkError);
    expect(((result as { ok: false; error: unknown }).error as ApiNetworkError).message).toContain("timed out");
  });
});

// ---------------------------------------------------------------------------
// Error name properties
// ---------------------------------------------------------------------------

describe("Error.name properties", () => {
  it("ApiNetworkError has correct name", () => {
    expect(new ApiNetworkError("msg").name).toBe("ApiNetworkError");
  });

  it("ApiHttpError has correct name", () => {
    expect(new ApiHttpError(500, "msg").name).toBe("ApiHttpError");
  });

  it("ApiParseError has correct name", () => {
    expect(new ApiParseError("msg").name).toBe("ApiParseError");
  });

  it("ApiValidationError has correct name", () => {
    expect(new ApiValidationError([]).name).toBe("ApiValidationError");
  });

  it("ApiServiceError has correct name", () => {
    expect(new ApiServiceError("msg").name).toBe("ApiServiceError");
  });
});
