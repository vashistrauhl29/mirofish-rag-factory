import { describe, it, expect, vi, beforeEach } from "vitest";
import { renderHook, act } from "@testing-library/react";

import {
  useSearch,
  type UseSearchResult,
} from "../../../src/hooks/useSearch.js";
import {
  type ApiService,
  type SearchApiResponse,
  type SearchRequest,
  ApiNetworkError,
  ApiHttpError,
  ApiParseError,
  ApiValidationError,
  ApiServiceError,
} from "../../../src/services/api.service.js";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const CITATIONS: SearchApiResponse["citations"] = [
  {
    chunkId: "c1",
    sourceId: "arxiv-001",
    url: "https://arxiv.example.com/abs/001",
    title: "RAG Paper",
    rank: 1,
    segmentStart: 0,
    segmentEnd: 40,
  },
];

const SEARCH_RESPONSE: SearchApiResponse = {
  query: "what is RAG",
  synthesizedText:
    "Query: what is RAG\n\nStrategy: semantic\n\nSources (1):\n[1] RAG Paper\nretrieval text\n\nSynthesized answer based on the above sources.",
  citations: CITATIONS,
  tokenUsage: { promptTokens: 120, completionTokens: 12, totalTokens: 132 },
  strategyUsed: "semantic",
  totalSources: 1,
  truncated: false,
  generatedAt: new Date().toISOString(),
};

function makeApiService(overrides: {
  search?: (req: SearchRequest) => Promise<SearchApiResponse>;
}): ApiService {
  return {
    search: overrides.search ?? vi.fn().mockResolvedValue(SEARCH_RESPONSE),
    ingest: vi.fn(),
  } as unknown as ApiService;
}

// ---------------------------------------------------------------------------
// Initial state
// ---------------------------------------------------------------------------

describe("useSearch — initial state", () => {
  it("starts in idle status", () => {
    const { result } = renderHook<UseSearchResult, unknown>(() =>
      useSearch(makeApiService({})),
    );
    expect(result.current.status).toBe("idle");
  });

  it("returns null values for all data fields in idle state", () => {
    const { result } = renderHook<UseSearchResult, unknown>(() =>
      useSearch(makeApiService({})),
    );
    expect(result.current.synthesizedText).toBeNull();
    expect(result.current.citations).toBeNull();
    expect(result.current.tokenUsage).toBeNull();
    expect(result.current.error).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// Loading state
// ---------------------------------------------------------------------------

describe("useSearch — loading state", () => {
  it("transitions to loading when search() is called", async () => {
    let resolveSearch!: (v: SearchApiResponse) => void;
    const pendingSearch = new Promise<SearchApiResponse>((res) => {
      resolveSearch = res;
    });
    const apiService = makeApiService({
      search: vi.fn().mockReturnValue(pendingSearch),
    });

    const { result } = renderHook<UseSearchResult, unknown>(() =>
      useSearch(apiService),
    );

    act(() => {
      result.current.search({ query: "test" });
    });

    expect(result.current.status).toBe("loading");

    // Resolve to avoid dangling Promise.
    await act(async () => {
      resolveSearch(SEARCH_RESPONSE);
      await pendingSearch;
    });
  });

  it("clears previous success data while loading", async () => {
    let resolveSecond!: (v: SearchApiResponse) => void;
    const secondSearch = new Promise<SearchApiResponse>((res) => {
      resolveSecond = res;
    });

    let call = 0;
    const apiService = makeApiService({
      search: vi.fn().mockImplementation(() => {
        call++;
        if (call === 1) return Promise.resolve(SEARCH_RESPONSE);
        return secondSearch;
      }),
    });

    const { result } = renderHook<UseSearchResult, unknown>(() =>
      useSearch(apiService),
    );

    // First search succeeds.
    await act(async () => {
      result.current.search({ query: "first" });
    });
    expect(result.current.status).toBe("success");

    // Second search goes pending.
    act(() => {
      result.current.search({ query: "second" });
    });
    expect(result.current.status).toBe("loading");
    expect(result.current.synthesizedText).toBeNull();

    // Resolve to avoid dangling Promise.
    await act(async () => {
      resolveSecond(SEARCH_RESPONSE);
      await secondSearch;
    });
  });
});

// ---------------------------------------------------------------------------
// Success state
// ---------------------------------------------------------------------------

describe("useSearch — success state", () => {
  it("transitions to success and exposes synthesizedText", async () => {
    const { result } = renderHook<UseSearchResult, unknown>(() =>
      useSearch(makeApiService({})),
    );
    await act(async () => {
      result.current.search({ query: "what is RAG" });
    });
    expect(result.current.status).toBe("success");
    expect(result.current.synthesizedText).toBe(SEARCH_RESPONSE.synthesizedText);
  });

  it("exposes citations on success", async () => {
    const { result } = renderHook<UseSearchResult, unknown>(() =>
      useSearch(makeApiService({})),
    );
    await act(async () => {
      result.current.search({ query: "what is RAG" });
    });
    expect(result.current.citations).toHaveLength(1);
    expect(result.current.citations?.[0]?.title).toBe("RAG Paper");
  });

  it("exposes tokenUsage on success", async () => {
    const { result } = renderHook<UseSearchResult, unknown>(() =>
      useSearch(makeApiService({})),
    );
    await act(async () => {
      result.current.search({ query: "what is RAG" });
    });
    expect(result.current.tokenUsage?.totalTokens).toBe(132);
    expect(result.current.tokenUsage?.promptTokens).toBe(120);
    expect(result.current.tokenUsage?.completionTokens).toBe(12);
  });

  it("error is null on success", async () => {
    const { result } = renderHook<UseSearchResult, unknown>(() =>
      useSearch(makeApiService({})),
    );
    await act(async () => {
      result.current.search({ query: "test" });
    });
    expect(result.current.error).toBeNull();
  });

  it("forwards optional strategy and topK to ApiService", async () => {
    const searchFn = vi.fn().mockResolvedValue(SEARCH_RESPONSE);
    const apiService = makeApiService({ search: searchFn });
    const { result } = renderHook<UseSearchResult, unknown>(() =>
      useSearch(apiService),
    );
    const request: SearchRequest = {
      query: "RAG",
      topK: 5,
      strategy: "keyword",
    };
    await act(async () => {
      result.current.search(request);
    });
    expect(searchFn).toHaveBeenCalledWith(request);
  });
});

// ---------------------------------------------------------------------------
// Error state
// ---------------------------------------------------------------------------

describe("useSearch — error state", () => {
  beforeEach(() => {
    // Suppress unhandled-rejection noise in test output.
    vi.spyOn(console, "error").mockImplementation(() => undefined);
  });

  it("transitions to error when ApiNetworkError is thrown", async () => {
    const networkErr = new ApiNetworkError("Failed to fetch");
    const apiService = makeApiService({
      search: vi.fn().mockRejectedValue(networkErr),
    });
    const { result } = renderHook<UseSearchResult, unknown>(() =>
      useSearch(apiService),
    );
    await act(async () => {
      result.current.search({ query: "test" });
    });
    expect(result.current.status).toBe("error");
    expect(result.current.error).toBeInstanceOf(ApiNetworkError);
  });

  it("transitions to error when ApiHttpError is thrown", async () => {
    const httpErr = new ApiHttpError(502, "Bad Gateway");
    const apiService = makeApiService({
      search: vi.fn().mockRejectedValue(httpErr),
    });
    const { result } = renderHook<UseSearchResult, unknown>(() =>
      useSearch(apiService),
    );
    await act(async () => {
      result.current.search({ query: "test" });
    });
    expect(result.current.status).toBe("error");
    expect(result.current.error).toBeInstanceOf(ApiHttpError);
  });

  it("transitions to error when ApiParseError is thrown", async () => {
    const parseErr = new ApiParseError("JSON parse failed");
    const apiService = makeApiService({
      search: vi.fn().mockRejectedValue(parseErr),
    });
    const { result } = renderHook<UseSearchResult, unknown>(() =>
      useSearch(apiService),
    );
    await act(async () => {
      result.current.search({ query: "test" });
    });
    expect(result.current.status).toBe("error");
    expect(result.current.error).toBeInstanceOf(ApiParseError);
  });

  it("transitions to error when ApiValidationError is thrown", async () => {
    const validationErr = new ApiValidationError([]);
    const apiService = makeApiService({
      search: vi.fn().mockRejectedValue(validationErr),
    });
    const { result } = renderHook<UseSearchResult, unknown>(() =>
      useSearch(apiService),
    );
    await act(async () => {
      result.current.search({ query: "test" });
    });
    expect(result.current.status).toBe("error");
    expect(result.current.error).toBeInstanceOf(ApiValidationError);
  });

  it("transitions to error when ApiServiceError is thrown", async () => {
    const serviceErr = new ApiServiceError("all connectors failed");
    const apiService = makeApiService({
      search: vi.fn().mockRejectedValue(serviceErr),
    });
    const { result } = renderHook<UseSearchResult, unknown>(() =>
      useSearch(apiService),
    );
    await act(async () => {
      result.current.search({ query: "test" });
    });
    expect(result.current.status).toBe("error");
    expect(result.current.error).toBeInstanceOf(ApiServiceError);
  });

  it("wraps non-Error rejections in a plain Error", async () => {
    const apiService = makeApiService({
      search: vi.fn().mockRejectedValue("string error"),
    });
    const { result } = renderHook<UseSearchResult, unknown>(() =>
      useSearch(apiService),
    );
    await act(async () => {
      result.current.search({ query: "test" });
    });
    expect(result.current.status).toBe("error");
    expect(result.current.error).toBeInstanceOf(Error);
    expect(result.current.error?.message).toContain("string error");
  });

  it("data fields are null in error state", async () => {
    const apiService = makeApiService({
      search: vi.fn().mockRejectedValue(new ApiNetworkError("down")),
    });
    const { result } = renderHook<UseSearchResult, unknown>(() =>
      useSearch(apiService),
    );
    await act(async () => {
      result.current.search({ query: "test" });
    });
    expect(result.current.synthesizedText).toBeNull();
    expect(result.current.citations).toBeNull();
    expect(result.current.tokenUsage).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// reset()
// ---------------------------------------------------------------------------

describe("useSearch — reset()", () => {
  it("resets from success to idle", async () => {
    const { result } = renderHook<UseSearchResult, unknown>(() =>
      useSearch(makeApiService({})),
    );
    await act(async () => {
      result.current.search({ query: "test" });
    });
    expect(result.current.status).toBe("success");

    act(() => {
      result.current.reset();
    });
    expect(result.current.status).toBe("idle");
  });

  it("resets from error to idle", async () => {
    const apiService = makeApiService({
      search: vi
        .fn()
        .mockRejectedValue(new ApiNetworkError("Failed to fetch")),
    });
    const { result } = renderHook<UseSearchResult, unknown>(() =>
      useSearch(apiService),
    );
    await act(async () => {
      result.current.search({ query: "test" });
    });
    expect(result.current.status).toBe("error");

    act(() => {
      result.current.reset();
    });
    expect(result.current.status).toBe("idle");
    expect(result.current.error).toBeNull();
  });

  it("clears all data fields after reset", async () => {
    const { result } = renderHook<UseSearchResult, unknown>(() =>
      useSearch(makeApiService({})),
    );
    await act(async () => {
      result.current.search({ query: "test" });
    });
    act(() => {
      result.current.reset();
    });
    expect(result.current.synthesizedText).toBeNull();
    expect(result.current.citations).toBeNull();
    expect(result.current.tokenUsage).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// Stale request cancellation
// ---------------------------------------------------------------------------

describe("useSearch — stale request cancellation", () => {
  it("discards the first response when a second search supersedes it", async () => {
    let resolveFirst!: (v: SearchApiResponse) => void;
    const firstSearch = new Promise<SearchApiResponse>((res) => {
      resolveFirst = res;
    });

    const secondResponse: SearchApiResponse = {
      ...SEARCH_RESPONSE,
      query: "second query",
      synthesizedText: "second answer",
    };

    let call = 0;
    const apiService = makeApiService({
      search: vi.fn().mockImplementation(() => {
        call++;
        if (call === 1) return firstSearch;
        return Promise.resolve(secondResponse);
      }),
    });

    const { result } = renderHook<UseSearchResult, unknown>(() =>
      useSearch(apiService),
    );

    // Fire the first search (stays pending).
    act(() => {
      result.current.search({ query: "first query" });
    });

    // Fire the second search immediately (resolves synchronously via Promise.resolve).
    await act(async () => {
      result.current.search({ query: "second query" });
    });

    // The second response should be active.
    expect(result.current.status).toBe("success");
    expect(result.current.synthesizedText).toBe("second answer");

    // Now resolve the first — should be silently ignored.
    await act(async () => {
      resolveFirst(SEARCH_RESPONSE);
      await firstSearch;
    });

    // State must NOT have been overwritten by the first (stale) response.
    expect(result.current.synthesizedText).toBe("second answer");
  });

  it("discards a pending response when reset() is called", async () => {
    let resolveSearch!: (v: SearchApiResponse) => void;
    const pendingSearch = new Promise<SearchApiResponse>((res) => {
      resolveSearch = res;
    });

    const apiService = makeApiService({
      search: vi.fn().mockReturnValue(pendingSearch),
    });

    const { result } = renderHook<UseSearchResult, unknown>(() =>
      useSearch(apiService),
    );

    act(() => {
      result.current.search({ query: "test" });
    });
    expect(result.current.status).toBe("loading");

    act(() => {
      result.current.reset();
    });
    expect(result.current.status).toBe("idle");

    // Resolve the pending search — should not update state.
    await act(async () => {
      resolveSearch(SEARCH_RESPONSE);
      await pendingSearch;
    });

    expect(result.current.status).toBe("idle");
  });
});

// ---------------------------------------------------------------------------
// search() is stable across re-renders
// ---------------------------------------------------------------------------

describe("useSearch — search() referential stability", () => {
  it("search() function reference is stable when apiService is unchanged", async () => {
    const apiService = makeApiService({});
    const { result, rerender } = renderHook<UseSearchResult, unknown>(() =>
      useSearch(apiService),
    );

    const firstSearchFn = result.current.search;
    rerender();
    expect(result.current.search).toBe(firstSearchFn);
  });
});
