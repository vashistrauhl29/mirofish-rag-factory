import { describe, it, expect, vi, afterEach } from "vitest";
import { render, screen, fireEvent, act, cleanup } from "@testing-library/react";

afterEach(cleanup);

import { SearchDashboard } from "../../../src/components/SearchDashboard.js";
import {
  type ApiService,
  type SearchApiResponse,
  ApiNetworkError,
} from "../../../src/services/api.service.js";

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

const SEARCH_RESPONSE: SearchApiResponse = {
  query: "what is RAG",
  synthesizedText:
    "Query: what is RAG\n\nRetrieval text.\n\nSynthesized answer based on the above sources.",
  citations: [
    {
      chunkId: "c1",
      sourceId: "src-1",
      url: "https://arxiv.example.com/001",
      title: "RAG Paper",
      rank: 1,
      segmentStart: 7,
      segmentEnd: 18,
    },
  ],
  tokenUsage: { promptTokens: 100, completionTokens: 10, totalTokens: 110 },
  strategyUsed: "semantic",
  totalSources: 1,
  truncated: false,
  generatedAt: new Date().toISOString(),
};

function makeMockApiService(overrides: {
  search?: (req: unknown) => Promise<SearchApiResponse>;
} = {}): ApiService {
  return {
    search: overrides.search ?? vi.fn().mockResolvedValue(SEARCH_RESPONSE),
    ingest: vi.fn(),
  } as unknown as ApiService;
}

// ---------------------------------------------------------------------------
// Idle state
// ---------------------------------------------------------------------------

describe("SearchDashboard — idle state", () => {
  it("renders the Query Results table heading", () => {
    render(<SearchDashboard apiService={makeMockApiService()} />);
    expect(screen.getByText("Query Results")).toBeTruthy();
  });

  it("renders the Architecture Spec heading", () => {
    render(<SearchDashboard apiService={makeMockApiService()} />);
    expect(screen.getByText("Architecture Spec")).toBeTruthy();
  });

  it("renders the search input", () => {
    render(<SearchDashboard apiService={makeMockApiService()} />);
    expect(screen.getByRole("textbox", { name: /search query/i })).toBeTruthy();
  });

  it("renders strategy radio buttons", () => {
    render(<SearchDashboard apiService={makeMockApiService()} />);
    const radios = screen.getAllByRole("radio");
    expect(radios.length).toBe(3);
  });

  it("semantic strategy is selected by default", () => {
    render(<SearchDashboard apiService={makeMockApiService()} />);
    const radios = screen.getAllByRole("radio") as HTMLInputElement[];
    const semanticRadio = radios.find((r) => r.value === "semantic");
    expect(semanticRadio?.checked).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// Controlled inputs
// ---------------------------------------------------------------------------

describe("SearchDashboard — controlled inputs", () => {
  it("updates query input value on change", () => {
    render(<SearchDashboard apiService={makeMockApiService()} />);
    const input = screen.getByRole("textbox", { name: /search query/i }) as HTMLInputElement;
    fireEvent.change(input, { target: { value: "dense retrieval" } });
    expect(input.value).toBe("dense retrieval");
  });

  it("updates strategy selection when radio is changed", () => {
    render(<SearchDashboard apiService={makeMockApiService()} />);
    const radios = screen.getAllByRole("radio") as HTMLInputElement[];
    const keywordRadio = radios.find((r) => r.value === "keyword")!;
    fireEvent.click(keywordRadio);
    expect(keywordRadio.checked).toBe(true);
  });

  it("updates author filter on change", () => {
    render(<SearchDashboard apiService={makeMockApiService()} />);
    const authorInput = screen.getByPlaceholderText(/search author/i) as HTMLInputElement;
    fireEvent.change(authorInput, { target: { value: "Lewis" } });
    expect(authorInput.value).toBe("Lewis");
  });
});

// ---------------------------------------------------------------------------
// Search trigger
// ---------------------------------------------------------------------------

describe("SearchDashboard — search trigger", () => {
  it("calls ApiService.search with the query on Enter keypress", async () => {
    const searchFn = vi.fn().mockResolvedValue(SEARCH_RESPONSE);
    const apiService = makeMockApiService({ search: searchFn });
    render(<SearchDashboard apiService={apiService} />);

    const input = screen.getByRole("textbox", { name: /search query/i });
    fireEvent.change(input, { target: { value: "what is RAG" } });
    fireEvent.keyDown(input, { key: "Enter" });

    expect(searchFn).toHaveBeenCalledOnce();
    expect(searchFn).toHaveBeenCalledWith(
      expect.objectContaining({ query: "what is RAG" }),
    );
  });

  it("calls ApiService.search when 'Apply & Search' button is clicked", async () => {
    const searchFn = vi.fn().mockResolvedValue(SEARCH_RESPONSE);
    const apiService = makeMockApiService({ search: searchFn });
    render(<SearchDashboard apiService={apiService} />);

    const input = screen.getByRole("textbox", { name: /search query/i });
    fireEvent.change(input, { target: { value: "RAG overview" } });
    fireEvent.click(screen.getByText("Apply & Search"));

    expect(searchFn).toHaveBeenCalledOnce();
    expect(searchFn).toHaveBeenCalledWith(
      expect.objectContaining({ query: "RAG overview" }),
    );
  });

  it("does not call search when query is empty or whitespace", () => {
    const searchFn = vi.fn().mockResolvedValue(SEARCH_RESPONSE);
    const apiService = makeMockApiService({ search: searchFn });
    render(<SearchDashboard apiService={apiService} />);

    const input = screen.getByRole("textbox", { name: /search query/i });
    fireEvent.change(input, { target: { value: "   " } });
    fireEvent.keyDown(input, { key: "Enter" });

    expect(searchFn).not.toHaveBeenCalled();
  });

  it("forwards author filter as authors array in SearchRequest", () => {
    const searchFn = vi.fn().mockResolvedValue(SEARCH_RESPONSE);
    const apiService = makeMockApiService({ search: searchFn });
    render(<SearchDashboard apiService={apiService} />);

    fireEvent.change(screen.getByRole("textbox", { name: /search query/i }), {
      target: { value: "retrieval" },
    });
    fireEvent.change(screen.getByPlaceholderText(/search author/i), {
      target: { value: "Lewis" },
    });
    fireEvent.keyDown(screen.getByRole("textbox", { name: /search query/i }), {
      key: "Enter",
    });

    expect(searchFn).toHaveBeenCalledWith(
      expect.objectContaining({
        filters: expect.objectContaining({ authors: ["Lewis"] }),
      }),
    );
  });

  it("forwards strategy in SearchRequest", () => {
    const searchFn = vi.fn().mockResolvedValue(SEARCH_RESPONSE);
    const apiService = makeMockApiService({ search: searchFn });
    render(<SearchDashboard apiService={apiService} />);

    const radios = screen.getAllByRole("radio") as HTMLInputElement[];
    const hybridRadio = radios.find((r) => r.value === "hybrid")!;
    fireEvent.click(hybridRadio);

    fireEvent.change(screen.getByRole("textbox", { name: /search query/i }), {
      target: { value: "test" },
    });
    fireEvent.keyDown(screen.getByRole("textbox", { name: /search query/i }), {
      key: "Enter",
    });

    expect(searchFn).toHaveBeenCalledWith(
      expect.objectContaining({ strategy: "hybrid" }),
    );
  });
});

// ---------------------------------------------------------------------------
// Loading state
// ---------------------------------------------------------------------------

describe("SearchDashboard — loading state", () => {
  it("shows loading skeleton while search is pending", () => {
    // A never-resolving Promise keeps the hook in loading state without any
    // async teardown that could bleed into the next test.
    const apiService = makeMockApiService({
      search: vi.fn().mockReturnValue(new Promise<SearchApiResponse>(() => undefined)),
    });
    render(<SearchDashboard apiService={apiService} />);

    const input = screen.getByRole("textbox", { name: /search query/i });
    fireEvent.change(input, { target: { value: "test" } });
    fireEvent.keyDown(input, { key: "Enter" });

    expect(screen.getByTestId("loading-skeleton")).toBeTruthy();
    // afterEach(cleanup) unmounts the component; the pending Promise is GCed.
  });

  it("shows nav spinner while loading", () => {
    const apiService = makeMockApiService({
      search: vi.fn().mockReturnValue(new Promise<SearchApiResponse>(() => undefined)),
    });
    render(<SearchDashboard apiService={apiService} />);

    const input = screen.getByRole("textbox", { name: /search query/i });
    fireEvent.change(input, { target: { value: "test" } });
    fireEvent.keyDown(input, { key: "Enter" });

    expect(screen.getByTestId("nav-spinner")).toBeTruthy();
  });
});

// ---------------------------------------------------------------------------
// Success state
// ---------------------------------------------------------------------------

describe("SearchDashboard — success state", () => {
  it("shows Search Results heading and hides static dashboard", async () => {
    const apiService = makeMockApiService();
    render(<SearchDashboard apiService={apiService} />);

    const input = screen.getByRole("textbox", { name: /search query/i });
    fireEvent.change(input, { target: { value: "what is RAG" } });
    await act(async () => {
      fireEvent.keyDown(input, { key: "Enter" });
    });

    expect(screen.getByText("Search Results")).toBeTruthy();
    expect(screen.queryByText("Query Results")).toBeNull();
  });

  it("renders the CitationWrapper with token usage strip", async () => {
    const apiService = makeMockApiService();
    render(<SearchDashboard apiService={apiService} />);

    const input = screen.getByRole("textbox", { name: /search query/i });
    fireEvent.change(input, { target: { value: "test" } });
    await act(async () => {
      fireEvent.keyDown(input, { key: "Enter" });
    });

    expect(screen.getByTestId("token-total").textContent).toBe("110");
  });

  it("renders citation card for the returned citation", async () => {
    const apiService = makeMockApiService();
    render(<SearchDashboard apiService={apiService} />);

    const input = screen.getByRole("textbox", { name: /search query/i });
    fireEvent.change(input, { target: { value: "test" } });
    await act(async () => {
      fireEvent.keyDown(input, { key: "Enter" });
    });

    expect(screen.getByTestId("citation-card-rank-1")).toBeTruthy();
    expect(screen.getByText("RAG Paper")).toBeTruthy();
  });

  it("Clear button resets back to idle and restores static dashboard", async () => {
    const apiService = makeMockApiService();
    render(<SearchDashboard apiService={apiService} />);

    const input = screen.getByRole("textbox", { name: /search query/i });
    fireEvent.change(input, { target: { value: "test" } });
    await act(async () => {
      fireEvent.keyDown(input, { key: "Enter" });
    });

    expect(screen.getByText("Search Results")).toBeTruthy();

    fireEvent.click(screen.getByText("Clear"));
    expect(screen.queryByText("Search Results")).toBeNull();
    expect(screen.getByText("Query Results")).toBeTruthy();
  });
});

// ---------------------------------------------------------------------------
// Error state
// ---------------------------------------------------------------------------

describe("SearchDashboard — error state", () => {
  it("shows error banner with message on network failure", async () => {
    const apiService = makeMockApiService({
      search: vi
        .fn()
        .mockRejectedValue(new ApiNetworkError("Failed to fetch")),
    });
    render(<SearchDashboard apiService={apiService} />);

    const input = screen.getByRole("textbox", { name: /search query/i });
    fireEvent.change(input, { target: { value: "test" } });
    await act(async () => {
      fireEvent.keyDown(input, { key: "Enter" });
    });

    expect(screen.getByRole("alert")).toBeTruthy();
    expect(screen.getByText(/Failed to fetch/)).toBeTruthy();
  });

  it("still shows static dashboard sections in error state", async () => {
    const apiService = makeMockApiService({
      search: vi.fn().mockRejectedValue(new ApiNetworkError("down")),
    });
    render(<SearchDashboard apiService={apiService} />);

    const input = screen.getByRole("textbox", { name: /search query/i });
    fireEvent.change(input, { target: { value: "test" } });
    await act(async () => {
      fireEvent.keyDown(input, { key: "Enter" });
    });

    expect(screen.getByText("Query Results")).toBeTruthy();
  });

  it("dismiss button clears error banner and keeps static dashboard", async () => {
    const apiService = makeMockApiService({
      search: vi.fn().mockRejectedValue(new ApiNetworkError("down")),
    });
    render(<SearchDashboard apiService={apiService} />);

    const input = screen.getByRole("textbox", { name: /search query/i });
    fireEvent.change(input, { target: { value: "test" } });
    await act(async () => {
      fireEvent.keyDown(input, { key: "Enter" });
    });

    fireEvent.click(screen.getByLabelText("Dismiss error"));
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.getByText("Query Results")).toBeTruthy();
  });
});
