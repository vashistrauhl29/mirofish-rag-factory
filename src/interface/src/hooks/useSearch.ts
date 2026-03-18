/**
 * useSearch — React hook for RAG search operations via ApiService.
 *
 * Manages the full search lifecycle: idle → loading → success | error.
 * Stale responses from superseded requests are silently discarded via a
 * cancellation flag, preventing race conditions when `search()` is called
 * multiple times in quick succession.
 *
 * Isolation contract: no imports from src/gateway/, src/harvester/, or
 * src/dashboard/. All types originate from api.service.ts.
 */
import { useCallback, useReducer, useRef } from "react";

import {
  type ApiService,
  type GenerationCitation,
  type SearchApiResponse,
  type SearchRequest,
  type TokenUsage,
} from "../services/api.service.js";

// ---------------------------------------------------------------------------
// State machine
// ---------------------------------------------------------------------------

type SearchState =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "success"; data: SearchApiResponse }
  | { status: "error"; error: Error };

type SearchAction =
  | { type: "SEARCH_START" }
  | { type: "SEARCH_SUCCESS"; data: SearchApiResponse }
  | { type: "SEARCH_ERROR"; error: Error }
  | { type: "RESET" };

function searchReducer(state: SearchState, action: SearchAction): SearchState {
  switch (action.type) {
    case "SEARCH_START":
      return { status: "loading" };
    case "SEARCH_SUCCESS":
      return { status: "success", data: action.data };
    case "SEARCH_ERROR":
      return { status: "error", error: action.error };
    case "RESET":
      return { status: "idle" };
    default:
      return state;
  }
}

// ---------------------------------------------------------------------------
// Public interface
// ---------------------------------------------------------------------------

export interface UseSearchResult {
  /** Current lifecycle phase. */
  status: SearchState["status"];
  /** Synthesized answer text. Non-null only when status === "success". */
  synthesizedText: string | null;
  /** Ordered list of source citations. Non-null only when status === "success". */
  citations: GenerationCitation[] | null;
  /** Token usage breakdown. Non-null only when status === "success". */
  tokenUsage: TokenUsage | null;
  /** Error thrown by the last failed search. Non-null only when status === "error". */
  error: Error | null;
  /** Trigger a new search. Supersedes any in-flight request. */
  search: (params: SearchRequest) => void;
  /** Reset state back to idle, discarding any in-flight request. */
  reset: () => void;
}

// ---------------------------------------------------------------------------
// Hook
// ---------------------------------------------------------------------------

/**
 * @param apiService An `ApiService` instance. Should be stable across renders
 *   (e.g. created once outside the component tree or memoised with `useMemo`).
 */
export function useSearch(apiService: ApiService): UseSearchResult {
  const [state, dispatch] = useReducer(searchReducer, { status: "idle" });

  /**
   * Holds the "cancel" function for the most recent in-flight request.
   * Calling it sets the `cancelled` flag so that any resolved/rejected
   * Promise from that request is silently discarded.
   */
  const cancelRef = useRef<() => void>(() => undefined);

  const search = useCallback(
    (params: SearchRequest): void => {
      // Discard any previous in-flight result.
      cancelRef.current();

      dispatch({ type: "SEARCH_START" });

      let cancelled = false;
      cancelRef.current = (): void => {
        cancelled = true;
      };

      apiService.search(params).then(
        (data) => {
          if (!cancelled) {
            dispatch({ type: "SEARCH_SUCCESS", data });
          }
        },
        (error: unknown) => {
          if (!cancelled) {
            dispatch({
              type: "SEARCH_ERROR",
              error:
                error instanceof Error ? error : new Error(String(error)),
            });
          }
        },
      );
    },
    [apiService],
  );

  const reset = useCallback((): void => {
    cancelRef.current();
    dispatch({ type: "RESET" });
  }, []);

  return {
    status: state.status,
    synthesizedText:
      state.status === "success" ? state.data.synthesizedText : null,
    citations: state.status === "success" ? state.data.citations : null,
    tokenUsage: state.status === "success" ? state.data.tokenUsage : null,
    error: state.status === "error" ? state.error : null,
    search,
    reset,
  };
}
