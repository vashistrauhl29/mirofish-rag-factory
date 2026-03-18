/**
 * SearchDashboard — live RAG search interface.
 *
 * Integrates useSearch to drive four lifecycle states:
 *   idle    → static blueprint metrics + filter panel
 *   loading → pulsing skeleton matching the idle layout
 *   success → CitationWrapper with synthesized text + citation highlighting
 *   error   → inline error banner above the static metrics (non-destructive)
 *
 * All filter inputs (query, strategy, language, author, date range) are
 * fully controlled. `handleSearch` assembles them into a single SearchRequest
 * and delegates to the hook. Stale responses from cancelled requests are
 * automatically discarded by the hook.
 *
 * Isolation contract: no imports from src/gateway/, src/harvester/.
 */
import React, { useState, useMemo, useCallback } from "react";

import {
  ApiService,
  type SearchStrategy,
} from "../services/api.service.js";
import { useSearch } from "../hooks/useSearch.js";
import { CitationWrapper } from "./CitationWrapper.js";

// ---------------------------------------------------------------------------
// Blueprint data (Phase 1 assessment output — static reference)
// ---------------------------------------------------------------------------

interface QueryResult {
  label: string;
  rawQuery: string;
  strategy: SearchStrategy;
  strategyMatch: boolean;
  top1Score: number;
  citations: number;
  totalTokens: number;
  filtersApplied: boolean;
}

interface AggregateMetrics {
  strategyAccuracy: number;
  totalTokens: number;
  meanPromptTokens: number;
  meanCompletionTokens: number;
  meanResults: number;
  meanCitations: number;
  filtersAppliedCount: number;
  zeroResultQueries: number;
  totalQueries: number;
  strategyDistribution: Record<SearchStrategy, number>;
}

interface ArchitectureSpec {
  retrievalPattern: string;
  chunkingStrategy: string;
  embeddingModel: string;
  normalisation: string;
  metadataFiltering: string;
  generation: string;
  citationTracking: string;
}

const QUERY_RESULTS: QueryResult[] = [
  { label: "sem_01_rag_overview", rawQuery: "What is retrieval augmented generation and how does it work?", strategy: "semantic", strategyMatch: true, top1Score: 0.884755, citations: 8, totalTokens: 256, filtersApplied: false },
  { label: "sem_02_dense_retrieval", rawQuery: "How do dense passage retrieval models compare to sparse methods?", strategy: "semantic", strategyMatch: true, top1Score: 0.921023, citations: 8, totalTokens: 256, filtersApplied: false },
  { label: "sem_03_embedding_models", rawQuery: "Explain the differences between sentence transformer models", strategy: "semantic", strategyMatch: true, top1Score: 0.890212, citations: 5, totalTokens: 207, filtersApplied: false },
  { label: "sem_04_vector_databases", rawQuery: "What are the trade-offs between vector database systems?", strategy: "semantic", strategyMatch: true, top1Score: 0.835934, citations: 5, totalTokens: 153, filtersApplied: false },
  { label: "sem_05_chunking_strategies", rawQuery: "Describe optimal chunking strategies for retrieval performance", strategy: "semantic", strategyMatch: true, top1Score: 0.903385, citations: 5, totalTokens: 194, filtersApplied: false },
  { label: "sem_06_stopwords_fallback", rawQuery: "the a an of", strategy: "hybrid", strategyMatch: false, top1Score: 0.7, citations: 5, totalTokens: 166, filtersApplied: false },
  { label: "kw_07_rag_and_llm", rawQuery: "RAG AND LLM AND retrieval", strategy: "keyword", strategyMatch: true, top1Score: 0.666667, citations: 10, totalTokens: 256, filtersApplied: false },
  { label: "kw_08_dense_or_sparse", rawQuery: "dense OR sparse retrieval ranking", strategy: "keyword", strategyMatch: true, top1Score: 0.75, citations: 10, totalTokens: 256, filtersApplied: false },
  { label: "kw_09_not_openai", rawQuery: "embedding models NOT openai benchmark", strategy: "keyword", strategyMatch: true, top1Score: 0.25, citations: 5, totalTokens: 150, filtersApplied: false },
  { label: "kw_10_quoted_phrase", rawQuery: '"vector database" comparison performance', strategy: "keyword", strategyMatch: true, top1Score: 0.75, citations: 4, totalTokens: 140, filtersApplied: false },
  { label: "kw_11_wildcard", rawQuery: "retriev* augment* generation pipeline", strategy: "keyword", strategyMatch: true, top1Score: 0.25, citations: 5, totalTokens: 154, filtersApplied: false },
  { label: "hyb_12_author_filter", rawQuery: "retrieval augmented generation author:Lewis", strategy: "hybrid", strategyMatch: true, top1Score: 0.52637, citations: 2, totalTokens: 80, filtersApplied: true },
  { label: "hyb_13_lang_filter_fr", rawQuery: "modèles langage génération lang:fr", strategy: "hybrid", strategyMatch: true, top1Score: 0.653053, citations: 5, totalTokens: 181, filtersApplied: true },
  { label: "hyb_14_type_filter_arxiv", rawQuery: "dense retrieval passage encoding type:arxiv", strategy: "hybrid", strategyMatch: true, top1Score: 0.7, citations: 10, totalTokens: 256, filtersApplied: true },
  { label: "hyb_15_date_range", rawQuery: "large language model advances from:2024-01-01 to:2025-12-31", strategy: "hybrid", strategyMatch: true, top1Score: 0.638892, citations: 9, totalTokens: 256, filtersApplied: true },
  { label: "hyb_16_author_and_date", rawQuery: "embedding fine-tuning author:Reimers from:2023-01-01", strategy: "hybrid", strategyMatch: true, top1Score: 0.795074, citations: 2, totalTokens: 82, filtersApplied: true },
  { label: "hyb_17_lang_de_filter", rawQuery: "Sprachmodelle Wissensrepräsentation lang:de", strategy: "hybrid", strategyMatch: true, top1Score: 0.860608, citations: 3, totalTokens: 138, filtersApplied: true },
  { label: "hyb_18_keyword_and_type", rawQuery: "RAG AND citations grounding type:news", strategy: "keyword", strategyMatch: false, top1Score: 1.0, citations: 1, totalTokens: 54, filtersApplied: true },
  { label: "hyb_19_all_filters", rawQuery: "retrieval generation author:Lewis lang:en type:arxiv from:2023-01-01 to:2025-12-31", strategy: "hybrid", strategyMatch: false, top1Score: 0.60614, citations: 2, totalTokens: 102, filtersApplied: true },
  { label: "hyb_20_multi_filter_kw", rawQuery: "RAG OR retrieval author:García lang:es type:research", strategy: "keyword", strategyMatch: false, top1Score: 0.0, citations: 0, totalTokens: 36, filtersApplied: true },
];

const AGGREGATE: AggregateMetrics = {
  strategyAccuracy: 0.8,
  totalTokens: 3373,
  meanPromptTokens: 162.35,
  meanCompletionTokens: 6.3,
  meanResults: 5.45,
  meanCitations: 5.2,
  filtersAppliedCount: 9,
  zeroResultQueries: 1,
  totalQueries: 20,
  strategyDistribution: { semantic: 5, keyword: 7, hybrid: 8 },
};

const ARCH: ArchitectureSpec = {
  retrievalPattern: "RAG",
  chunkingStrategy: "SemanticChunker(512 tokens, 64 overlap)",
  embeddingModel: "stub-minilm-16d (query-hash seeded)",
  normalisation: "min-max per dimension in hybrid mode",
  metadataFiltering: "post-search over-fetch (factor=20)",
  generation: "template-fill with tiktoken cl100k_base accounting",
  citationTracking: "character-offset mapping",
};

// ---------------------------------------------------------------------------
// Style maps
// ---------------------------------------------------------------------------

const STRATEGY_STYLES: Record<
  SearchStrategy,
  { badge: string; bar: string; text: string; pill: string }
> = {
  semantic: {
    badge: "bg-indigo-500/10 text-indigo-400 border border-indigo-500/20",
    bar: "bg-indigo-500",
    text: "text-indigo-400",
    pill: "bg-indigo-500/10 border border-indigo-500/20 text-indigo-400",
  },
  keyword: {
    badge: "bg-amber-500/10 text-amber-400 border border-amber-500/20",
    bar: "bg-amber-500",
    text: "text-amber-400",
    pill: "bg-amber-500/10 border border-amber-500/20 text-amber-400",
  },
  hybrid: {
    badge: "bg-emerald-500/10 text-emerald-400 border border-emerald-500/20",
    bar: "bg-emerald-500",
    text: "text-emerald-400",
    pill: "bg-emerald-500/10 border border-emerald-500/20 text-emerald-400",
  },
};

const LANGUAGES = [
  { code: "en", label: "English", count: 35 },
  { code: "fr", label: "French", count: 5 },
  { code: "de", label: "German", count: 3 },
  { code: "es", label: "Spanish", count: 3 },
  { code: "zh", label: "Chinese", count: 4 },
];

const STRATEGIES: { value: SearchStrategy; label: string; queries: number }[] =
  [
    { value: "semantic", label: "Semantic", queries: 5 },
    { value: "keyword", label: "Keyword", queries: 7 },
    { value: "hybrid", label: "Hybrid", queries: 8 },
  ];

// ---------------------------------------------------------------------------
// Atom components (unchanged from Phase 1 output)
// ---------------------------------------------------------------------------

function StrategyBadge({
  strategy,
}: {
  strategy: SearchStrategy;
}): React.ReactElement {
  return (
    <span
      className={`px-2 py-0.5 rounded text-[10px] font-bold ${STRATEGY_STYLES[strategy].badge}`}
    >
      {strategy.toUpperCase()}
    </span>
  );
}

function ScoreBar({
  score,
  strategy,
}: {
  score: number;
  strategy: SearchStrategy;
}): React.ReactElement {
  return (
    <div className="flex items-center gap-2">
      <div className="flex-1 h-1.5 bg-slate-700 rounded-full overflow-hidden">
        <div
          className={`${STRATEGY_STYLES[strategy].bar} h-full`}
          style={{ width: `${(score * 100).toFixed(0)}%` }}
        />
      </div>
      <span className="text-[10px] text-slate-400 w-8 text-right">
        {score.toFixed(2)}
      </span>
    </div>
  );
}

function SparkBar({
  tokens,
  strategy,
}: {
  tokens: number;
  strategy: SearchStrategy;
}): React.ReactElement {
  const ratio = Math.min(tokens / 256, 1);
  const h1 = Math.max(1, Math.round(ratio * 12));
  const h2 = Math.max(1, Math.round(ratio * 8));
  const h3 = Math.max(1, Math.round(ratio * 5));
  return (
    <div className="flex items-center gap-2">
      <span className="text-xs font-mono w-8">{tokens}</span>
      <div className="flex items-end gap-px h-3">
        <div
          className={`w-1 ${STRATEGY_STYLES[strategy].bar} rounded-sm`}
          style={{ height: `${h1}px` }}
        />
        <div
          className={`w-1 ${STRATEGY_STYLES[strategy].bar} rounded-sm`}
          style={{ height: `${h2}px` }}
        />
        <div
          className={`w-1 ${STRATEGY_STYLES[strategy].bar} rounded-sm opacity-60`}
          style={{ height: `${h3}px` }}
        />
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// TopNav (controlled)
// ---------------------------------------------------------------------------

interface TopNavProps {
  queryInput: string;
  onQueryChange: (v: string) => void;
  onSearch: () => void;
  isLoading: boolean;
  activeStrategy: SearchStrategy;
}

function TopNav({
  queryInput,
  onQueryChange,
  onSearch,
  isLoading,
  activeStrategy,
}: TopNavProps): React.ReactElement {
  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent<HTMLInputElement>): void => {
      if (e.key === "Enter") onSearch();
    },
    [onSearch],
  );

  return (
    <nav className="h-16 border-b border-slate-700 bg-slate-900 flex items-center justify-between px-6 shrink-0 z-50">
      {/* Logo */}
      <div className="flex items-center gap-2">
        <svg
          className="w-8 h-8 text-indigo-400"
          fill="none"
          stroke="currentColor"
          viewBox="0 0 24 24"
        >
          <path
            strokeLinecap="round"
            strokeLinejoin="round"
            strokeWidth={2}
            d="M19 11H5m14 0a2 2 0 012 2v6a2 2 0 01-2 2H5a2 2 0 01-2-2v-6a2 2 0 012-2m14 0V9a2 2 0 00-2-2M5 11V9a2 2 0 012-2m0 0V5a2 2 0 012-2h6a2 2 0 012 2v2M7 7h10"
          />
        </svg>
        <span className="text-xl font-bold tracking-tight text-indigo-400">
          MiroFish
        </span>
      </div>

      {/* Search bar */}
      <div className="flex-1 max-w-2xl px-8">
        <div className="relative">
          <div className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none">
            <svg
              className="h-5 w-5 text-slate-400"
              fill="none"
              stroke="currentColor"
              viewBox="0 0 24 24"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={2}
                d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z"
              />
            </svg>
          </div>
          <input
            aria-label="Search query"
            className="block w-full bg-slate-800 border-none rounded-full py-2 pl-10 pr-12 text-slate-300 placeholder-slate-500 focus:ring-2 focus:ring-indigo-500 transition-all text-sm"
            placeholder="Ask anything…"
            type="text"
            value={queryInput}
            onChange={(e) => onQueryChange(e.target.value)}
            onKeyDown={handleKeyDown}
          />
          <div className="absolute inset-y-0 right-0 flex items-center pr-3">
            {isLoading ? (
              <svg
                aria-hidden="true"
                className="animate-spin w-4 h-4 text-indigo-400"
                data-testid="nav-spinner"
                fill="none"
                viewBox="0 0 24 24"
              >
                <circle
                  className="opacity-25"
                  cx="12"
                  cy="12"
                  r="10"
                  stroke="currentColor"
                  strokeWidth="4"
                />
                <path
                  className="opacity-75"
                  d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"
                  fill="currentColor"
                />
              </svg>
            ) : (
              <kbd className="hidden sm:inline-block px-1.5 py-0.5 border border-slate-600 rounded text-xs font-semibold text-slate-400 bg-slate-700">
                ⌘K
              </kbd>
            )}
          </div>
        </div>
      </div>

      {/* Active strategy pill */}
      <div className="flex items-center gap-4">
        <div
          className={`px-3 py-1 rounded-full ${STRATEGY_STYLES[activeStrategy].pill}`}
        >
          <span className="text-xs font-bold tracking-wider">
            {activeStrategy.toUpperCase()}
          </span>
        </div>
        <button className="text-slate-400 hover:text-white transition-colors">
          <svg
            className="w-6 h-6"
            fill="none"
            stroke="currentColor"
            viewBox="0 0 24 24"
          >
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeWidth={2}
              d="M10.325 4.317c.426-1.756 2.924-1.756 3.35 0a1.724 1.724 0 002.573 1.066c1.543-.94 3.31.826 2.37 2.37a1.724 1.724 0 001.065 2.572c1.756.426 1.756 2.924 0 3.35a1.724 1.724 0 00-1.066 2.573c.94 1.543-.826 3.31-2.37 2.37a1.724 1.724 0 00-2.572 1.065c-.426 1.756-2.924 1.756-3.35 0a1.724 1.724 0 00-2.573-1.066c-1.543.94-3.31-.826-2.37-2.37a1.724 1.724 0 00-1.065-2.572c-1.756-.426-1.756-2.924 0-3.35a1.724 1.724 0 001.066-2.573c-.94-1.543.826-3.31 2.37-2.37.996.608 2.296.07 2.572-1.065z"
            />
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeWidth={2}
              d="M15 12a3 3 0 11-6 0 3 3 0 016 0z"
            />
          </svg>
        </button>
      </div>
    </nav>
  );
}

// ---------------------------------------------------------------------------
// Sidebar (controlled)
// ---------------------------------------------------------------------------

interface SidebarProps {
  strategy: SearchStrategy;
  onStrategyChange: (s: SearchStrategy) => void;
  language: string;
  onLanguageChange: (v: string) => void;
  author: string;
  onAuthorChange: (v: string) => void;
  dateFrom: string;
  onDateFromChange: (v: string) => void;
  dateTo: string;
  onDateToChange: (v: string) => void;
  onSearch: () => void;
}

function Sidebar({
  strategy,
  onStrategyChange,
  language,
  onLanguageChange,
  author,
  onAuthorChange,
  dateFrom,
  onDateFromChange,
  dateTo,
  onDateToChange,
  onSearch,
}: SidebarProps): React.ReactElement {
  const sources: { name: string; color: string; count: number }[] = [
    { name: "arxiv", color: "bg-blue-500", count: 10 },
    { name: "blog", color: "bg-emerald-500", count: 10 },
    { name: "docs", color: "bg-amber-500", count: 10 },
    { name: "news", color: "bg-rose-500", count: 10 },
    { name: "research", color: "bg-indigo-500", count: 10 },
  ];

  return (
    <aside className="w-64 border-r border-slate-700 bg-slate-900 overflow-y-auto flex flex-col p-4 space-y-8">
      {/* Sources */}
      <section>
        <h3 className="text-xs font-bold text-slate-400 uppercase tracking-widest mb-4">
          Sources
        </h3>
        <div className="space-y-3">
          {sources.map((s) => (
            <div key={s.name} className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <span className={`w-2 h-2 rounded-full ${s.color}`} />
                <span className="text-sm text-slate-300">{s.name}</span>
              </div>
              <span className="text-xs text-slate-500">{s.count} chunks</span>
            </div>
          ))}
        </div>
      </section>

      {/* Filters */}
      <section>
        <h3 className="text-xs font-bold text-slate-400 uppercase tracking-widest mb-4">
          Filters
        </h3>
        <div className="space-y-4">
          <div>
            <label
              className="text-[10px] text-slate-500 block mb-1"
              htmlFor="filter-language"
            >
              LANGUAGE
            </label>
            <select
              className="w-full bg-slate-800 border-slate-700 rounded text-sm text-slate-300 focus:ring-indigo-500"
              id="filter-language"
              value={language}
              onChange={(e) => onLanguageChange(e.target.value)}
            >
              {LANGUAGES.map((l) => (
                <option key={l.code} value={l.code}>
                  {l.label} ({l.count})
                </option>
              ))}
            </select>
          </div>

          <div>
            <label
              className="text-[10px] text-slate-500 block mb-1"
              htmlFor="filter-author"
            >
              AUTHOR
            </label>
            <input
              className="w-full bg-slate-800 border-slate-700 rounded text-sm text-slate-300 placeholder-slate-600 focus:ring-indigo-500"
              id="filter-author"
              placeholder="Search author…"
              type="text"
              value={author}
              onChange={(e) => onAuthorChange(e.target.value)}
            />
          </div>

          <div>
            <label className="text-[10px] text-slate-500 block mb-1">
              DATE RANGE
            </label>
            <div className="space-y-1">
              <input
                aria-label="Date from"
                className="w-full bg-slate-800 border-slate-700 rounded text-xs text-slate-300"
                type="date"
                value={dateFrom}
                onChange={(e) => onDateFromChange(e.target.value)}
              />
              <input
                aria-label="Date to"
                className="w-full bg-slate-800 border-slate-700 rounded text-xs text-slate-300"
                type="date"
                value={dateTo}
                onChange={(e) => onDateToChange(e.target.value)}
              />
            </div>
          </div>
        </div>
      </section>

      {/* Strategy */}
      <section>
        <h3 className="text-xs font-bold text-slate-400 uppercase tracking-widest mb-4">
          Strategies
        </h3>
        <div className="space-y-2">
          {STRATEGIES.map((s) => (
            <label
              key={s.value}
              className="flex items-center justify-between group cursor-pointer"
            >
              <div className="flex items-center gap-2">
                <input
                  checked={strategy === s.value}
                  className="bg-slate-800 border-slate-700 focus:ring-indigo-500"
                  name="strategy"
                  type="radio"
                  value={s.value}
                  onChange={() => onStrategyChange(s.value)}
                />
                <span className="text-sm text-slate-300 group-hover:text-white transition-colors">
                  {s.label}
                </span>
              </div>
              <span
                className={`text-xs font-mono ${STRATEGY_STYLES[s.value].text}`}
              >
                {s.queries} queries
              </span>
            </label>
          ))}
        </div>
      </section>

      {/* Apply button */}
      <button
        className="mt-auto w-full py-2 bg-indigo-600 hover:bg-indigo-500 active:bg-indigo-700 text-white text-sm font-semibold rounded-lg transition-colors"
        type="button"
        onClick={onSearch}
      >
        Apply &amp; Search
      </button>
    </aside>
  );
}

// ---------------------------------------------------------------------------
// Static sections (read-only Phase 1 reference)
// ---------------------------------------------------------------------------

function QueryResultsTable(): React.ReactElement {
  return (
    <section className="bg-slate-800 rounded-xl ring-1 ring-slate-700 overflow-hidden">
      <div className="px-4 py-3 border-b border-slate-700 flex justify-between items-center">
        <h2 className="font-semibold text-slate-200">Query Results</h2>
        <span className="text-xs text-slate-400">
          Showing {QUERY_RESULTS.length} of {QUERY_RESULTS.length} results
        </span>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-sm">
          <thead className="bg-slate-900/50 text-slate-400 uppercase text-[10px] tracking-widest">
            <tr>
              <th className="px-4 py-3">Label</th>
              <th className="px-4 py-3">Query</th>
              <th className="px-4 py-3">Strategy</th>
              <th className="px-4 py-3">Top-1 Score</th>
              <th className="px-4 py-3 text-center">Cits</th>
              <th className="px-4 py-3">Tokens</th>
              <th className="px-4 py-3 text-center">Filters</th>
              <th className="px-4 py-3 text-center">Match</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-700">
            {QUERY_RESULTS.map((row, i) => (
              <tr
                key={row.label}
                className={`hover:bg-slate-700/30 transition-colors ${i % 2 === 1 ? "bg-slate-900/20" : ""}`}
              >
                <td className="px-4 py-2.5 text-slate-500 font-mono text-xs whitespace-nowrap">
                  {row.label}
                </td>
                <td className="px-4 py-2.5 max-w-xs">
                  <span
                    className="block truncate text-slate-200 text-xs"
                    title={row.rawQuery}
                  >
                    {row.rawQuery}
                  </span>
                </td>
                <td className="px-4 py-2.5 whitespace-nowrap">
                  <StrategyBadge strategy={row.strategy} />
                </td>
                <td className="px-4 py-2.5 w-36">
                  <ScoreBar score={row.top1Score} strategy={row.strategy} />
                </td>
                <td className="px-4 py-2.5 text-center text-slate-300 text-sm">
                  {row.citations}
                </td>
                <td className="px-4 py-2.5">
                  <SparkBar tokens={row.totalTokens} strategy={row.strategy} />
                </td>
                <td className="px-4 py-2.5 text-center text-xs">
                  {row.filtersApplied ? (
                    <span className="text-indigo-400">Yes</span>
                  ) : (
                    <span className="text-slate-500">No</span>
                  )}
                </td>
                <td className="px-4 py-2.5 text-center text-sm">
                  {row.strategyMatch ? (
                    <span className="text-emerald-500">✓</span>
                  ) : (
                    <span className="text-rose-500">✗</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function AggregateMetricsSection(): React.ReactElement {
  const promptRatio =
    AGGREGATE.meanPromptTokens /
    (AGGREGATE.meanPromptTokens + AGGREGATE.meanCompletionTokens);
  const circumference = 2 * Math.PI * 32;
  const offset = circumference * (1 - AGGREGATE.strategyAccuracy);

  return (
    <section className="grid grid-cols-1 md:grid-cols-3 gap-6">
      <div className="bg-slate-800 p-5 rounded-xl ring-1 ring-slate-700 flex items-center justify-between">
        <div>
          <h3 className="text-xs font-bold text-slate-400 uppercase tracking-widest mb-1">
            Strategy Accuracy
          </h3>
          <p className="text-3xl font-bold">
            {(AGGREGATE.strategyAccuracy * 100).toFixed(0)}%
          </p>
          <p className="text-[10px] text-slate-500 mt-2">
            {AGGREGATE.totalQueries -
              Math.round(
                AGGREGATE.totalQueries * (1 - AGGREGATE.strategyAccuracy),
              )}{" "}
            / {AGGREGATE.totalQueries} queries matched
          </p>
        </div>
        <div className="relative w-20 h-20 shrink-0">
          <svg className="w-full h-full -rotate-90">
            <circle
              className="text-slate-700"
              cx="40"
              cy="40"
              fill="transparent"
              r="32"
              stroke="currentColor"
              strokeWidth={6}
            />
            <circle
              className="text-indigo-500"
              cx="40"
              cy="40"
              fill="transparent"
              r="32"
              stroke="currentColor"
              strokeDasharray={circumference}
              strokeDashoffset={offset}
              strokeLinecap="round"
              strokeWidth={6}
            />
          </svg>
          <div className="absolute inset-0 flex items-center justify-center">
            <span className="text-[10px] font-bold text-slate-300">Acc</span>
          </div>
        </div>
      </div>

      <div className="bg-slate-800 p-5 rounded-xl ring-1 ring-slate-700">
        <h3 className="text-xs font-bold text-slate-400 uppercase tracking-widest mb-1">
          Total Tokens
        </h3>
        <p className="text-3xl font-bold">
          {AGGREGATE.totalTokens.toLocaleString()}
        </p>
        <div className="mt-4 space-y-2">
          <div className="w-full h-2 bg-slate-700 rounded-full flex overflow-hidden">
            <div
              className="h-full bg-indigo-500 rounded-l-full"
              style={{ width: `${(promptRatio * 100).toFixed(1)}%` }}
            />
            <div
              className="h-full bg-indigo-300 rounded-r-full"
              style={{ width: `${((1 - promptRatio) * 100).toFixed(1)}%` }}
            />
          </div>
          <div className="flex justify-between text-[10px]">
            <span className="text-slate-400 flex items-center gap-1">
              <span className="w-1.5 h-1.5 bg-indigo-500 rounded-full inline-block" />
              Prompt: {AGGREGATE.meanPromptTokens} avg
            </span>
            <span className="text-slate-400 flex items-center gap-1">
              <span className="w-1.5 h-1.5 bg-indigo-300 rounded-full inline-block" />
              Completion: {AGGREGATE.meanCompletionTokens} avg
            </span>
          </div>
        </div>
      </div>

      <div className="bg-slate-800 p-5 rounded-xl ring-1 ring-slate-700">
        <h3 className="text-xs font-bold text-slate-400 uppercase tracking-widest mb-4">
          Result Stats
        </h3>
        <div className="grid grid-cols-2 gap-4">
          <div>
            <p className="text-xs text-slate-500">Mean Results</p>
            <p className="text-xl font-semibold">{AGGREGATE.meanResults}</p>
          </div>
          <div>
            <p className="text-xs text-slate-500">Mean Citations</p>
            <p className="text-xl font-semibold">{AGGREGATE.meanCitations}</p>
          </div>
          <div>
            <p className="text-xs text-slate-500">Filters Applied</p>
            <p className="text-xl font-semibold">
              {AGGREGATE.filtersAppliedCount}/{AGGREGATE.totalQueries}
            </p>
          </div>
          <div>
            <p className="text-xs text-slate-500">Zero-Result</p>
            <p className="text-xl font-semibold text-rose-400">
              {AGGREGATE.zeroResultQueries}/{AGGREGATE.totalQueries}
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}

function ArchitectureSpecSection(): React.ReactElement {
  const specRows: { key: string; value: string; accent?: string }[] = [
    { key: "retrieval_pattern", value: ARCH.retrievalPattern, accent: "text-indigo-400" },
    { key: "chunking_strategy", value: ARCH.chunkingStrategy },
    { key: "embedding_model", value: ARCH.embeddingModel },
    { key: "normalisation", value: ARCH.normalisation },
    { key: "metadata_filtering", value: ARCH.metadataFiltering, accent: "text-emerald-400" },
    { key: "generation", value: ARCH.generation },
    { key: "citation_tracking", value: ARCH.citationTracking, accent: "text-amber-400" },
  ];

  const distMax = Math.max(...Object.values(AGGREGATE.strategyDistribution));
  const distRows: { strategy: SearchStrategy; label: string }[] = [
    { strategy: "semantic", label: "SEMANTIC" },
    { strategy: "keyword", label: "KEYWORD" },
    { strategy: "hybrid", label: "HYBRID" },
  ];

  const pipelineStages: {
    label: string;
    sublabel: string;
    highlight?: boolean;
  }[] = [
    { label: "VectorStore", sublabel: "STORAGE" },
    { label: "QueryAnalyzer", sublabel: "PARSE" },
    { label: "RetrievalOrch", sublabel: "ORCHESTRATE", highlight: true },
    { label: "GenSimulator", sublabel: "LLM" },
  ];

  return (
    <section className="grid grid-cols-1 lg:grid-cols-2 gap-6 pb-6">
      <div className="bg-slate-800 rounded-xl ring-1 ring-slate-700 overflow-hidden">
        <div className="px-4 py-3 border-b border-slate-700">
          <h2 className="font-semibold text-slate-200">Architecture Spec</h2>
        </div>
        <div className="divide-y divide-slate-700">
          {specRows.map((row) => (
            <div key={row.key} className="px-4 py-3 flex justify-between gap-4">
              <span className="text-sm text-slate-400 font-medium shrink-0">
                {row.key}
              </span>
              <span
                className={`text-xs font-mono text-right break-all ${row.accent ?? "text-slate-200"}`}
              >
                {row.value}
              </span>
            </div>
          ))}
        </div>
      </div>

      <div className="space-y-6">
        <div className="bg-slate-800 p-5 rounded-xl ring-1 ring-slate-700">
          <h3 className="text-xs font-bold text-slate-400 uppercase tracking-widest mb-4">
            Search Strategy Distribution
          </h3>
          <div className="space-y-4">
            {distRows.map(({ strategy, label }) => {
              const count = AGGREGATE.strategyDistribution[strategy];
              const width = `${((count / distMax) * 100).toFixed(0)}%`;
              return (
                <div key={strategy} className="space-y-1">
                  <div className="flex justify-between text-xs text-slate-400">
                    <span>{label}</span>
                    <span>{count}</span>
                  </div>
                  <div className="w-full h-2 bg-slate-700 rounded-full">
                    <div
                      className={`${STRATEGY_STYLES[strategy].bar} h-full rounded-full`}
                      style={{ width }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="bg-slate-800 p-5 rounded-xl ring-1 ring-slate-700">
          <h3 className="text-xs font-bold text-slate-400 uppercase tracking-widest mb-4">
            Pipeline Flow
          </h3>
          <div className="flex items-center justify-between gap-1">
            {pipelineStages.map((stage, i) => (
              <React.Fragment key={stage.label}>
                <div className="flex-1 text-center">
                  <div
                    className={`p-2 border rounded-lg ${stage.highlight ? "border-indigo-500/30 bg-indigo-500/10" : "border-slate-700 bg-slate-900/50"}`}
                  >
                    <span
                      className={`text-[10px] block mb-0.5 ${stage.highlight ? "text-indigo-500/70" : "text-slate-500"}`}
                    >
                      {stage.sublabel}
                    </span>
                    <span
                      className={`text-[10px] font-bold leading-tight ${stage.highlight ? "text-indigo-400" : "text-slate-300"}`}
                    >
                      {stage.label}
                    </span>
                  </div>
                </div>
                {i < pipelineStages.length - 1 && (
                  <svg
                    className="w-4 h-4 text-slate-600 shrink-0"
                    fill="none"
                    stroke="currentColor"
                    viewBox="0 0 24 24"
                  >
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeWidth={2}
                      d="M14 5l7 7m0 0l-7 7m7-7H3"
                    />
                  </svg>
                )}
              </React.Fragment>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}

// ---------------------------------------------------------------------------
// LoadingState skeleton
// ---------------------------------------------------------------------------

function LoadingState(): React.ReactElement {
  return (
    <div
      aria-label="Loading search results"
      className="space-y-6 animate-pulse"
      data-testid="loading-skeleton"
    >
      <div className="bg-slate-800 rounded-xl ring-1 ring-slate-700 p-5 space-y-3">
        <div className="h-3 bg-slate-700 rounded w-1/3" />
        <div className="h-3 bg-slate-700 rounded w-full" />
        <div className="h-3 bg-slate-700 rounded w-5/6" />
        <div className="h-3 bg-slate-700 rounded w-4/6" />
        <div className="h-3 bg-slate-700 rounded w-3/4" />
      </div>
      <div className="grid grid-cols-3 gap-4">
        {[0, 1, 2].map((i) => (
          <div
            key={i}
            className="bg-slate-800 rounded-xl ring-1 ring-slate-700 p-5 h-28"
          />
        ))}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// SearchDashboard (root)
// ---------------------------------------------------------------------------

export interface SearchDashboardProps {
  /** Base URL for the Phase 2 gateway. Ignored when `apiService` is provided. */
  apiBaseUrl?: string;
  /**
   * Pre-built ApiService instance. Accepts an injectable service for testing
   * without needing to stub global fetch.
   */
  apiService?: ApiService;
}

export function SearchDashboard({
  apiBaseUrl = "http://localhost:3000",
  apiService: providedApiService,
}: SearchDashboardProps): React.ReactElement {
  // Filter / query state
  const [queryInput, setQueryInput] = useState("");
  const [strategy, setStrategy] = useState<SearchStrategy>("semantic");
  const [language, setLanguage] = useState("en");
  const [author, setAuthor] = useState("");
  const [dateFrom, setDateFrom] = useState("2023-03-01");
  const [dateTo, setDateTo] = useState("2025-07-01");

  // Stable ApiService — prefer injected, otherwise construct from URL.
  const apiService = useMemo(
    () => providedApiService ?? new ApiService({ baseUrl: apiBaseUrl }),
    // Deliberately exclude apiBaseUrl: URL changes after mount are not supported.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [providedApiService],
  );

  const { status, synthesizedText, citations, tokenUsage, error, search, reset } =
    useSearch(apiService);

  const handleSearch = useCallback((): void => {
    const trimmed = queryInput.trim();
    if (!trimmed) return;
    search({
      query: trimmed,
      strategy,
      filters: {
        ...(language ? { language } : {}),
        ...(author.trim() ? { authors: [author.trim()] } : {}),
        ...(dateFrom ? { dateFrom } : {}),
        ...(dateTo ? { dateTo } : {}),
      },
    });
  }, [queryInput, strategy, language, author, dateFrom, dateTo, search]);

  return (
    <div className="bg-slate-900 text-white font-sans h-full flex flex-col overflow-hidden">
      <TopNav
        activeStrategy={strategy}
        isLoading={status === "loading"}
        queryInput={queryInput}
        onQueryChange={setQueryInput}
        onSearch={handleSearch}
      />

      <div className="flex flex-1 overflow-hidden">
        <Sidebar
          author={author}
          dateFrom={dateFrom}
          dateTo={dateTo}
          language={language}
          strategy={strategy}
          onAuthorChange={setAuthor}
          onDateFromChange={setDateFrom}
          onDateToChange={setDateTo}
          onLanguageChange={setLanguage}
          onSearch={handleSearch}
          onStrategyChange={setStrategy}
        />

        <main className="flex-1 overflow-y-auto p-6 space-y-6">
          {/* Error banner (non-destructive — static sections remain below) */}
          {status === "error" && error !== null && (
            <div
              className="bg-rose-500/10 border border-rose-500/30 rounded-xl px-5 py-4 flex items-start gap-3"
              role="alert"
            >
              <svg
                aria-hidden="true"
                className="w-5 h-5 text-rose-400 shrink-0 mt-0.5"
                fill="none"
                stroke="currentColor"
                viewBox="0 0 24 24"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={2}
                  d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"
                />
              </svg>
              <div className="min-w-0 flex-1">
                <p className="text-sm font-semibold text-rose-300">
                  Search failed
                </p>
                <p className="text-xs text-rose-400/80 mt-0.5 break-words">
                  {error.message}
                </p>
              </div>
              <button
                aria-label="Dismiss error"
                className="shrink-0 text-rose-400 hover:text-rose-300 transition-colors"
                type="button"
                onClick={reset}
              >
                <svg
                  aria-hidden="true"
                  className="w-4 h-4"
                  fill="none"
                  stroke="currentColor"
                  viewBox="0 0 24 24"
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    strokeWidth={2}
                    d="M6 18L18 6M6 6l12 12"
                  />
                </svg>
              </button>
            </div>
          )}

          {/* Loading skeleton */}
          {status === "loading" && <LoadingState />}

          {/* Success: citation wrapper */}
          {status === "success" &&
            synthesizedText !== null &&
            citations !== null &&
            tokenUsage !== null && (
              <>
                <div className="flex items-center justify-between">
                  <h2 className="font-semibold text-slate-200">
                    Search Results
                  </h2>
                  <button
                    className="text-xs text-slate-400 hover:text-slate-200 transition-colors flex items-center gap-1"
                    type="button"
                    onClick={reset}
                  >
                    <svg
                      aria-hidden="true"
                      className="w-3.5 h-3.5"
                      fill="none"
                      stroke="currentColor"
                      viewBox="0 0 24 24"
                    >
                      <path
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        strokeWidth={2}
                        d="M6 18L18 6M6 6l12 12"
                      />
                    </svg>
                    Clear
                  </button>
                </div>
                <CitationWrapper
                  citations={citations}
                  synthesizedText={synthesizedText}
                  tokenUsage={tokenUsage}
                />
              </>
            )}

          {/* Idle / error: static Phase 1 reference sections */}
          {(status === "idle" || status === "error") && (
            <>
              <QueryResultsTable />
              <AggregateMetricsSection />
              <ArchitectureSpecSection />
            </>
          )}
        </main>
      </div>
    </div>
  );
}

export default SearchDashboard;
