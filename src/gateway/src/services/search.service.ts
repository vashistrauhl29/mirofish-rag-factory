/**
 * SearchService — in-memory keyword and semantic search over connector records.
 *
 * This is a self-contained demonstration engine.  It does not call any
 * external service or the Phase 1 Python codebase.
 *
 * Strategy routing:
 *   SEMANTIC  — cosine-like score via character overlap heuristic
 *   KEYWORD   — token overlap score (|query ∩ doc| / |query|)
 *   HYBRID    — min-max normalised weighted combination (0.7 semantic, 0.3 keyword)
 *
 * Metadata filters are applied as a post-score gate.
 */
import { createHash } from "crypto";

import type { ConnectorRecord } from "../connectors/types.js";
import type {
  Citation,
  MetadataFilters,
  SearchStrategy,
} from "../schemas/shared.schema.js";
import type {
  SearchRequest,
  SearchResponse,
  SearchResultItem,
} from "../schemas/search.schema.js";
import type { TokenUsage } from "../schemas/shared.schema.js";

// ---------------------------------------------------------------------------
// Scoring helpers
// ---------------------------------------------------------------------------

function tokenise(text: string): Set<string> {
  return new Set(
    text
      .toLowerCase()
      .replace(/[^\w\s]/g, " ")
      .split(/\s+/)
      .filter((t) => t.length > 1),
  );
}

function keywordScore(queryTokens: Set<string>, docText: string): number {
  if (queryTokens.size === 0) return 0;
  const docTokens = tokenise(docText);
  let overlap = 0;
  for (const t of queryTokens) {
    if (docTokens.has(t)) overlap++;
  }
  return overlap / queryTokens.size;
}

function semanticScore(query: string, docText: string): number {
  // Character-trigram Jaccard similarity as a lightweight semantic proxy.
  const trigrams = (s: string): Set<string> => {
    const result = new Set<string>();
    const norm = s.toLowerCase().replace(/\s+/g, " ");
    for (let i = 0; i + 2 < norm.length; i++) {
      result.add(norm.slice(i, i + 3));
    }
    return result;
  };
  const a = trigrams(query);
  const b = trigrams(docText);
  if (a.size === 0 && b.size === 0) return 1;
  if (a.size === 0 || b.size === 0) return 0;
  let intersection = 0;
  for (const t of a) {
    if (b.has(t)) intersection++;
  }
  return intersection / (a.size + b.size - intersection);
}

function minMaxNormalise(scores: Map<string, number>): Map<string, number> {
  if (scores.size === 0) return scores;
  const values = Array.from(scores.values());
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const range = hi - lo;
  if (range === 0) {
    return new Map(Array.from(scores.keys()).map((k) => [k, 1.0]));
  }
  return new Map(Array.from(scores).map(([k, v]) => [k, (v - lo) / range]));
}

// ---------------------------------------------------------------------------
// Filter helpers
// ---------------------------------------------------------------------------

function passesFilters(
  record: ConnectorRecord,
  filters: MetadataFilters | undefined,
): boolean {
  if (filters === undefined) return true;

  if (filters.language !== undefined) {
    if (record.language !== filters.language) return false;
  }

  if (filters.authors !== undefined && filters.authors.length > 0) {
    const lowerAuthors = record.authors.map((a) => a.toLowerCase());
    const matches = filters.authors.some((fa) =>
      lowerAuthors.some((a) => a.includes(fa.toLowerCase())),
    );
    if (!matches) return false;
  }

  if (filters.dateFrom !== undefined) {
    if (record.publishedDate === null) return false;
    if (record.publishedDate < filters.dateFrom) return false;
  }

  if (filters.dateTo !== undefined) {
    if (record.publishedDate === null) return false;
    if (record.publishedDate > filters.dateTo) return false;
  }

  if (filters.sourceTypes !== undefined && filters.sourceTypes.length > 0) {
    const matches = filters.sourceTypes.some((st) => record.sourceId.startsWith(st));
    if (!matches) return false;
  }

  return true;
}

// ---------------------------------------------------------------------------
// Token accounting (character-count heuristic — no tiktoken in TS layer)
// ---------------------------------------------------------------------------

function estimateTokens(text: string): number {
  // ~4 chars per token is a widely-used approximation for English
  return Math.ceil(text.length / 4);
}

// ---------------------------------------------------------------------------
// Citation building
// ---------------------------------------------------------------------------

function buildCitations(
  results: SearchResultItem[],
  synthesizedText: string,
): Citation[] {
  const citations: Citation[] = [];
  let cursor = 0;

  for (const hit of results) {
    const block = `[${hit.rank.toString()}] ${hit.title}\n${hit.text}`;
    const start = synthesizedText.indexOf(block, cursor);
    if (start === -1) break;
    const end = start + block.length;
    citations.push({
      chunkId: hit.chunkId,
      sourceId: hit.sourceId,
      url: hit.url,
      title: hit.title,
      rank: hit.rank,
      segmentStart: start,
      segmentEnd: end,
    });
    cursor = end;
  }

  return citations;
}

// ---------------------------------------------------------------------------
// Chunk ID for in-memory records (mirrors connector hash convention)
// ---------------------------------------------------------------------------

function chunkIdFor(url: string): string {
  return createHash("sha256").update(`${url}:0`).digest("hex");
}

// ---------------------------------------------------------------------------
// SearchService
// ---------------------------------------------------------------------------

export class SearchService {
  private store: ConnectorRecord[] = [];

  /**
   * Replace the in-memory store with *records* (called by IngestService
   * after a connector fetch).
   */
  public load(records: ConnectorRecord[]): void {
    this.store = records;
  }

  /**
   * Append *records* to the in-memory store without clearing existing data.
   */
  public append(records: ConnectorRecord[]): void {
    this.store.push(...records);
  }

  public storeSize(): number {
    return this.store.length;
  }

  public search(request: SearchRequest): Promise<SearchResponse> {
    const { query, topK, filters } = request;
    const strategy = this.resolveStrategy(request);
    const candidates = this.store.filter((r) => passesFilters(r, filters));
    const filtersApplied =
      filters !== undefined &&
      (filters.language !== undefined ||
        (filters.authors !== undefined && filters.authors.length > 0) ||
        filters.dateFrom !== undefined ||
        filters.dateTo !== undefined ||
        (filters.sourceTypes !== undefined && filters.sourceTypes.length > 0));

    const scored = this.scoreAll(query, candidates, strategy);
    const top = scored.slice(0, topK);

    const results: SearchResultItem[] = top.map(([record, score], i) => ({
      chunkId: chunkIdFor(record.url),
      score,
      rank: i + 1,
      text: record.text,
      title: record.title,
      sourceId: record.sourceId,
      url: record.url,
    }));

    const synthesizedText = this.synthesize(query, strategy, results);
    const citations = buildCitations(results, synthesizedText);
    const tokenUsage = this.computeTokenUsage(synthesizedText);

    return Promise.resolve({
      query,
      strategyUsed: strategy,
      results,
      citations,
      tokenUsage,
      totalCandidates: this.store.length,
      filtersApplied,
      retrievedAt: new Date().toISOString(),
    });
  }

  // ------------------------------------------------------------------
  // Private helpers
  // ------------------------------------------------------------------

  private resolveStrategy(request: SearchRequest): SearchStrategy {
    if (request.strategy !== undefined) return request.strategy;

    const q = request.query;
    const hasOperator = /\b(AND|OR|NOT)\b/.test(q);
    const hasQuote = q.includes('"');
    const hasWildcard = /\w\*/.test(q);
    const hasFilterToken = /\b\w+:/.test(q);
    const isSemantic =
      /^(what|how|why|explain|describe|compare|summarize|summarise)\b/i.test(q);

    const keywordSignal = hasOperator || hasQuote || hasWildcard;
    const semanticSignal = isSemantic || q.split(" ").length > 8;
    const hasFilter = hasFilterToken;

    if (hasFilter && keywordSignal) return "hybrid";
    if (hasFilter && semanticSignal) return "hybrid";
    if (hasFilter) return "hybrid";
    if (keywordSignal && semanticSignal) return "hybrid";
    if (keywordSignal) return "keyword";
    return "semantic";
  }

  private scoreAll(
    query: string,
    records: ConnectorRecord[],
    strategy: SearchStrategy,
  ): Array<[ConnectorRecord, number]> {
    const queryTokens = tokenise(query);

    if (strategy === "keyword") {
      return records
        .map((r): [ConnectorRecord, number] => [r, keywordScore(queryTokens, r.text)])
        .filter(([, s]) => s > 0)
        .sort(([, a], [, b]) => b - a);
    }

    if (strategy === "semantic") {
      return records
        .map((r): [ConnectorRecord, number] => [r, semanticScore(query, r.text)])
        .sort(([, a], [, b]) => b - a);
    }

    // HYBRID: run both, normalise, combine with 0.7/0.3 weights
    const semRaw = new Map(
      records.map((r) => [r.chunkId ?? r.url, semanticScore(query, r.text)]),
    );
    const kwRaw = new Map(
      records.map((r) => [r.chunkId ?? r.url, keywordScore(queryTokens, r.text)]),
    );

    const normSem = minMaxNormalise(semRaw);
    const normKw = minMaxNormalise(kwRaw);

    return records
      .map((r): [ConnectorRecord, number] => {
        const key = r.chunkId ?? r.url;
        const s = normSem.get(key) ?? 0;
        const k = normKw.get(key) ?? 0;
        return [r, 0.7 * s + 0.3 * k];
      })
      .sort(([, a], [, b]) => b - a);
  }

  private synthesize(
    query: string,
    strategy: SearchStrategy,
    results: SearchResultItem[],
  ): string {
    const contextBlocks = results
      .map((r) => `[${r.rank.toString()}] ${r.title}\n${r.text}`)
      .join("\n\n");

    return (
      `Query: ${query}\n\n` +
      `Strategy: ${strategy}\n\n` +
      `Sources (${results.length.toString()}):\n${contextBlocks}\n\n` +
      `Synthesized answer based on the above sources.`
    );
  }

  private computeTokenUsage(synthesizedText: string): TokenUsage {
    const suffix = "Synthesized answer based on the above sources.";
    if (synthesizedText.endsWith(suffix)) {
      const promptText = synthesizedText.slice(0, -suffix.length);
      const promptTokens = estimateTokens(promptText);
      const completionTokens = estimateTokens(suffix);
      return {
        promptTokens,
        completionTokens,
        totalTokens: promptTokens + completionTokens,
      };
    }
    const total = estimateTokens(synthesizedText);
    return { promptTokens: total, completionTokens: 0, totalTokens: total };
  }
}
