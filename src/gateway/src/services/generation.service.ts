/**
 * GenerationService — deterministic text synthesis over search results.
 *
 * Accepts a GenerationRequest (SearchResponse + raw query) and produces a
 * GenerationResponse with:
 *   - Template-based synthesized text (mirrors Phase 1 Python format)
 *   - Deterministic character-offset citation mapping
 *   - Independent prompt / completion token accounting
 *   - Optional max-tokens truncation applied to the prompt component only
 *
 * No Phase 1 Python code is invoked. No external HTTP calls. No tiktoken.
 */
import {
  GenerationConfigSchema,
  type GenerationCitation,
  type GenerationRequest,
  type GenerationResponse,
} from "../schemas/generation.schema.js";
import type { SearchResultItem } from "../schemas/search.schema.js";
import type { SearchStrategy } from "../schemas/shared.schema.js";
import { logger } from "../utils/logger.js";

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/**
 * Fixed completion component appended after the context blocks.
 * Kept as a named constant so token accounting and tests share the same value.
 */
const SYNTHESIS_SUFFIX = "\n\nSynthesized answer based on the above sources.";

/** Approximate characters per token for English prose (widely-used heuristic). */
const CHARS_PER_TOKEN = 4;

// ---------------------------------------------------------------------------
// Private helpers (all synchronous)
// ---------------------------------------------------------------------------

function estimateTokens(text: string): number {
  return Math.ceil(text.length / CHARS_PER_TOKEN);
}

function buildContextBlocks(results: readonly SearchResultItem[]): string {
  return results
    .map((r) => `[${r.rank.toString()}] ${r.title}\n${r.text}`)
    .join("\n\n");
}

function buildPromptText(
  query: string,
  strategy: SearchStrategy,
  results: readonly SearchResultItem[],
): string {
  const blocks = buildContextBlocks(results);
  return (
    `Query: ${query}\n\n` +
    `Strategy: ${strategy}\n\n` +
    `Sources (${results.length.toString()}):\n${blocks}`
  );
}

function mapCitations(
  results: readonly SearchResultItem[],
  synthesizedText: string,
): GenerationCitation[] {
  const citations: GenerationCitation[] = [];
  let cursor = 0;

  for (const result of results) {
    const block = `[${result.rank.toString()}] ${result.title}\n${result.text}`;
    const start = synthesizedText.indexOf(block, cursor);
    if (start === -1) break; // block absent — truncation cut this and all subsequent
    const end = start + block.length;
    citations.push({
      chunkId: result.chunkId,
      sourceId: result.sourceId,
      url: result.url,
      title: result.title,
      rank: result.rank,
      segmentStart: start,
      segmentEnd: end,
    });
    cursor = end;
  }

  return citations;
}

// ---------------------------------------------------------------------------
// GenerationService
// ---------------------------------------------------------------------------

export class GenerationService {
  /**
   * Synthesize a generation response from search results.
   *
   * Token usage is computed from the actual prompt and completion component
   * strings independently, before assembling synthesizedText.  This means
   * promptTokens and completionTokens are always accurate regardless of
   * whether truncation occurred.
   */
  public generate(request: GenerationRequest): Promise<GenerationResponse> {
    const config = GenerationConfigSchema.parse(request.config ?? {});
    const { query, searchResponse } = request;
    const { results, strategyUsed } = searchResponse;

    // Completion component is fixed — compute its token count independently.
    const completionTokens = estimateTokens(SYNTHESIS_SUFFIX);

    // Build prompt component.
    let promptText = buildPromptText(query, strategyUsed, results);
    let truncated = false;

    // Truncate the prompt component only when the combined estimate exceeds
    // maxTokens.  The completion suffix is never truncated.
    const totalEstimated = estimateTokens(promptText) + completionTokens;
    if (totalEstimated > config.maxTokens) {
      const availablePromptChars =
        (config.maxTokens - completionTokens) * CHARS_PER_TOKEN - 3; // 3 for "..."
      promptText =
        availablePromptChars > 0
          ? `${promptText.slice(0, availablePromptChars)}...`
          : "...";
      truncated = true;
    }

    // Token usage from the actual (possibly truncated) component strings.
    const promptTokens = estimateTokens(promptText);

    // Assemble final text and map citations against it.
    const synthesizedText = promptText + SYNTHESIS_SUFFIX;
    const citations = mapCitations(results, synthesizedText);

    logger.debug(
      {
        query,
        strategy: strategyUsed,
        sources: results.length,
        promptTokens,
        completionTokens,
        truncated,
      },
      "generation complete",
    );

    return Promise.resolve({
      query,
      synthesizedText,
      citations,
      tokenUsage: {
        promptTokens,
        completionTokens,
        totalTokens: promptTokens + completionTokens,
      },
      strategyUsed,
      totalSources: results.length,
      truncated,
      generatedAt: new Date().toISOString(),
    });
  }
}
