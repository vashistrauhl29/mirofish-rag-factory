/**
 * CitationWrapper — displays a synthesized RAG answer with interactive
 * citation-offset highlighting.
 *
 * When the user hovers a citation card the character range
 * [segmentStart, segmentEnd) inside the synthesized text is highlighted.
 * The reverse is also true: the card matching a highlighted span receives
 * a visual accent border.
 *
 * `buildSegments` is exported as a pure function so it can be unit-tested
 * independently of any React rendering.
 */
import React, { useState, useMemo } from "react";

import type {
  GenerationCitation,
  TokenUsage,
} from "../services/api.service.js";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/** A contiguous slice of the synthesized text with its citation ownership. */
export interface TextSegment {
  text: string;
  /** Citation rank this segment belongs to. null = plain prose. */
  rank: number | null;
}

export interface CitationWrapperProps {
  synthesizedText: string;
  citations: GenerationCitation[];
  tokenUsage: TokenUsage;
}

// ---------------------------------------------------------------------------
// buildSegments — pure, exported for testing
// ---------------------------------------------------------------------------

/**
 * Splits `text` into an ordered list of plain/highlighted segments using the
 * character-offset ranges from `citations`.
 *
 * Overlap guard: if a later citation starts before the cursor has advanced
 * past the previous one, the start is clamped to `cursor` so the earlier
 * segment is never split and no character is double-attributed.
 *
 * Zero-length or inverted ranges (segmentEnd ≤ segmentStart) are silently
 * skipped — this happens legitimately when the gateway truncates long prompts.
 */
export function buildSegments(
  text: string,
  citations: GenerationCitation[],
): TextSegment[] {
  const sorted = [...citations]
    .filter((c) => c.segmentEnd > c.segmentStart)
    .sort((a, b) => a.segmentStart - b.segmentStart || a.rank - b.rank);

  const segments: TextSegment[] = [];
  let cursor = 0;

  for (const cit of sorted) {
    // Clamp start to cursor to handle overlaps.
    const start = Math.max(cit.segmentStart, cursor);
    const end = Math.min(cit.segmentEnd, text.length);

    // The overlap guard has fully consumed this range — skip.
    if (start >= end) continue;

    // Plain prose gap before this citation.
    if (start > cursor) {
      segments.push({ text: text.slice(cursor, start), rank: null });
    }

    segments.push({ text: text.slice(start, end), rank: cit.rank });
    cursor = end;
  }

  // Trailing prose after the last citation.
  if (cursor < text.length) {
    segments.push({ text: text.slice(cursor), rank: null });
  }

  return segments.filter((s) => s.text.length > 0);
}

// ---------------------------------------------------------------------------
// CitationWrapper
// ---------------------------------------------------------------------------

export function CitationWrapper({
  synthesizedText,
  citations,
  tokenUsage,
}: CitationWrapperProps): React.ReactElement {
  const [hoveredRank, setHoveredRank] = useState<number | null>(null);

  const segments = useMemo(
    () => buildSegments(synthesizedText, citations),
    [synthesizedText, citations],
  );

  const sortedCitations = useMemo(
    () => [...citations].sort((a, b) => a.rank - b.rank),
    [citations],
  );

  return (
    <div className="space-y-4">
      {/* ------------------------------------------------------------------ */}
      {/* Synthesized text + citation cards side by side                      */}
      {/* ------------------------------------------------------------------ */}
      <div className="flex gap-4 items-start">
        {/* Text pane */}
        <div
          className="flex-1 min-w-0 bg-slate-800 rounded-xl ring-1 ring-slate-700 p-5 text-sm text-slate-200 leading-relaxed"
          style={{ whiteSpace: "pre-wrap" }}
        >
          {segments.map((seg, i) =>
            seg.rank === null ? (
              <span key={i}>{seg.text}</span>
            ) : (
              <span
                key={i}
                className={
                  hoveredRank === seg.rank
                    ? "bg-amber-400/40 text-amber-100 ring-1 ring-amber-400/60 rounded-sm transition-colors duration-150"
                    : "bg-amber-400/15 text-amber-100 rounded-sm transition-colors duration-150"
                }
                data-rank={seg.rank}
                data-testid={`text-segment-rank-${seg.rank}`}
              >
                {seg.text}
              </span>
            ),
          )}
        </div>

        {/* Citation cards */}
        {sortedCitations.length > 0 && (
          <div className="w-72 shrink-0 space-y-2 max-h-[32rem] overflow-y-auto pr-1">
            {sortedCitations.map((cit) => (
              <div
                key={cit.chunkId}
                className={`bg-slate-800 ring-1 rounded-lg p-3 cursor-default transition-all duration-150 ${
                  hoveredRank === cit.rank
                    ? "ring-amber-400/50 bg-slate-700"
                    : "ring-slate-700 hover:ring-slate-600"
                }`}
                data-testid={`citation-card-rank-${cit.rank}`}
                onMouseEnter={() => setHoveredRank(cit.rank)}
                onMouseLeave={() => setHoveredRank(null)}
              >
                <div className="flex items-start gap-2">
                  <span className="shrink-0 w-5 h-5 rounded-full bg-indigo-500/20 text-indigo-400 text-[10px] font-bold flex items-center justify-center ring-1 ring-indigo-500/30">
                    {cit.rank}
                  </span>
                  <div className="min-w-0">
                    <p className="text-xs font-semibold text-slate-200 leading-tight truncate">
                      {cit.title}
                    </p>
                    <a
                      className="text-[10px] text-indigo-400 hover:text-indigo-300 truncate block mt-0.5 transition-colors"
                      href={cit.url}
                      rel="noopener noreferrer"
                      target="_blank"
                    >
                      {cit.url}
                    </a>
                    <p className="text-[10px] text-slate-500 mt-1 font-mono">
                      [{cit.segmentStart}–{cit.segmentEnd}]
                    </p>
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* ------------------------------------------------------------------ */}
      {/* Token usage strip                                                   */}
      {/* ------------------------------------------------------------------ */}
      <div className="bg-slate-800 ring-1 ring-slate-700 rounded-xl px-5 py-3 flex items-center gap-6 text-xs text-slate-400">
        <span className="font-semibold text-slate-300">Token usage</span>
        <div className="flex items-center gap-1.5">
          <span className="w-2 h-2 rounded-full bg-indigo-500" />
          <span>
            Prompt:{" "}
            <span
              className="font-mono text-slate-200"
              data-testid="token-prompt"
            >
              {tokenUsage.promptTokens}
            </span>
          </span>
        </div>
        <div className="flex items-center gap-1.5">
          <span className="w-2 h-2 rounded-full bg-indigo-300" />
          <span>
            Completion:{" "}
            <span
              className="font-mono text-slate-200"
              data-testid="token-completion"
            >
              {tokenUsage.completionTokens}
            </span>
          </span>
        </div>
        <div className="flex items-center gap-1.5 ml-auto">
          <span>Total:</span>
          <span
            className="font-mono font-bold text-slate-100"
            data-testid="token-total"
          >
            {tokenUsage.totalTokens}
          </span>
        </div>
      </div>
    </div>
  );
}
