import { describe, it, expect, afterEach } from "vitest";
import { render, screen, fireEvent, cleanup } from "@testing-library/react";

afterEach(cleanup);

import {
  CitationWrapper,
  buildSegments,
  type TextSegment,
} from "../../../src/components/CitationWrapper.js";
import type {
  GenerationCitation,
  TokenUsage,
} from "../../../src/services/api.service.js";

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

const TOKEN_USAGE: TokenUsage = {
  promptTokens: 120,
  completionTokens: 12,
  totalTokens: 132,
};

function makeCitation(
  overrides: Partial<GenerationCitation> & { rank: number },
): GenerationCitation {
  return {
    chunkId: `chunk-${overrides.rank}`,
    sourceId: `src-${overrides.rank}`,
    url: `https://example.com/${overrides.rank}`,
    title: `Title ${overrides.rank}`,
    segmentStart: 0,
    segmentEnd: 0,
    ...overrides,
  };
}

// ---------------------------------------------------------------------------
// buildSegments — pure function tests
// ---------------------------------------------------------------------------

describe("buildSegments — no citations", () => {
  it("returns the whole text as a single plain segment", () => {
    const segs = buildSegments("hello world", []);
    expect(segs).toHaveLength(1);
    expect(segs[0]).toEqual<TextSegment>({ text: "hello world", rank: null });
  });

  it("returns empty array for empty text with no citations", () => {
    expect(buildSegments("", [])).toHaveLength(0);
  });
});

describe("buildSegments — single citation", () => {
  it("highlights the exact cited range and leaves prose as plain", () => {
    // text: "AAABBBCCC"
    //       0123456789
    const cit = makeCitation({ rank: 1, segmentStart: 3, segmentEnd: 6 });
    const segs = buildSegments("AAABBBCCC", [cit]);
    expect(segs).toEqual<TextSegment[]>([
      { text: "AAA", rank: null },
      { text: "BBB", rank: 1 },
      { text: "CCC", rank: null },
    ]);
  });

  it("handles citation at the very start", () => {
    const cit = makeCitation({ rank: 2, segmentStart: 0, segmentEnd: 3 });
    const segs = buildSegments("AAABBB", [cit]);
    expect(segs).toEqual<TextSegment[]>([
      { text: "AAA", rank: 2 },
      { text: "BBB", rank: null },
    ]);
  });

  it("handles citation at the very end", () => {
    const cit = makeCitation({ rank: 3, segmentStart: 3, segmentEnd: 6 });
    const segs = buildSegments("AAABBB", [cit]);
    expect(segs).toEqual<TextSegment[]>([
      { text: "AAA", rank: null },
      { text: "BBB", rank: 3 },
    ]);
  });

  it("handles citation spanning the entire text", () => {
    const cit = makeCitation({ rank: 1, segmentStart: 0, segmentEnd: 5 });
    const segs = buildSegments("HELLO", [cit]);
    expect(segs).toEqual<TextSegment[]>([{ text: "HELLO", rank: 1 }]);
  });
});

describe("buildSegments — multiple citations", () => {
  it("handles two non-overlapping citations with gaps", () => {
    // text:     AABBBCCDDDE
    // offsets:  0123456789A (hex)
    // cit1 [2,5)  → BBB
    // cit2 [7,10) → DDD
    const cit1 = makeCitation({ rank: 1, segmentStart: 2, segmentEnd: 5 });
    const cit2 = makeCitation({ rank: 2, segmentStart: 7, segmentEnd: 10 });
    const segs = buildSegments("AABBBCCDDDE", [cit1, cit2]);
    expect(segs).toEqual<TextSegment[]>([
      { text: "AA", rank: null },
      { text: "BBB", rank: 1 },
      { text: "CC", rank: null },
      { text: "DDD", rank: 2 },
      { text: "E", rank: null },
    ]);
  });

  it("works correctly when citations are provided out of order", () => {
    const cit2 = makeCitation({ rank: 2, segmentStart: 7, segmentEnd: 10 });
    const cit1 = makeCitation({ rank: 1, segmentStart: 2, segmentEnd: 5 });
    const segs = buildSegments("AABBBCCDDDE", [cit2, cit1]);
    expect(segs[1]).toEqual<TextSegment>({ text: "BBB", rank: 1 });
    expect(segs[3]).toEqual<TextSegment>({ text: "DDD", rank: 2 });
  });

  it("adjacent citations produce no gaps between them", () => {
    const cit1 = makeCitation({ rank: 1, segmentStart: 0, segmentEnd: 3 });
    const cit2 = makeCitation({ rank: 2, segmentStart: 3, segmentEnd: 6 });
    const segs = buildSegments("AAABBB", [cit1, cit2]);
    expect(segs).toEqual<TextSegment[]>([
      { text: "AAA", rank: 1 },
      { text: "BBB", rank: 2 },
    ]);
  });
});

describe("buildSegments — overlap guard", () => {
  it("skips the fully-overlapping second citation", () => {
    // cit1 [0,6) spans everything; cit2 [2,4) is inside cit1
    const cit1 = makeCitation({ rank: 1, segmentStart: 0, segmentEnd: 6 });
    const cit2 = makeCitation({ rank: 2, segmentStart: 2, segmentEnd: 4 });
    const segs = buildSegments("ABCDEF", [cit1, cit2]);
    // cit1 consumes [0,6); cit2 start clamped to cursor=6, which >= end=4 → skipped
    expect(segs).toEqual<TextSegment[]>([{ text: "ABCDEF", rank: 1 }]);
  });

  it("clamps a partially-overlapping citation to start at cursor", () => {
    // cit1 [0,4); cit2 [2,6) — cit2 start clamped to 4
    const cit1 = makeCitation({ rank: 1, segmentStart: 0, segmentEnd: 4 });
    const cit2 = makeCitation({ rank: 2, segmentStart: 2, segmentEnd: 6 });
    const segs = buildSegments("ABCDEF", [cit1, cit2]);
    expect(segs).toEqual<TextSegment[]>([
      { text: "ABCD", rank: 1 },
      { text: "EF", rank: 2 },
    ]);
  });
});

describe("buildSegments — degenerate ranges", () => {
  it("filters out inverted ranges (segmentEnd ≤ segmentStart)", () => {
    const badCit = makeCitation({ rank: 1, segmentStart: 5, segmentEnd: 3 });
    const segs = buildSegments("ABCDEFG", [badCit]);
    expect(segs).toHaveLength(1);
    expect(segs[0]).toEqual<TextSegment>({ text: "ABCDEFG", rank: null });
  });

  it("filters out zero-length ranges (segmentStart === segmentEnd)", () => {
    const zeroCit = makeCitation({ rank: 1, segmentStart: 2, segmentEnd: 2 });
    const segs = buildSegments("ABCDE", [zeroCit]);
    expect(segs).toHaveLength(1);
    expect(segs[0]).toEqual<TextSegment>({ text: "ABCDE", rank: null });
  });
});

// ---------------------------------------------------------------------------
// CitationWrapper — rendering
// ---------------------------------------------------------------------------

const SYNTH_TEXT = "Query: what is RAG\n\nRetrieval text here.\n\nSynthesized answer.";

const CITATIONS: GenerationCitation[] = [
  makeCitation({ rank: 1, segmentStart: 7, segmentEnd: 19, title: "RAG Paper", url: "https://arxiv.example.com/001" }),
  makeCitation({ rank: 2, segmentStart: 21, segmentEnd: 38, title: "Dense Retrieval", url: "https://arxiv.example.com/002" }),
];

describe("CitationWrapper — rendering", () => {
  it("renders synthesized text content", () => {
    render(
      <CitationWrapper
        citations={CITATIONS}
        synthesizedText={SYNTH_TEXT}
        tokenUsage={TOKEN_USAGE}
      />,
    );
    expect(screen.getByText("Query:", { exact: false })).toBeTruthy();
  });

  it("renders all citation cards", () => {
    render(
      <CitationWrapper
        citations={CITATIONS}
        synthesizedText={SYNTH_TEXT}
        tokenUsage={TOKEN_USAGE}
      />,
    );
    expect(screen.getByTestId("citation-card-rank-1")).toBeTruthy();
    expect(screen.getByTestId("citation-card-rank-2")).toBeTruthy();
  });

  it("renders citation titles", () => {
    render(
      <CitationWrapper
        citations={CITATIONS}
        synthesizedText={SYNTH_TEXT}
        tokenUsage={TOKEN_USAGE}
      />,
    );
    expect(screen.getByText("RAG Paper")).toBeTruthy();
    expect(screen.getByText("Dense Retrieval")).toBeTruthy();
  });

  it("renders token usage values", () => {
    render(
      <CitationWrapper
        citations={CITATIONS}
        synthesizedText={SYNTH_TEXT}
        tokenUsage={TOKEN_USAGE}
      />,
    );
    expect(screen.getByTestId("token-prompt").textContent).toBe("120");
    expect(screen.getByTestId("token-completion").textContent).toBe("12");
    expect(screen.getByTestId("token-total").textContent).toBe("132");
  });

  it("renders with no citations without crashing", () => {
    render(
      <CitationWrapper
        citations={[]}
        synthesizedText="plain text"
        tokenUsage={TOKEN_USAGE}
      />,
    );
    expect(screen.getByText("plain text")).toBeTruthy();
  });
});

// ---------------------------------------------------------------------------
// CitationWrapper — hover highlighting
// ---------------------------------------------------------------------------

describe("CitationWrapper — hover highlighting", () => {
  it("applies active highlight class to text segment on citation card hover", () => {
    render(
      <CitationWrapper
        citations={CITATIONS}
        synthesizedText={SYNTH_TEXT}
        tokenUsage={TOKEN_USAGE}
      />,
    );

    const card = screen.getByTestId("citation-card-rank-1");
    const segment = screen.getByTestId("text-segment-rank-1");

    // Before hover: no active highlight class
    expect(segment.className).not.toContain("ring-1");

    fireEvent.mouseEnter(card);
    expect(segment.className).toContain("ring-1");

    fireEvent.mouseLeave(card);
    expect(segment.className).not.toContain("ring-1");
  });

  it("applies active ring to the hovered citation card itself", () => {
    render(
      <CitationWrapper
        citations={CITATIONS}
        synthesizedText={SYNTH_TEXT}
        tokenUsage={TOKEN_USAGE}
      />,
    );

    const card = screen.getByTestId("citation-card-rank-2");

    fireEvent.mouseEnter(card);
    expect(card.className).toContain("ring-amber-400/50");

    fireEvent.mouseLeave(card);
    expect(card.className).not.toContain("ring-amber-400/50");
  });

  it("does not highlight the non-hovered rank's segment", () => {
    render(
      <CitationWrapper
        citations={CITATIONS}
        synthesizedText={SYNTH_TEXT}
        tokenUsage={TOKEN_USAGE}
      />,
    );

    const card1 = screen.getByTestId("citation-card-rank-1");
    const segment2 = screen.getByTestId("text-segment-rank-2");

    fireEvent.mouseEnter(card1);
    expect(segment2.className).not.toContain("ring-1");
  });
});
