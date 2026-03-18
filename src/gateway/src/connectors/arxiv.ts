/**
 * ArxivConnector — mock data for academic NLP/RAG papers (language: en).
 *
 * Generates deterministic ConnectorRecords without any network calls.
 */
import { createHash } from "crypto";

import type {
  Connector,
  ConnectorRecord,
  ConnectorResult,
  FetchOptions,
} from "./types.js";

const SOURCE_PREFIX = "arxiv";
const EMBEDDING_DIM = 16;

const MOCK_PAPERS: ReadonlyArray<{
  title: string;
  authors: string[];
  text: string;
  date: string;
}> = [
  {
    title: "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
    authors: ["Patrick Lewis", "Ethan Perez"],
    text: "retrieval augmented generation parametric non-parametric memory knowledge",
    date: "2023-03-01",
  },
  {
    title: "Dense Passage Retrieval for Open-Domain Question Answering",
    authors: ["Vladimir Karpukhin", "Barlas Oguz"],
    text: "dense passage retrieval dual encoder architecture open domain QA",
    date: "2023-06-01",
  },
  {
    title: "REALM: Retrieval-Enhanced Language Model Pre-Training",
    authors: ["Kelvin Guu", "Kenton Lee"],
    text: "language model pre-training retrieval large knowledge corpus REALM",
    date: "2023-09-01",
  },
  {
    title: "Improving Language Models by Retrieving from Trillions of Tokens",
    authors: ["Sebastian Borgeaud", "Arthur Mensch"],
    text: "trillion token retrieval factual accuracy large language models RETRO",
    date: "2023-12-01",
  },
  {
    title: "Atlas: Few-shot Learning with Retrieval Augmented Language Models",
    authors: ["Gautier Izacard", "Patrick Lewis"],
    text: "few-shot learning retrieval augmented language models atlas benchmark",
    date: "2024-03-01",
  },
  {
    title: "Precise Zero-Shot Dense Retrieval without Relevance Labels",
    authors: ["Luyu Gao", "Xueguang Ma"],
    text: "zero-shot dense retrieval hypothetical document embeddings HyDE method",
    date: "2024-06-01",
  },
  {
    title: "In-Context Retrieval-Augmented Language Models",
    authors: ["Ori Ram", "Yoav Levine"],
    text: "in-context retrieval augmented generation frozen language models",
    date: "2024-09-01",
  },
  {
    title: "Self-RAG: Learning to Retrieve, Generate, and Critique",
    authors: ["Akari Asai", "Zeqiu Wu"],
    text: "self-reflective retrieval generation critique mechanism adaptive RAG",
    date: "2024-12-01",
  },
  {
    title: "FLARE: Active Retrieval Augmented Generation",
    authors: ["Zhengbao Jiang", "Frank Xu"],
    text: "active retrieval augmented generation forward-looking active retrieval FLARE",
    date: "2025-03-01",
  },
  {
    title: "Adaptive Retrieval-Augmented Generation on Temporal Knowledge",
    authors: ["Soyeong Jeong", "Jinheon Baek"],
    text: "temporal knowledge adaptation retrieval augmented generation systems",
    date: "2025-06-01",
  },
];

function makeChunkId(url: string, index: number): string {
  return createHash("sha256").update(`${url}:${index}`).digest("hex");
}

export class ArxivConnector implements Connector {
  public readonly sourcePrefix = SOURCE_PREFIX;

  public fetch(options: FetchOptions): Promise<ConnectorResult> {
    const limit = Math.min(options.limit, MOCK_PAPERS.length);
    const records: ConnectorRecord[] = MOCK_PAPERS.slice(0, limit).map((paper, i) => {
      const url = `https://arxiv.example.com/abs/${SOURCE_PREFIX}-${i.toString().padStart(3, "0")}`;
      return {
        chunkId: makeChunkId(url, 0),
        sourceId: `${SOURCE_PREFIX}-${i.toString().padStart(3, "0")}`,
        url,
        title: paper.title,
        text: paper.text,
        authors: paper.authors,
        publishedDate: paper.date,
        language: "en",
        embeddingDim: EMBEDDING_DIM,
      };
    });

    return Promise.resolve({
      records,
      sourcePrefix: SOURCE_PREFIX,
      fetchedAt: new Date().toISOString(),
    });
  }
}
