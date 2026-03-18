/**
 * BlogConnector — mock data for ML engineering blog posts (language: en).
 */
import { createHash } from "crypto";

import type {
  Connector,
  ConnectorRecord,
  ConnectorResult,
  FetchOptions,
} from "./types.js";

const SOURCE_PREFIX = "blog";
const EMBEDDING_DIM = 16;

const MOCK_POSTS: ReadonlyArray<{
  title: string;
  authors: string[];
  text: string;
  date: string;
}> = [
  {
    title: "Building Production RAG Pipelines with LangChain",
    authors: ["Harrison Chase"],
    text: "production RAG pipeline langchain vector store retrieval chain",
    date: "2023-06-01",
  },
  {
    title: "Vector Databases Compared: Pinecone vs Weaviate vs Qdrant",
    authors: ["Bob van Luijt"],
    text: "vector database pinecone weaviate qdrant performance benchmark",
    date: "2023-08-01",
  },
  {
    title: "Chunking Strategies for Optimal Retrieval Performance",
    authors: ["Andrei Vasilescu"],
    text: "chunking strategies sliding window semantic paragraph splitting",
    date: "2023-10-01",
  },
  {
    title: "Embedding Models Benchmarks 2024",
    authors: ["Nils Reimers"],
    text: "embedding model MTEB sentence transformers performance comparison",
    date: "2023-12-01",
  },
  {
    title: "Hybrid Search: Combining BM25 and Dense Retrieval",
    authors: ["Jimmy Lin"],
    text: "hybrid search BM25 sparse dense retrieval reciprocal rank fusion",
    date: "2024-02-01",
  },
  {
    title: "Re-ranking with Cross-Encoders in RAG Systems",
    authors: ["Nils Reimers", "Iryna Gurevych"],
    text: "cross encoder re-ranking precision retrieval augmented generation",
    date: "2024-04-01",
  },
  {
    title: "Evaluating RAG with RAGAS Framework",
    authors: ["Shahul Es"],
    text: "RAGAS faithfulness answer relevancy context precision recall",
    date: "2024-06-01",
  },
  {
    title: "LLM Observability: Tracing RAG Pipelines",
    authors: ["Traceloop Team"],
    text: "LLM observability tracing spans tokens latency RAG monitoring",
    date: "2024-08-01",
  },
  {
    title: "Cost Optimization in Production RAG Systems",
    authors: ["Shreya Rajpal"],
    text: "cost optimization batching caching retrieval LLM applications",
    date: "2024-10-01",
  },
  {
    title: "Fine-tuning Embedding Models for Domain Adaptation",
    authors: ["John Javier"],
    text: "fine-tuning sentence transformers domain adaptation contrastive",
    date: "2024-12-01",
  },
];

function makeChunkId(url: string, index: number): string {
  return createHash("sha256").update(`${url}:${index}`).digest("hex");
}

export class BlogConnector implements Connector {
  public readonly sourcePrefix = SOURCE_PREFIX;

  public fetch(options: FetchOptions): Promise<ConnectorResult> {
    const limit = Math.min(options.limit, MOCK_POSTS.length);
    const records: ConnectorRecord[] = MOCK_POSTS.slice(0, limit).map((post, i) => {
      const url = `https://blog.example.com/post/${SOURCE_PREFIX}-${i.toString().padStart(3, "0")}`;
      return {
        chunkId: makeChunkId(url, 0),
        sourceId: `${SOURCE_PREFIX}-${i.toString().padStart(3, "0")}`,
        url,
        title: post.title,
        text: post.text,
        authors: post.authors,
        publishedDate: post.date,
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
