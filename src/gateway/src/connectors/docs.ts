/**
 * DocsConnector — mock data for API reference documentation (language: en).
 */
import { createHash } from "crypto";

import type {
  Connector,
  ConnectorRecord,
  ConnectorResult,
  FetchOptions,
} from "./types.js";

const SOURCE_PREFIX = "docs";
const EMBEDDING_DIM = 16;

const MOCK_DOCS: ReadonlyArray<{
  title: string;
  text: string;
  date: string;
}> = [
  {
    title: "Weaviate Python Client v4 Reference",
    text: "weaviate python client batch import near text hybrid search graphql",
    date: "2024-01-01",
  },
  {
    title: "Qdrant REST API Documentation",
    text: "qdrant REST API collection points search filter payload operations",
    date: "2024-02-01",
  },
  {
    title: "OpenAI Embeddings API Guide",
    text: "openai embeddings API text-embedding-ada-002 dimensions cosine similarity",
    date: "2024-03-01",
  },
  {
    title: "Anthropic Messages API Reference",
    text: "anthropic messages API claude model parameters tokens streaming",
    date: "2024-04-01",
  },
  {
    title: "LangChain VectorStore Integration Docs",
    text: "langchain vectorstore similarity search max marginal relevance",
    date: "2024-05-01",
  },
  {
    title: "Hugging Face Transformers Pipeline API",
    text: "hugging face transformers pipeline feature extraction sentence",
    date: "2024-06-01",
  },
  {
    title: "tiktoken Tokenizer Documentation",
    text: "tiktoken tokenizer cl100k_base gpt-4 token counting encoding",
    date: "2024-07-01",
  },
  {
    title: "FAISS Index Types and Parameters",
    text: "FAISS IndexFlatL2 IndexIVFFlat quantization GPU acceleration",
    date: "2024-08-01",
  },
  {
    title: "ChromaDB Collections API",
    text: "chromadb collection embedding function query documents metadata",
    date: "2024-09-01",
  },
  {
    title: "Pinecone Index Operations Reference",
    text: "pinecone index upsert query filter namespace pod serverless",
    date: "2024-10-01",
  },
];

function makeChunkId(url: string, index: number): string {
  return createHash("sha256").update(`${url}:${index}`).digest("hex");
}

export class DocsConnector implements Connector {
  public readonly sourcePrefix = SOURCE_PREFIX;

  public fetch(options: FetchOptions): Promise<ConnectorResult> {
    const limit = Math.min(options.limit, MOCK_DOCS.length);
    const records: ConnectorRecord[] = MOCK_DOCS.slice(0, limit).map((doc, i) => {
      const url = `https://docs.example.com/ref/${SOURCE_PREFIX}-${i.toString().padStart(3, "0")}`;
      return {
        chunkId: makeChunkId(url, 0),
        sourceId: `${SOURCE_PREFIX}-${i.toString().padStart(3, "0")}`,
        url,
        title: doc.title,
        text: doc.text,
        authors: [],
        publishedDate: doc.date,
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
