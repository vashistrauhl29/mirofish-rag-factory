/**
 * NewsConnector — mock data for AI industry news (languages: en + fr).
 */
import { createHash } from "crypto";

import type {
  Connector,
  ConnectorRecord,
  ConnectorResult,
  FetchOptions,
} from "./types.js";

const SOURCE_PREFIX = "news";
const EMBEDDING_DIM = 16;

const MOCK_ARTICLES: ReadonlyArray<{
  title: string;
  authors: string[];
  text: string;
  date: string;
  language: string;
}> = [
  {
    title: "OpenAI Launches GPT-4 Turbo with 128k Context",
    authors: ["TechCrunch Staff"],
    text: "GPT-4 turbo 128k context window pricing function calling JSON",
    date: "2023-09-01",
    language: "en",
  },
  {
    title: "Google DeepMind Releases Gemini Ultra",
    authors: ["DeepMind Team"],
    text: "Gemini Ultra multimodal benchmark reasoning mathematics coding",
    date: "2023-11-01",
    language: "en",
  },
  {
    title: "Mistral AI Raises Series A Funding Round",
    authors: ["Reuters AI"],
    text: "Mistral AI funding valuation European startup large language model",
    date: "2024-01-01",
    language: "en",
  },
  {
    title: "Anthropic Claude 3 Achieves State-of-the-Art Results",
    authors: ["The Verge"],
    text: "Claude 3 Opus Sonnet Haiku benchmark evaluation safety alignment",
    date: "2024-03-01",
    language: "en",
  },
  {
    title: "Meta Releases Llama 2 Open Source Model",
    authors: ["Wired Staff"],
    text: "Llama 2 open source meta AI community fine-tuning deployment",
    date: "2024-05-01",
    language: "en",
  },
  {
    title: "OpenAI annonce GPT-4o avec capacités multimodales",
    authors: ["Le Monde Tech"],
    text: "GPT-4o multimodal voix vision interaction naturelle temps réel",
    date: "2024-07-01",
    language: "fr",
  },
  {
    title: "Mistral publie son modèle Mixtral 8x7B en open source",
    authors: ["Numerama"],
    text: "Mixtral 8x7B mixture experts architecture open source performance",
    date: "2024-09-01",
    language: "fr",
  },
  {
    title: "Google lance Gemini Advanced pour les utilisateurs Pro",
    authors: ["01net"],
    text: "Gemini Advanced Google One abonnement modèle frontier capacités",
    date: "2024-11-01",
    language: "fr",
  },
  {
    title: "Cohere lance Command R pour les applications RAG",
    authors: ["ZDNet France"],
    text: "Command R RAG optimisé entreprise citations grounding factuel",
    date: "2025-01-01",
    language: "fr",
  },
  {
    title: "Hugging Face dépasse un million de modèles sur le Hub",
    authors: ["Journal du Net"],
    text: "Hugging Face million modèles communauté open source machine learning",
    date: "2025-03-01",
    language: "fr",
  },
];

function makeChunkId(url: string, index: number): string {
  return createHash("sha256").update(`${url}:${index}`).digest("hex");
}

export class NewsConnector implements Connector {
  public readonly sourcePrefix = SOURCE_PREFIX;

  public fetch(options: FetchOptions): Promise<ConnectorResult> {
    const limit = Math.min(options.limit, MOCK_ARTICLES.length);
    const records: ConnectorRecord[] = MOCK_ARTICLES.slice(0, limit).map(
      (article, i) => {
        const url = `https://news.example.com/article/${SOURCE_PREFIX}-${i.toString().padStart(3, "0")}`;
        return {
          chunkId: makeChunkId(url, 0),
          sourceId: `${SOURCE_PREFIX}-${i.toString().padStart(3, "0")}`,
          url,
          title: article.title,
          text: article.text,
          authors: article.authors,
          publishedDate: article.date,
          language: article.language,
          embeddingDim: EMBEDDING_DIM,
        };
      },
    );

    return Promise.resolve({
      records,
      sourcePrefix: SOURCE_PREFIX,
      fetchedAt: new Date().toISOString(),
    });
  }
}
