/**
 * ResearchConnector — mock data for multilingual research papers (de/es/zh).
 */
import { createHash } from "crypto";

import type {
  Connector,
  ConnectorRecord,
  ConnectorResult,
  FetchOptions,
} from "./types.js";

const SOURCE_PREFIX = "research";
const EMBEDDING_DIM = 16;

const MOCK_PAPERS: ReadonlyArray<{
  title: string;
  authors: string[];
  text: string;
  date: string;
  language: string;
}> = [
  {
    title: "Informationsextraktion mit neuronalen Netzwerken",
    authors: ["Hans Müller", "Klaus Weber"],
    text: "Informationsextraktion neuronale Netzwerke benannte Entitäten",
    date: "2023-04-01",
    language: "de",
  },
  {
    title: "Deutsche Sprachmodelle für die Textklassifikation",
    authors: ["Anna Schmidt"],
    text: "deutsche Sprachmodelle BERT GPT Textklassifikation Stimmungsanalyse",
    date: "2023-07-01",
    language: "de",
  },
  {
    title: "Wissensrepräsentation in großen Sprachmodellen",
    authors: ["Friedrich Bauer", "Maria Fischer"],
    text: "Wissensrepräsentation Wissensgraph Einbettungen Sprachmodell",
    date: "2023-10-01",
    language: "de",
  },
  {
    title: "Recuperación de Información con Modelos Densos",
    authors: ["Carlos García", "Ana Martínez"],
    text: "recuperación información modelos densos bi-encoder vectorial",
    date: "2024-01-01",
    language: "es",
  },
  {
    title: "Procesamiento del Lenguaje Natural en Español",
    authors: ["Sofía López"],
    text: "procesamiento lenguaje natural español BERT multilingual embeddings",
    date: "2024-04-01",
    language: "es",
  },
  {
    title: "Modelos de Lenguaje para la Generación de Texto",
    authors: ["Javier Rodríguez", "Elena Sánchez"],
    text: "generación texto modelos lenguaje español fine-tuning corpus",
    date: "2024-07-01",
    language: "es",
  },
  {
    title: "基于检索增强的中文问答系统",
    authors: ["张伟", "李娜"],
    text: "检索增强中文问答系统向量数据库语义搜索",
    date: "2024-10-01",
    language: "zh",
  },
  {
    title: "大型语言模型的知识表示与推理",
    authors: ["王芳", "陈明"],
    text: "大语言模型知识存储推理能力涌现",
    date: "2025-01-01",
    language: "zh",
  },
  {
    title: "多语言嵌入模型的跨语言检索",
    authors: ["刘洋", "赵强"],
    text: "多语言嵌入跨语言检索零样本迁移",
    date: "2025-04-01",
    language: "zh",
  },
  {
    title: "面向领域适应的检索增强生成",
    authors: ["黄敏", "周杰"],
    text: "领域适应检索增强生成微调对比学习",
    date: "2025-07-01",
    language: "zh",
  },
];

function makeChunkId(url: string, index: number): string {
  return createHash("sha256").update(`${url}:${index}`).digest("hex");
}

export class ResearchConnector implements Connector {
  public readonly sourcePrefix = SOURCE_PREFIX;

  public fetch(options: FetchOptions): Promise<ConnectorResult> {
    const limit = Math.min(options.limit, MOCK_PAPERS.length);
    const records: ConnectorRecord[] = MOCK_PAPERS.slice(0, limit).map((paper, i) => {
      const url = `https://research.example.com/paper/${SOURCE_PREFIX}-${i.toString().padStart(3, "0")}`;
      return {
        chunkId: makeChunkId(url, 0),
        sourceId: `${SOURCE_PREFIX}-${i.toString().padStart(3, "0")}`,
        url,
        title: paper.title,
        text: paper.text,
        authors: paper.authors,
        publishedDate: paper.date,
        language: paper.language,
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
