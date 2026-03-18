"""Full-pipeline assessment script for the MiroFish forecasting lab.

Instantiates the complete retrieval-augmented generation pipeline:

  VectorStoreSimulator → QueryAnalyzer → RetrievalOrchestrator → GenerationSimulator

Ingests a deterministic 50-chunk seed dataset, runs a 20-query assessment
matrix covering all search strategies and metadata filter combinations, and
serialises a ``blueprint.json`` architecture specification to disk.

Usage::

    python -m harvester.run_assessment          # writes blueprint.json to CWD
    python -m harvester.run_assessment out.json # custom output path

Exports
-------
run_assessment : main entry-point function
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from harvester.generation_simulator import GenerationSimulator
from harvester.models import ChunkedDocument, EmbeddedChunk
from harvester.query_analyzer import QueryAnalyzer, SearchStrategy
from harvester.retrieval_orchestrator import RetrievalOrchestrator
from harvester.vector_store_simulator import VectorStoreSimulator

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_EMBEDDING_DIM: int = 16
_MODEL_NAME: str = "stub-minilm-16d"
_FIXED_AT: str = "2025-01-01T00:00:00+00:00"

# ---------------------------------------------------------------------------
# Seed dataset
# ---------------------------------------------------------------------------

#: Five topic groups x 10 chunks each = 50 total.
_SEED_SPECS: list[dict[str, object]] = [
    # --- arxiv: NLP / RAG papers (en) ---
    {
        "source_prefix": "arxiv",
        "titles": [
            "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
            "Dense Passage Retrieval for Open-Domain Question Answering",
            "REALM: Retrieval-Enhanced Language Model Pre-Training",
            "Improving Language Models by Retrieving from Trillions of Tokens",
            "Atlas: Few-shot Learning with Retrieval Augmented Language Models",
            "Precise Zero-Shot Dense Retrieval without Relevance Labels",
            "In-Context Retrieval-Augmented Language Models",
            "Self-RAG: Learning to Retrieve, Generate, and Critique",
            "FLARE: Active Retrieval Augmented Generation",
            "Adaptive Retrieval-Augmented Generation on Temporal Knowledge",
        ],
        "authors_pool": [
            ("Patrick Lewis", "Ethan Perez"),
            ("Vladimir Karpukhin", "Barlas Oguz"),
            ("Kelvin Guu", "Kenton Lee"),
            ("Sebastian Borgeaud", "Arthur Mensch"),
            ("Gautier Izacard", "Patrick Lewis"),
            ("Luyu Gao", "Xueguang Ma"),
            ("Ori Ram", "Yoav Levine"),
            ("Akari Asai", "Zeqiu Wu"),
            ("Zhengbao Jiang", "Frank Xu"),
            ("Soyeong Jeong", "Jinheon Baek"),
        ],
        "language": "en",
        "date_start": "2023-03-01",
        "date_step_months": 3,
        "texts": [
            "retrieval augmented generation parametric non-parametric memory",
            "dense passage retrieval dual encoder architecture open domain QA",
            "language model pre-training retrieval large knowledge corpus",
            "trillion token retrieval factual accuracy large language models",
            "few-shot learning retrieval augmented language models atlas",
            "zero-shot dense retrieval hypothetical document embeddings HyDE",
            "in-context retrieval augmented generation frozen language models",
            "self-reflective retrieval generation critique mechanism RAG",
            "active retrieval augmented generation forward-looking FLARE",
            "temporal knowledge adaptation retrieval augmented generation",
        ],
    },
    # --- blog: ML engineering posts (en) ---
    {
        "source_prefix": "blog",
        "titles": [
            "Building Production RAG Pipelines with LangChain",
            "Vector Databases Compared: Pinecone vs Weaviate vs Qdrant",
            "Chunking Strategies for Optimal Retrieval Performance",
            "Embedding Models Benchmarks 2024",
            "Hybrid Search: Combining BM25 and Dense Retrieval",
            "Re-ranking with Cross-Encoders in RAG Systems",
            "Evaluating RAG with RAGAS Framework",
            "LLM Observability: Tracing RAG Pipelines",
            "Cost Optimization in Production RAG Systems",
            "Fine-tuning Embedding Models for Domain Adaptation",
        ],
        "authors_pool": [
            ("Harrison Chase",),
            ("Bob van Luijt",),
            ("Andrei Vasilescu",),
            ("Nils Reimers",),
            ("Jimmy Lin",),
            ("Nils Reimers", "Iryna Gurevych"),
            ("Shahul Es",),
            ("Traceloop Team",),
            ("Shreya Rajpal",),
            ("John Javier",),
        ],
        "language": "en",
        "date_start": "2023-06-01",
        "date_step_months": 2,
        "texts": [
            "production RAG pipeline langchain vector store retrieval chain",
            "vector database pinecone weaviate qdrant performance benchmark",
            "chunking strategies sliding window semantic paragraph splitting",
            "embedding model MTEB sentence transformers performance comparison",
            "hybrid search BM25 sparse dense retrieval reciprocal rank fusion",
            "cross encoder re-ranking precision retrieval augmented generation",
            "RAGAS faithfulness answer relevancy context precision recall",
            "LLM observability tracing spans tokens latency RAG monitoring",
            "cost optimization batching caching retrieval LLM applications",
            "fine-tuning sentence transformers domain adaptation contrastive",
        ],
    },
    # --- docs: API reference docs (en, no authors) ---
    {
        "source_prefix": "docs",
        "titles": [
            "Weaviate Python Client v4 Reference",
            "Qdrant REST API Documentation",
            "OpenAI Embeddings API Guide",
            "Anthropic Messages API Reference",
            "LangChain VectorStore Integration Docs",
            "Hugging Face Transformers Pipeline API",
            "tiktoken Tokenizer Documentation",
            "FAISS Index Types and Parameters",
            "ChromaDB Collections API",
            "Pinecone Index Operations Reference",
        ],
        "authors_pool": [()] * 10,  # type: ignore[list-item]
        "language": "en",
        "date_start": "2024-01-01",
        "date_step_months": 1,
        "texts": [
            "weaviate python client batch import near text hybrid search graphql",
            "qdrant REST API collection points search filter payload operations",
            "openai embeddings API text-embedding-ada-002 dimensions cosine similarity",
            "anthropic messages API claude model parameters tokens streaming response",
            "langchain vectorstore similarity search max marginal relevance retrieval",
            "hugging face transformers pipeline feature extraction sentence similarity",
            "tiktoken tokenizer cl100k_base gpt-4 token counting encoding decoding",
            "FAISS IndexFlatL2 IndexIVFFlat quantization GPU acceleration similarity",
            "chromadb collection embedding function query documents metadata filtering",
            "pinecone index upsert query filter namespace pod serverless operations",
        ],
    },
    # --- news: AI industry news (en + fr mix) ---
    {
        "source_prefix": "news",
        "titles": [
            "OpenAI Launches GPT-4 Turbo with 128k Context",
            "Google DeepMind Releases Gemini Ultra",
            "Mistral AI Raises Series A Funding Round",
            "Anthropic Claude 3 Achieves State-of-the-Art Results",
            "Meta Releases Llama 2 Open Source Model",
            "OpenAI annonce GPT-4o avec capacités multimodales",
            "Mistral publie son modèle Mixtral 8x7B en open source",
            "Google lance Gemini Advanced pour les utilisateurs Pro",
            "Cohere lance Command R pour les applications RAG",
            "Hugging Face dépasse un million de modèles sur le Hub",
        ],
        "authors_pool": [
            ("TechCrunch Staff",),
            ("DeepMind Team",),
            ("Reuters AI",),
            ("The Verge",),
            ("Wired Staff",),
            ("Le Monde Tech",),
            ("Numerama",),
            ("01net",),
            ("ZDNet France",),
            ("Journal du Net",),
        ],
        "language_per_chunk": [
            "en",
            "en",
            "en",
            "en",
            "en",
            "fr",
            "fr",
            "fr",
            "fr",
            "fr",
        ],
        "date_start": "2023-09-01",
        "date_step_months": 2,
        "texts": [
            "GPT-4 turbo 128k context window pricing function calling JSON",
            "Gemini Ultra multimodal benchmark reasoning mathematics coding",
            "Mistral AI funding valuation European AI startup large language model",
            "Claude 3 Opus Sonnet Haiku benchmark evaluation safety alignment",
            "Llama 2 open source meta AI research community fine-tuning deployment",
            "GPT-4o multimodal voix vision temps réel interaction naturelle",
            "Mixtral 8x7B mixture experts architecture open source performance",
            "Gemini Advanced Google One abonnement modèle frontier capacités",
            "Command R RAG optimisé entreprise citations grounding factuel",
            "Hugging Face million modèles communauté open source machine learning",
        ],
    },
    # --- research: multilingual papers (de, es, zh) ---
    {
        "source_prefix": "research",
        "titles": [
            "Informationsextraktion mit neuronalen Netzwerken",
            "Deutsche Sprachmodelle für die Textklassifikation",
            "Wissensrepräsentation in großen Sprachmodellen",
            "Recuperación de Información con Modelos Densos",
            "Procesamiento del Lenguaje Natural en Español",
            "Modelos de Lenguaje para la Generación de Texto",
            "基于检索增强的中文问答系统",
            "大型语言模型的知识表示与推理",
            "多语言嵌入模型的跨语言检索",
            "面向领域适应的检索增强生成",
        ],
        "authors_pool": [
            ("Hans Müller", "Klaus Weber"),
            ("Anna Schmidt",),
            ("Friedrich Bauer", "Maria Fischer"),
            ("Carlos García", "Ana Martínez"),
            ("Sofía López",),
            ("Javier Rodríguez", "Elena Sánchez"),
            ("张伟", "李娜"),
            ("王芳", "陈明"),
            ("刘洋", "赵强"),
            ("黄敏", "周杰"),
        ],
        "language_per_chunk": [
            "de",
            "de",
            "de",
            "es",
            "es",
            "es",
            "zh",
            "zh",
            "zh",
            "zh",
        ],
        "date_start": "2023-04-01",
        "date_step_months": 3,
        "texts": [
            "Informationsextraktion neuronale Netzwerke benannte Entitäten Beziehungen",
            "deutsche Sprachmodelle BERT GPT Textklassifikation Stimmungsanalyse",
            "Wissensrepräsentation Wissensgraph Einbettungen Sprachmodell Inferenz",
            "recuperación información modelos densos bi-encoder vectorial",
            "procesamiento lenguaje natural español BERT multilingual embeddings",
            "generación texto modelos lenguaje español fine-tuning corpus",
            "检索增强中文问答系统向量数据库语义搜索",
            "大语言模型知识存储推理能力涌现",
            "多语言嵌入跨语言检索零样本迁移",
            "领域适应检索增强生成微调对比学习",
        ],
    },
]

#: 20-query assessment matrix.
_QUERY_MATRIX: list[dict[str, object]] = [
    # --- SEMANTIC queries (1-6) ---
    {
        "label": "sem_01_rag_overview",
        "raw_query": "What is retrieval augmented generation and how does it work?",
        "top_k": 10,
        "expected_strategy": SearchStrategy.SEMANTIC,
    },
    {
        "label": "sem_02_dense_retrieval",
        "raw_query": "How do dense passage retrieval models compare to sparse methods?",
        "top_k": 10,
        "expected_strategy": SearchStrategy.SEMANTIC,
    },
    {
        "label": "sem_03_embedding_models",
        "raw_query": "Explain the differences between sentence transformer models",
        "top_k": 5,
        "expected_strategy": SearchStrategy.SEMANTIC,
    },
    {
        "label": "sem_04_vector_databases",
        "raw_query": "What are the trade-offs between vector database systems?",
        "top_k": 5,
        "expected_strategy": SearchStrategy.SEMANTIC,
    },
    {
        "label": "sem_05_chunking_strategies",
        "raw_query": "Describe optimal chunking strategies for retrieval performance",
        "top_k": 5,
        "expected_strategy": SearchStrategy.SEMANTIC,
    },
    {
        "label": "sem_06_stopwords_fallback",
        "raw_query": "the a an of",
        "top_k": 5,
        "expected_strategy": SearchStrategy.SEMANTIC,
    },
    # --- KEYWORD queries (7-11) ---
    {
        "label": "kw_07_rag_and_llm",
        "raw_query": "RAG AND LLM AND retrieval",
        "top_k": 10,
        "expected_strategy": SearchStrategy.KEYWORD,
    },
    {
        "label": "kw_08_dense_or_sparse",
        "raw_query": "dense OR sparse retrieval ranking",
        "top_k": 10,
        "expected_strategy": SearchStrategy.KEYWORD,
    },
    {
        "label": "kw_09_not_openai",
        "raw_query": "embedding models NOT openai benchmark",
        "top_k": 5,
        "expected_strategy": SearchStrategy.KEYWORD,
    },
    {
        "label": "kw_10_quoted_phrase",
        "raw_query": '"vector database" comparison performance',
        "top_k": 5,
        "expected_strategy": SearchStrategy.KEYWORD,
    },
    {
        "label": "kw_11_wildcard",
        "raw_query": "retriev* augment* generation pipeline",
        "top_k": 5,
        "expected_strategy": SearchStrategy.KEYWORD,
    },
    # --- HYBRID queries with filters (12-17) ---
    {
        "label": "hyb_12_author_filter",
        "raw_query": "retrieval augmented generation author:Lewis",
        "top_k": 10,
        "expected_strategy": SearchStrategy.HYBRID,
    },
    {
        "label": "hyb_13_lang_filter_fr",
        "raw_query": "modèles langage génération lang:fr",
        "top_k": 10,
        "expected_strategy": SearchStrategy.HYBRID,
    },
    {
        "label": "hyb_14_type_filter_arxiv",
        "raw_query": "dense retrieval passage encoding type:arxiv",
        "top_k": 10,
        "expected_strategy": SearchStrategy.HYBRID,
    },
    {
        "label": "hyb_15_date_range",
        "raw_query": "large language model advances from:2024-01-01 to:2025-12-31",
        "top_k": 10,
        "expected_strategy": SearchStrategy.HYBRID,
    },
    {
        "label": "hyb_16_author_and_date",
        "raw_query": "embedding fine-tuning author:Reimers from:2023-01-01",
        "top_k": 5,
        "expected_strategy": SearchStrategy.HYBRID,
    },
    {
        "label": "hyb_17_lang_de_filter",
        "raw_query": "Sprachmodelle Wissensrepräsentation lang:de",
        "top_k": 5,
        "expected_strategy": SearchStrategy.HYBRID,
    },
    # --- Combined / edge cases (18-20) ---
    {
        "label": "hyb_18_keyword_and_type_filter",
        "raw_query": "RAG AND citations grounding type:news",
        "top_k": 5,
        "expected_strategy": SearchStrategy.HYBRID,
    },
    {
        "label": "hyb_19_all_filters",
        "raw_query": (
            "retrieval generation author:Lewis lang:en "
            "type:arxiv from:2023-01-01 to:2025-12-31"
        ),
        "top_k": 10,
        "expected_strategy": SearchStrategy.SEMANTIC,
    },
    {
        "label": "hyb_20_multi_filter_keyword",
        "raw_query": "RAG OR retrieval author:García lang:es type:research",
        "top_k": 5,
        "expected_strategy": SearchStrategy.HYBRID,
    },
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(tz=UTC).isoformat()


def _unit_normalise(vec: np.ndarray) -> tuple[float, ...]:
    """Return *vec* normalised to unit length, or a zero-safe fallback."""
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        result = np.zeros_like(vec)
        result[0] = 1.0
        return tuple(float(v) for v in result)
    return tuple(float(v) for v in vec / norm)


def _seed_embedding(seed: int) -> tuple[float, ...]:
    """Return a deterministic unit-normalised *_EMBEDDING_DIM*-d vector."""
    rng = np.random.default_rng(seed)
    raw = rng.random(_EMBEDDING_DIM, dtype=np.float64)
    return _unit_normalise(raw)


def _query_embedding(raw_query: str) -> tuple[float, ...]:
    """Return a deterministic embedding seeded by a hash of *raw_query*."""
    digest = hashlib.sha256(raw_query.encode()).digest()
    seed = int.from_bytes(digest[:8], "big") % (2**31)
    rng = np.random.default_rng(seed)
    raw = rng.random(_EMBEDDING_DIM, dtype=np.float64)
    return _unit_normalise(raw)


def _month_offset(start: str, months: int) -> str:
    """Add *months* months to an ISO-8601 *start* date string."""
    year, month, day = (int(p) for p in start.split("-"))
    month += months
    year += (month - 1) // 12
    month = ((month - 1) % 12) + 1
    return f"{year:04d}-{month:02d}-{day:02d}"


# ---------------------------------------------------------------------------
# Seed dataset factory
# ---------------------------------------------------------------------------


def _seed_chunks() -> list[EmbeddedChunk]:
    """Build and return exactly 50 deterministic :class:`EmbeddedChunk` objects."""
    chunks: list[EmbeddedChunk] = []
    global_index = 0

    for spec in _SEED_SPECS:
        source_prefix: str = spec["source_prefix"]  # type: ignore[assignment]
        titles: list[str] = spec["titles"]  # type: ignore[assignment]
        authors_pool: list[tuple[str, ...]] = spec["authors_pool"]  # type: ignore[assignment]
        texts: list[str] = spec["texts"]  # type: ignore[assignment]
        date_start: str = spec["date_start"]  # type: ignore[assignment]
        date_step: int = spec["date_step_months"]  # type: ignore[assignment]

        # Language: either a single value or per-chunk list
        if "language" in spec:
            languages = [spec["language"]] * 10
        else:
            languages = spec["language_per_chunk"]  # type: ignore[assignment]

        for i in range(10):
            url = f"https://{source_prefix}.example.com/doc-{global_index:03d}"
            chunk_id = hashlib.sha256(f"{url}:0".encode()).hexdigest()
            published_date = _month_offset(date_start, i * date_step)

            chunks.append(
                EmbeddedChunk(
                    chunk_id=chunk_id,
                    source_id=f"{source_prefix}-{i:03d}",
                    url=url,
                    chunk_index=0,
                    text=texts[i],
                    token_count=len(texts[i].split()),
                    title=titles[i],
                    authors=authors_pool[i],
                    published_date=published_date,
                    language=str(languages[i]),
                    embedding=_seed_embedding(global_index),
                    embedding_dim=_EMBEDDING_DIM,
                    model_name=_MODEL_NAME,
                    embedded_at=_FIXED_AT,
                )
            )
            global_index += 1

    return chunks


# ---------------------------------------------------------------------------
# Deterministic embedder
# ---------------------------------------------------------------------------


class _DeterministicEmbedder:
    """Embeds any chunk by seeding numpy RNG with a hash of the chunk text.

    Used as the :class:`~harvester.embedders.EmbedderProtocol` implementation
    during assessment so no real model or network call is required.
    """

    def embed(self, chunks: Iterator[ChunkedDocument]) -> Iterator[EmbeddedChunk]:
        """Yield an :class:`EmbeddedChunk` for every input *chunk*."""
        for chunk in chunks:
            embedding = _query_embedding(chunk.text)
            yield EmbeddedChunk(
                chunk_id=chunk.chunk_id,
                source_id=chunk.source_id,
                url=chunk.url,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                token_count=chunk.token_count,
                title=chunk.title,
                authors=chunk.authors,
                published_date=chunk.published_date,
                language=chunk.language,
                embedding=embedding,
                embedding_dim=_EMBEDDING_DIM,
                model_name=_MODEL_NAME,
                embedded_at=_FIXED_AT,
            )


# ---------------------------------------------------------------------------
# Per-query metrics
# ---------------------------------------------------------------------------


def _query_metrics(
    label: str,
    raw_query: str,
    top_k: int,
    expected_strategy: SearchStrategy,
    orchestrator: RetrievalOrchestrator,
    generator: GenerationSimulator,
    embedder: _DeterministicEmbedder,
) -> dict[str, object]:
    """Run one query through the full pipeline and return a metrics dict."""
    retrieval = orchestrator.search(raw_query, embedder, top_k=top_k)  # type: ignore[arg-type]
    generation = generator.generate(retrieval)

    results_returned = len(retrieval.results)
    top1_score = retrieval.results[0].score if retrieval.results else 0.0
    citation_count = len(generation.citations)
    mean_segment_len = (
        sum(c.segment_end - c.segment_start for c in generation.citations)
        / citation_count
        if citation_count
        else 0.0
    )
    strategy_match = str(retrieval.strategy_used) == str(expected_strategy)

    return {
        "label": label,
        "raw_query": raw_query,
        "top_k": top_k,
        "expected_strategy": str(expected_strategy),
        "actual_strategy": str(retrieval.strategy_used),
        "strategy_match": strategy_match,
        "filters_applied": retrieval.filters_applied,
        "results_returned": results_returned,
        "top1_score": round(top1_score, 6),
        "total_candidates": retrieval.total_candidates,
        "token_usage": {
            "prompt_tokens": generation.token_usage.prompt_tokens,
            "completion_tokens": generation.token_usage.completion_tokens,
            "total_tokens": generation.token_usage.total_tokens,
        },
        "citation_count": citation_count,
        "mean_segment_length": round(mean_segment_len, 2),
        "retrieval_strategy": generation.retrieval_strategy,
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def run_assessment(output_path: Path = Path("blueprint.json")) -> dict[str, object]:
    """Run the full MiroFish pipeline assessment and write *blueprint.json*.

    Parameters
    ----------
    output_path:
        Destination for the JSON output.  Defaults to ``blueprint.json`` in
        the current working directory.

    Returns
    -------
    dict[str, object]
        The complete blueprint specification (same content as the file).
    """
    generated_at = _now_iso()

    # --- Build and ingest seed dataset ---
    store = VectorStoreSimulator()
    seed = _seed_chunks()
    ingest_result = store.ingest(iter(seed))

    # --- Instantiate pipeline components ---
    analyzer = QueryAnalyzer()
    orchestrator = RetrievalOrchestrator(
        analyzer,
        store,
        semantic_weight=0.7,
        keyword_weight=0.3,
    )
    generator = GenerationSimulator(max_tokens=256, model_name="gpt-3.5-turbo")
    embedder = _DeterministicEmbedder()

    # --- Run query matrix ---
    query_results: list[dict[str, object]] = []
    for q in _QUERY_MATRIX:
        metrics = _query_metrics(
            label=str(q["label"]),
            raw_query=str(q["raw_query"]),
            top_k=int(q["top_k"]),  # type: ignore[arg-type]
            expected_strategy=q["expected_strategy"],  # type: ignore[arg-type]
            orchestrator=orchestrator,
            generator=generator,
            embedder=embedder,
        )
        query_results.append(metrics)

    # --- Aggregate metrics ---
    total_queries = len(query_results)
    strategy_dist: dict[str, int] = {}
    total_tokens = 0
    total_prompt = 0
    total_completion = 0
    total_results = 0
    total_citations = 0
    filters_applied_count = 0
    strategy_matches = 0
    zero_results_count = 0

    for qr in query_results:
        strat = str(qr["actual_strategy"])
        strategy_dist[strat] = strategy_dist.get(strat, 0) + 1
        tu: dict[str, int] = qr["token_usage"]  # type: ignore[assignment]
        total_tokens += tu["total_tokens"]
        total_prompt += tu["prompt_tokens"]
        total_completion += tu["completion_tokens"]
        total_results += int(qr["results_returned"])  # type: ignore[arg-type]
        total_citations += int(qr["citation_count"])  # type: ignore[arg-type]
        if qr["filters_applied"]:
            filters_applied_count += 1
        if qr["strategy_match"]:
            strategy_matches += 1
        if int(qr["results_returned"]) == 0:  # type: ignore[arg-type]
            zero_results_count += 1

    # --- Dataset summary ---
    lang_dist: dict[str, int] = {}
    source_groups: dict[str, int] = {}
    dates: list[str] = []
    for chunk in seed:
        lang = chunk.language or "unknown"
        lang_dist[lang] = lang_dist.get(lang, 0) + 1
        grp = chunk.source_id.split("-")[0]
        source_groups[grp] = source_groups.get(grp, 0) + 1
        if chunk.published_date:
            dates.append(chunk.published_date)

    blueprint: dict[str, object] = {
        "schema_version": "1.0",
        "generated_at": generated_at,
        "pipeline": {
            "vector_store": {
                "records_ingested": ingest_result.records_ingested,
                "records_skipped": ingest_result.records_skipped,
                "embedding_dim": _EMBEDDING_DIM,
            },
            "orchestrator": {
                "semantic_weight": 0.7,
                "keyword_weight": 0.3,
                "overfetch_factor": 20,
            },
            "generator": {
                "max_tokens": 256,
                "model_name": "gpt-3.5-turbo",
                "template": "default",
            },
        },
        "dataset": {
            "total_chunks": len(seed),
            "source_groups": source_groups,
            "languages": lang_dist,
            "date_range": {
                "earliest": min(dates) if dates else None,
                "latest": max(dates) if dates else None,
            },
        },
        "query_results": query_results,
        "aggregate_metrics": {
            "total_queries": total_queries,
            "strategy_distribution": strategy_dist,
            "strategy_accuracy": round(strategy_matches / total_queries, 4),
            "total_tokens": total_tokens,
            "mean_prompt_tokens": round(total_prompt / total_queries, 2),
            "mean_completion_tokens": round(total_completion / total_queries, 2),
            "mean_results_returned": round(total_results / total_queries, 2),
            "mean_citations_per_query": round(total_citations / total_queries, 2),
            "filters_applied_count": filters_applied_count,
            "queries_with_zero_results": zero_results_count,
        },
        "architecture_spec": {
            "retrieval_pattern": "RAG",
            "chunking_strategy": "SemanticChunker(512 tokens, 64 overlap)",
            "embedding_model": f"stub-minilm-{_EMBEDDING_DIM}d (query-hash seeded)",
            "search_strategies": ["SEMANTIC", "KEYWORD", "HYBRID"],
            "normalisation": "min-max per dimension in hybrid mode",
            "metadata_filtering": "post-search over-fetch (factor=20)",
            "generation": "template-fill with tiktoken cl100k_base accounting",
            "citation_tracking": "character-offset mapping",
        },
    }

    output_path.write_text(json.dumps(blueprint, indent=2, default=str))
    return blueprint


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("blueprint.json")
    result = run_assessment(_out)
    agg = result["aggregate_metrics"]
    print(f"Assessment complete → {_out}")
    print(f"  Queries : {agg['total_queries']}")
    print(f"  Tokens  : {agg['total_tokens']}")
    print(f"  Accuracy: {agg['strategy_accuracy']}")
