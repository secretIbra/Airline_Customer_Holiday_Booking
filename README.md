# Airline Graph-RAG Assistant

An end-to-end **Retrieval-Augmented Generation (RAG)** system that answers natural-language questions about airline operations — delays, routes, passenger satisfaction, food quality, and fleet performance — by combining a **Neo4j knowledge graph**, **semantic search**, and **multi-model LLM generation**.

Built as a capstone-style ML/NLP project demonstrating production-minded AI engineering: modular pipelines, hybrid retrieval, model evaluation, and a polished Streamlit UI.

---

## Why This Project Matters

Airlines sit on rich, relational data (flights, routes, journeys, satisfaction scores), but most of it is locked behind SQL/Cypher and hard to query in plain English. This project shows how to:

1. **Model domain data as a knowledge graph** for precise structured retrieval
2. **Augment graph queries with vector search** for semantic flexibility
3. **Route queries intelligently** via intent classification and entity extraction
4. **Generate grounded answers** with LLMs using retrieved context only
5. **Evaluate and compare** embedding models and LLMs systematically

---

## Architecture

```mermaid
flowchart TD
    A[User Question] --> B[Intent Classifier]
    B --> C[Entity Extractor]
    C --> D{Retrieval Mode}
    D --> E[Baseline Retriever<br/>Cypher Queries]
    D --> F[Semantic Search<br/>FAISS + Embeddings]
    D --> G[Hybrid Retriever]
    E --> H[Neo4j Knowledge Graph]
    F --> H
    G --> E
    G --> F
    E --> I[Context Builder]
    F --> I
    G --> I
    I --> J[OpenRouter LLM]
    J --> K[Natural Language Answer]
```

### Pipeline Stages

| Stage | What it does | Implementation |
|-------|--------------|----------------|
| **Intent classification** | Maps questions to 10 query types | Rule-based keyword classifier |
| **Entity extraction** | Pulls airports, classes, thresholds, flight numbers | Regex / pattern matching |
| **Structured retrieval** | Runs parameterized Cypher against the graph | 10 intent-specific query templates |
| **Semantic retrieval** | Finds similar flights/routes/journeys | Sentence Transformers + cosine similarity |
| **Hybrid fusion** | Combines exact graph hits with semantic matches | Intent-aware routing |
| **Answer generation** | Produces concise, grounded responses | OpenRouter (GPT, Gemini, Llama) |
| **UI** | Interactive demo with full transparency | Streamlit |

---

## Key Features

- **8,000+ node knowledge graph** — Flights, Routes, Airports, Journeys, Passengers, and relationships (`FLIES`, `SERVES`, `ORIGINATES`, etc.)
- **10 intent types** — delay analysis, route analysis, food quality, satisfaction, fleet, and more
- **5 retrieval modes** — Baseline-only, semantic-only (MiniLM / MPNet), and hybrid combinations
- **2 embedding models compared** — `all-MiniLM-L6-v2` (384-d) vs `all-mpnet-base-v2` (768-d)
- **Multi-LLM support** — swap models at runtime via OpenRouter
- **Transparent UI** — exposes Cypher queries, retrieved context, and reasoning steps
- **Evaluation artifacts** — LLM comparison scripts and benchmark reports included

---

## Tech Stack

| Layer | Technologies |
|-------|-------------|
| **Graph DB** | Neo4j Aura, Cypher |
| **Embeddings** | Sentence Transformers, FAISS |
| **LLM API** | OpenRouter (GPT-4.1 Nano, Gemini Flash, Llama 3.1) |
| **Backend** | Python 3.10+ |
| **Frontend** | Streamlit |
| **Data** | Pandas |

---

## Skills Demonstrated

- Knowledge graph design and Cypher query engineering
- RAG pipeline architecture (retrieve → augment → generate)
- Hybrid search (structured + vector retrieval)
- NLP: intent classification, entity extraction, embeddings
- LLM integration, prompt design, and multi-model evaluation
- Modular Python architecture with clear separation of concerns
- Interactive demo development with Streamlit

---

## Project Structure

```
airline_rag_project/
├── src/
│   ├── intent_classifier.py    # 10-type query intent detection
│   ├── entity_extractor.py     # Airport, class, threshold extraction
│   ├── cypher_queries.py       # Parameterized Cypher templates
│   ├── kg_connector.py         # Neo4j connection layer
│   ├── baseline_retriever.py   # Structured-only retrieval pipeline
│   ├── semantic_search.py      # Embedding-based similarity search
│   ├── hybrid_retriever.py     # Combined graph + vector retrieval
│   ├── openrouter_llm.py       # LLM generation via OpenRouter
│   ├── embedding_generator.py  # Batch embedding creation for graph nodes
│   └── streamlit_app.py        # Full interactive web UI
├── demo_part1.py                 # Baseline retriever CLI demo
├── demo_part2.py                 # Hybrid retrieval CLI demo
├── demo_part3.py                 # Full RAG pipeline CLI demo
├── compare_llm_models.py         # LLM benchmark runner
├── generate_embeddings.py        # One-time embedding generation script
├── requirements.txt
├── ARCHITECTURE.md               # Detailed system design notes
└── REQUIREMENTS_MAPPING.md       # Milestone requirements traceability
```

---

## Quick Start

### Prerequisites

- Python 3.10+
- A [Neo4j Aura](https://neo4j.com/cloud/aura/) instance (or self-hosted Neo4j) with the airline graph loaded
- An [OpenRouter API key](https://openrouter.ai/keys) for LLM generation

### Installation

```bash
git clone https://github.com/secretIbra/Airline_Customer_Holiday_Booking.git
cd Airline_Customer_Holiday_Booking

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### Configuration

Copy the example env file and fill in your credentials:

```bash
cp .env.example .env
```

```env
NEO4J_URI=neo4j+s://your-instance.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your-password
OPENROUTER_API_KEY=sk-or-v1-your-key
```

### Run the App

```bash
streamlit run src/streamlit_app.py
```

Or try the CLI demos:

```bash
python demo_part1.py   # Baseline Cypher retrieval
python demo_part2.py   # Hybrid retrieval
python demo_part3.py   # Full RAG with LLM answers
```

---

## Example Queries

Try these in the Streamlit app or CLI demos:

| Question | Intent | Retrieval |
|----------|--------|-----------|
| *Which flights from ORD have the most delays?* | delay_analysis | Hybrid |
| *Show satisfaction scores for routes to LAX* | satisfaction_analysis | Baseline |
| *What is food quality like in Economy class?* | food_analysis | Hybrid |
| *Find comfortable long-haul routes* | route_analysis | Semantic |
| *Which aircraft perform best on short haul?* | fleet_analysis | Baseline |

---

## Retrieval Modes Explained

| Mode | Structured (Cypher) | Semantic (Embeddings) | Best for |
|------|:-------------------:|:---------------------:|----------|
| Baseline + MPNet | ✓ | ✓ (768-d) | Highest-quality hybrid |
| Baseline + MiniLM | ✓ | ✓ (384-d) | Fast hybrid |
| Baseline Only | ✓ | | Exact filters, aggregations |
| MPNet Only | | ✓ (768-d) | Exploratory / fuzzy queries |
| MiniLM Only | | ✓ (384-d) | Lightweight semantic search |

---

## Evaluation & Benchmarks

The repo includes scripts to compare LLM and embedding performance:

```bash
python compare_llm_models.py          # Benchmark multiple LLMs on sample queries
python compare_openrouter_models.py   # OpenRouter-specific comparison
python compare_models.py              # Embedding model comparison
```

Generated reports (`llm_comparison_*.pdf`, `llm_comparison_*.csv`) document latency, answer quality, and retrieval accuracy across configurations.

---

## Design Decisions

**Why a knowledge graph?** Airline data is inherently relational — flights connect to routes, journeys link passengers to satisfaction scores. Neo4j makes multi-hop queries natural and fast.

**Why hybrid retrieval?** Pure Cypher misses paraphrased questions ("comfortable flights" → low delays). Pure semantic search misses precise filters ("delays > 30 min from ORD"). Hybrid gives both.

**Why rule-based intent classification?** With only 10 well-defined intents and keyword-rich domain language, a lightweight classifier is fast, deterministic, and easy to debug — no training data required.

---

## Documentation

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — component-level design and data flow
- [`REQUIREMENTS_MAPPING.md`](REQUIREMENTS_MAPPING.md) — milestone requirements and test guide

---

## Author

**Ibrahim** — ML / NLP / Data Engineering

If you're reviewing this for a role, the best place to start is `src/streamlit_app.py` (end-to-end UX) and `src/hybrid_retriever.py` (core retrieval logic).

---

## License

MIT — free to use for learning and portfolio review.
