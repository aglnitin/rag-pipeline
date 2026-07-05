# RAG Pipeline — SupportDesk AI

A retrieval-augmented generation (RAG) assistant that answers technical support
questions using historical support ticket data. It combines hybrid
(vector + keyword) retrieval over a Chroma vector store with an LLM answer
chain that is explicitly grounded to avoid hallucination, and supports
multi-turn conversations with query condensation.

## How it works

1. **Ingest** — support tickets (`data/tickets.json`) are loaded, formatted
   into text documents, and split into chunks.
2. **Index** — chunks are embedded (OpenAI embeddings) and stored in a
   persistent Chroma vector store (`storage/chroma/`). A BM25 keyword index
   is built in memory over the same chunks.
3. **Retrieve** — queries are answered using an `EnsembleRetriever` that
   fuses dense vector search and sparse BM25 keyword search via reciprocal
   rank fusion. This covers both exact-term lookups (ticket IDs, error
   strings) and paraphrased/conceptual questions.
4. **Answer** — retrieved chunks are passed to an LLM (OpenAI chat model)
   through a strict grounding prompt: answer only from context, cite ticket
   IDs, and admit when the ticket history doesn't have an answer.
5. **Converse** — for multi-turn sessions, follow-up questions are first
   condensed into standalone questions using chat history, and a relevance
   score gate short-circuits to a fallback message when no ticket is
   actually relevant (instead of forcing the LLM to answer from weak
   context).

## Code structure

```
rag_pipeline/
├── __init__.py       Exposes RagPipeline as the package's public API
├── __main__.py        Entry point for `python -m rag_pipeline`
├── cli.py             Argument parsing + interactive/single-query/smoke-test modes
├── config.py          Settings dataclass, all values loaded from environment/.env
├── ingest.py           Load tickets → Document objects → chunks → Chroma vector store
├── llm.py              Builds the ChatOpenAI client (validates OPENAI_API_KEY)
├── retrieval.py       Builds the hybrid (vector + BM25) EnsembleRetriever
├── prompts.py          All prompt templates and the anti-hallucination grounding rules
├── chain.py            LCEL chains: single-shot QA chain + ConversationalRagChain
└── pipeline.py         RagPipeline: wires config → ingest → retrieval → llm → chain

data/
└── tickets.json        Sample support ticket dataset (ticket_id, title,
                         description, resolution, category, priority, dates)

storage/
└── chroma/              Persisted Chroma vector store (created on first run)

tests/                   (currently empty — add tests here)
requirements.txt
.env.example             Template for required/optional environment variables
```

### Key modules explained

- **`config.py`** — Central `Settings` dataclass. Every tunable (models,
  chunk size, retriever weights, relevance threshold, paths) is read from
  environment variables with sensible defaults, so nothing is hardcoded
  elsewhere in the codebase.
- **`ingest.py`** — Formats each ticket into a single text block (ID, title,
  category, priority, dates, description, resolution) before chunking, so
  the LLM always sees structured, self-contained context per ticket. The
  vector store is only (re)built when empty or when `rebuild=True` is
  passed, so repeated runs reuse the persisted index.
- **`retrieval.py`** — Uses `EnsembleRetriever` (vector + BM25) rather than
  a hierarchical/summary index, since ticket text is short, flat, and
  self-contained.
- **`chain.py`** — `ConversationalRagChain.ask()` is the main multi-turn
  entry point: it condenses the question with history, checks the top
  similarity/relevance score against `MIN_RELEVANCE_SCORE`, and either
  returns a canned fallback message or runs the full retrieval + answer
  chain, appending to the running chat history.
- **`prompts.py`** — Isolates all grounding/anti-hallucination rules in one
  place (`GROUNDING_RULES`), reused by both the single-shot QA prompt and
  the conversational prompt.

## Requirements

- Python 3.10+
- An OpenAI API key (used for embeddings and chat completions)

## Setup

1. **Create and activate a virtual environment**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**

   ```bash
   cp .env.example .env
   ```

   Then edit `.env` and set at least:

   ```
   OPENAI_API_KEY=sk-...
   ```

   All other variables in `.env.example` are optional overrides (models,
   chunk size, retriever weights, relevance threshold, storage paths) — see
   the table below.

## Running

The package can be run as a module (`python -m rag_pipeline`) in three modes:

- **Interactive chat** (default) — multi-turn conversation in the terminal:

  ```bash
  python -m rag_pipeline
  ```

  Type your question at the `You:` prompt; type `quit`, `exit`, or `q` to
  leave.

- **Single query** — ask one question and exit:

  ```bash
  python -m rag_pipeline --query "How do I fix authentication failures after a password reset?"
  ```

- **Smoke test** — runs a fixed set of built-in queries (including an
  intentionally out-of-scope one) to sanity-check retrieval and grounding:

  ```bash
  python -m rag_pipeline --test
  ```

On first run, the vector store is built from `data/tickets.json` and
persisted to `storage/chroma/`; subsequent runs reuse that index unless it's
empty.

## Configuration reference

All settings are read from the environment (or a `.env` file) in
`rag_pipeline/config.py`:

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | *(required)* | OpenAI API key for embeddings and chat |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | Chat model used for answers |
| `LLM_TEMPERATURE` | `0` | Chat model temperature |
| `LLM_TIMEOUT` | `60` | Request timeout (seconds) |
| `LLM_MAX_RETRIES` | `3` | Max retries for LLM requests |
| `TICKETS_PATH` | `data/tickets.json` | Path to ticket dataset |
| `CHROMA_PERSIST_DIR` | `storage/chroma` | Chroma persistence directory |
| `CHROMA_COLLECTION` | `support_tickets` | Chroma collection name |
| `CHUNK_SIZE` | `800` | Max characters per chunk |
| `CHUNK_OVERLAP` | `100` | Character overlap between chunks |
| `RETRIEVER_K` | `3` | Number of documents retrieved |
| `HYBRID_VECTOR_WEIGHT` | `0.6` | Weight of vector retriever in ensemble |
| `HYBRID_KEYWORD_WEIGHT` | `0.4` | Weight of BM25 retriever in ensemble |
| `MIN_RELEVANCE_SCORE` | `0.5` | Minimum similarity score to attempt an answer (below this, returns a fallback message) |

## Data

`data/tickets.json` contains sample support tickets, each with:
`ticket_id`, `title`, `description`, `resolution`, `category`, `priority`,
`created_date`, `resolved_date`. To use your own data, replace this file (or
point `TICKETS_PATH` at another file) with the same schema, then delete
`storage/chroma/` (or set `rebuild=True` when calling
`load_or_build_vector_store`) so the index is rebuilt from the new data.

## Notes

- The Chroma vector store under `storage/chroma/` is generated data, not
  source — safe to delete to force a full rebuild from `data/tickets.json`.
- There is no test suite yet (`tests/` is a placeholder).
