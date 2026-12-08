# AI Research Agent

An autonomous research assistant built with **LangChain**, **Groq**, **Tavily**, and **ChromaDB**.

Give it a topic. It generates a structured research plan, searches the web for answers, retrieves relevant passages from your own indexed documents, and returns everything as one combined result.

```
Topic
  ↓
Planner (LLM) ──→ structured plan: topic, questions, keywords, source types
  ↓
Web search ────→ Tavily results for each research question
  ↓
Vector store ──→ semantically similar chunks from your indexed files
  ↓
Combined research output
```

---

## Features

- **Structured planning** — the LLM returns a validated Pydantic schema (`ResearchPlanner`), not free text
- **Multi-question web search** — searches the web for the top 3 research questions and aggregates every hit
- **Local RAG** — index your own PDFs and text files into ChromaDB and retrieve by semantic similarity
- **Pluggable** — every module is a small function in its own package
- **Tested** — `test_pipeline.py` runs 23 end-to-end checks across the whole pipeline

---

## Project structure

```
ai-research-agent/
├── app/
│   ├── main.py                     # CLI entry point
│   ├── llm/
│   │   └── model.py                # Groq LLM factory
│   ├── prompts/
│   │   └── research_prompts.py     # Planner prompt template
│   ├── agents/
│   │   └── planner.py              # ResearchPlanner schema + plan generation
│   ├── tools/
│   │   └── web_search.py           # Tavily search wrapper
│   ├── ingestion/
│   │   └── document_loader.py      # PDF / TXT loading
│   ├── retrieval/
│   │   └── retriever.py            # Chunking, embedding, ChromaDB retrieval
│   └── orchestration/
│       └── workflow.py             # Ties all the steps together
├── test_pipeline.py                # End-to-end test suite
├── requirements.txt
├── .env.example
└── README.md
```

| Module | Responsibility |
|---|---|
| `app/llm/model.py` | Builds a `ChatGroq` client from `Groq_key` |
| `app/prompts/research_prompts.py` | System + human prompt for the planner |
| `app/agents/planner.py` | Defines `ResearchPlanner` (Pydantic) and calls the LLM with `json_schema` structured output |
| `app/tools/web_search.py` | Wraps `TavilySearchResults`, raises on error responses |
| `app/ingestion/document_loader.py` | Loads `.pdf` (per page) and `.txt` files into `{content, source, page}` dicts |
| `app/retrieval/retriever.py` | Splits text, embeds with `all-MiniLM-L6-v2`, reads/writes ChromaDB |
| `app/orchestration/workflow.py` | `run_research_workflow()` — plan → search → retrieve → return |

---

## Requirements

- **Python 3.12+**
- A **Groq** API key — https://console.groq.com/keys
- A **Tavily** API key — https://app.tavily.com/home

---

## Setup

**1. Clone**

```bash
git clone https://github.com/chaitu25127/ai-research-agent.git
cd ai-research-agent
```

**2. Create a virtual environment** (recommended)

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

> The first run downloads the `all-MiniLM-L6-v2` embedding model (~90 MB) from Hugging Face. This is automatic and one-time.

**4. Configure environment variables**

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

```ini
Groq_key=your_groq_api_key
Tavily_key=your_tavily_api_key
APP_ENV=development
```

> The variable names are **case-sensitive** and must match exactly (`Groq_key`, `Tavily_key`).

---

## Usage

Run from the **project root** — the `app` package is resolved relative to your current directory.

```bash
python -m app.main
```

You'll be prompted for a topic:

```
Enter the research topic: What is LangGraph
```

Output:

```
RESEARCH PLAN
{
  "topic": "LangGraph",
  "research_questions": [...],
  "keywords": [...],
  "expected_sources": [...]
}

Searching: ...
EXISTING KNOWLEDGE
<passages from your indexed documents>

Research completed. Here are the results:
Research questions: 5
Search results: 15
Retrieved documents: 4
```

**Important:** use `python -m app.main` — **not** `python app/main.py` (that fails with `ModuleNotFoundError: No module named 'app'`) and **not** `app.main.py` (`-m` takes a module name, without the extension).

### Recommended invocation on Windows

```bash
python -W ignore -m app.main
```

`-W ignore` suppresses a deprecation warning emitted by the Tavily integration. If search results contain non-ASCII characters, also set:

```bash
set PYTHONIOENCODING=utf-8
```

---

## Indexing your own documents

Retrieval only returns results for documents you have indexed. The `chroma_db/` directory is **not** committed, so on a fresh clone it is empty.

```python
from app.retrieval.retriever import index_documents, retrieve_documents

# Index a PDF or .txt file into ./chroma_db
chunks = index_documents("papers/my_paper.pdf")
print(f"Indexed {chunks} chunks")

# Query it
for doc in retrieve_documents("what is this paper about", k=4):
    print(doc.page_content)
    print(doc.metadata)   # {'source': ..., 'page': ...}
```

Supported formats: **`.pdf`** (one document per page) and **`.txt`**. Anything else raises `ValueError`.

---

## Configuration

| Setting | Location | Default |
|---|---|---|
| LLM model | `app/llm/model.py` | `openai/gpt-oss-20b` |
| Temperature | `app/llm/model.py` | `0.2` |
| Embedding model | `app/retrieval/retriever.py` | `sentence-transformers/all-MiniLM-L6-v2` |
| Chunk size / overlap | `app/retrieval/retriever.py` | `1000` / `200` |
| Vector store path | `app/retrieval/retriever.py` | `./chroma_db` |
| Collection name | `app/retrieval/retriever.py` | `research_documents` |
| Questions searched | `app/orchestration/workflow.py` | top `3` |

To use a different Groq model, change `model` in `app/llm/model.py` to any ID available to your account. Check what you have access to:

```python
import os
from groq import Groq
for m in Groq(api_key=os.getenv("Groq_key")).models.list().data:
    print(m.id)
```

---

## Testing

```bash
python test_pipeline.py
```

Runs 23 checks covering:

1. LLM connectivity
2. Vector store contents
3. Document ingestion
4. Planner structured output (all 4 schema fields)
5. Tavily search (list shape, `url`, `content`)
6. Indexing + retrieval on a temporary Chroma directory
7. The full workflow, including that search results aggregate **all** questions

Tests write to a temporary directory and never modify your real `./chroma_db`.

---

## Troubleshooting

| Error | Cause / fix |
|---|---|
| `ModuleNotFoundError: No module named 'app'` | You ran `python app/main.py` or are in the wrong directory. Use `python -m app.main` from the project root. |
| `ValueError: Groq API key not found` | `Groq_key` missing from `.env`, or the file isn't in the project root. |
| `ValueError: Tavily API key not found` | `Tavily_key` missing from `.env`. |
| `404 model_not_found` | The model ID isn't available to your key. Run the model-list snippet above. |
| `401 Unauthorized` from `api.tavily.com` | Invalid or expired Tavily key. |
| `UnicodeEncodeError` when printing | Set `PYTHONIOENCODING=utf-8`. |
| Retrieval returns nothing | You haven't indexed any documents yet — see [Indexing your own documents](#indexing-your-own-documents). |
| `Tool call validation failed` | Groq's tool-calling mode is unreliable with some models; this project uses `method="json_schema"` which avoids it. |

---

## Security

`.env` is gitignored and must never be committed. Only `.env.example` (with empty values) is tracked. If you ever expose a key, revoke it in the Groq / Tavily dashboards and issue a new one.

---

## Tech stack

| | |
|---|---|
| LLM | [Groq](https://groq.com) via `langchain-groq` |
| Orchestration | `langchain-core` pipelines |
| Web search | [Tavily](https://tavily.com) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector store | [ChromaDB](https://www.trychroma.com) |
| Schema validation | Pydantic |
