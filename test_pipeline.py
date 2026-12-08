from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

# Work on a copy so the real ./chroma_db is never mutated by a test run.
SAMPLE_CHROMA_DIR = Path(tempfile.mkdtemp(prefix="chroma_test_"))

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str) -> None:
    RESULTS.append((name, True, ""))


def check_that(name: str, condition: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(condition), detail))


def run() -> int:
    sys.path.insert(0, str(REPO_ROOT))
    os.chdir(REPO_ROOT)

    print("=" * 70)
    print("AI RESEARCH AGENT - END TO END TEST")
    print("=" * 70)

    # ---------------------------------------------------------------- LLM
    print("\n[1] LLM connection")
    from app.llm.model import get_llm

    llm = get_llm()
    print(f"    model: {llm.model_name}")
    reply = llm.invoke("Reply with exactly: pong").content.strip().lower()
    check_that("llm responds", "pong" in reply, f"reply={reply!r}")

    # ------------------------------------------------------------- SQLite
    print("\n[2] Existing vector store contents")
    db_path = REPO_ROOT / "chroma_db" / "chroma.sqlite3"
    if db_path.exists():
        con = sqlite3.connect(db_path)
        names = [r[0] for r in con.execute("SELECT name FROM collections")]
        rows = con.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
        con.close()
        print(f"    collections: {names}")
        print(f"    embedded chunks: {rows}")
        check_that("vector store has data", rows > 0, f"{rows} rows")

    # ------------------------------------------------------------ INGEST
    print("\n[3] Document ingestion")
    from app.ingestion.document_loader import load_document

    sample = REPO_ROOT / "test_sample.txt"
    sample.write_text(
        "LangGraph is a framework for stateful multi-actor LLM applications. "
        "It models agents as nodes in a graph with shared state. " * 30,
        encoding="utf-8",
    )
    docs = load_document(str(sample))
    print(f"    pages loaded: {len(docs)}")
    check_that("loads .txt", len(docs) == 1 and bool(docs[0]["content"]))
    check_that("keeps source metadata", docs[0]["source"].endswith("test_sample.txt"))

    # -------------------------------------------------------- PLANNER
    print("\n[4] Research planner (structured output)")
    from app.agents.planner import ResearchPlanner, create_research_plan

    plan = create_research_plan("retrieval augmented generation")
    print(f"    topic: {plan.topic}")
    print(f"    questions: {len(plan.research_questions)}")
    print(f"    keywords: {len(plan.keywords)}")
    print(f"    sources: {len(plan.expected_sources)}")
    check_that("returns ResearchPlanner", isinstance(plan, ResearchPlanner))
    check_that("topic populated", bool(plan.topic.strip()))
    check_that("questions populated", len(plan.research_questions) >= 3)
    check_that("keywords populated", len(plan.keywords) >= 1)
    check_that("sources populated", len(plan.expected_sources) >= 1)

    # ----------------------------------------------------------- SEARCH
    print("\n[5] Web search (Tavily)")
    from app.tools.web_search import web_search

    hits = web_search("what is langgraph")
    print(f"    results: {len(hits)}")
    first = hits[0] if hits else {}
    print(f"    first url: {first.get('url', '<none>')}")
    check_that("returns a list", isinstance(hits, list))
    check_that("results present", len(hits) > 0)
    check_that("result has url", bool(first.get("url")))
    check_that("result has content", bool(first.get("content")))

    # ---------------------------------------------------------- RETRIEVE
    print("\n[6] Retrieval over temp vector store")
    import app.retrieval.retriever as retriever

    original_mkdtemp = retriever_namespace = None
    real_create = retriever.create_vector_store

    def temp_store():
        from langchain_chroma import Chroma

        return Chroma(
            collection_name="test_research_documents",
            embedding_function=retriever.get_embeddings(),
            persist_directory=str(SAMPLE_CHROMA_DIR),
        )

    retriever.create_vector_store = temp_store
    try:
        indexed = retriever.index_documents(str(sample))
        print(f"    chunks indexed: {indexed}")
        retrieved = retriever.retrieve_documents("what is langgraph", k=3)
        print(f"    documents retrieved: {len(retrieved)}")
        print(f"    top hit preview: {retrieved[0].page_content[:70]!r}")
        check_that("chunks indexed", indexed > 0)
        check_that("retrieval returns docs", len(retrieved) > 0)
        check_that("retrieved doc has text", bool(retrieved[0].page_content))
        check_that("retrieved doc has metadata", "source" in retrieved[0].metadata)
    finally:
        retriever.create_vector_store = real_create

    # ---------------------------------------------------------- WORKFLOW
    print("\n[7] Full workflow")
    from app.orchestration.workflow import run_research_workflow

    retriever.create_vector_store = temp_store
    try:
        result = run_research_workflow("langgraph")
    finally:
        retriever.create_vector_store = real_create

    print(f"    keys: {sorted(result.keys())}")
    plan_out = result["research_plan"]
    print(f"    plan questions: {len(plan_out.research_questions)}")
    print(f"    search results: {len(result['search_results'])}")
    print(f"    retrieved docs: {len(result['retrieved_documents'])}")

    check_that("workflow returns dict", isinstance(result, dict))
    check_that("has research_plan", isinstance(plan_out, ResearchPlanner))
    check_that(
        "search_results is non-empty list",
        isinstance(result["search_results"], list) and len(result["search_results"]) > 0,
    )
    check_that(
        "search aggregates all questions (not just last)",
        len(result["search_results"]) > 5,
        f"got {len(result['search_results'])}",
    )
    check_that(
        "retrieved_documents is non-empty list",
        isinstance(result["retrieved_documents"], list)
        and len(result["retrieved_documents"]) > 0,
    )
    check_that(
        "search results are dicts with urls",
        all(isinstance(r, dict) and r.get("url") for r in result["search_results"]),
    )

    # ------------------------------------------------------------ report
    print("\n" + "=" * 70)
    failed = [r for r in RESULTS if not r[1]]
    for name, ok, detail in RESULTS:
        mark = "PASS" if ok else "FAIL"
        extra = f"  ({detail})" if detail and not ok else ""
        print(f"  [{mark}] {name}{extra}")
    print("=" * 70)
    print(f"TOTAL {len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")

    sample.unlink(missing_ok=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(run())
