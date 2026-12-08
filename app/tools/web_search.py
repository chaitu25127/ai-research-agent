import os
from dotenv import load_dotenv

from langchain_community.tools.tavily_search import TavilySearchResults

load_dotenv()


def get_tavily_search_tool():
    api_key = os.getenv("Tavily_key")

    if not api_key:
        raise ValueError("Tavily API key not found in environment variables.")

    tavily_search_tool = TavilySearchResults(
        tavily_api_key=api_key,
        search_depth="basic",
    )

    return tavily_search_tool


def web_search(query: str):
    tavily_search_tool = get_tavily_search_tool()

    try:
        search_results = tavily_search_tool.invoke({"query": query})
    except Exception as e:
        raise RuntimeError(f"Tavily search failed for query {query!r}: {e}") from e

    if isinstance(search_results, str):
        raise RuntimeError(
            f"Tavily search returned an error instead of results: {search_results}"
        )

    if not search_results:
        return []

    return search_results
