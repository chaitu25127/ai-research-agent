import os
from dotenv import load_dotenv

from langchain_community.tools.tavily_search import TavilySearchResults

load_dotenv()


def get_tavily_search_tool():
    if not (os.getenv("Tavily_key")):
        raise ValueError("Tavily API key not found in environment variables.")

    tavily_search_tool = TavilySearchResults(
        tavily_api_key=os.getenv("Tavily_key"),
        search_depth="basic",
    )

    return tavily_search_tool


def web_search(query: str):
    tavily_search_tool = get_tavily_search_tool()
    search_results = tavily_search_tool.invoke({"query": query})
    return search_results
