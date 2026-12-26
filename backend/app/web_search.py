"""Free DuckDuckGo web search fallback tool for Phase B."""

from typing import Any


def web_search_tool(query: str, max_results: int = 3) -> dict[str, Any]:
    """Search the live web using ddgs and return structured snippets (fails gracefully if blocked/offline)."""
    try:
        from ddgs import DDGS
    except ImportError:
        return {
            "query": query,
            "results": [],
            "error": "Package 'ddgs' is not installed. Run: pip install ddgs",
        }

    try:
        with DDGS() as ddgs:
            raw = list(ddgs.text(query, max_results=max_results))
        results = [
            {
                "title": str(item.get("title", "")).strip(),
                "url": str(item.get("href", "")).strip(),
                "snippet": str(item.get("body", "")).strip(),
            }
            for item in raw
            if item.get("body") or item.get("title")
        ]
        return {"query": query, "results": results, "error": None}
    except Exception as exc:
        return {"query": query, "results": [], "error": f"Web search unavailable: {exc}"}
