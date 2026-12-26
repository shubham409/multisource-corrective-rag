"""LangGraph state machine (Phase B): Multi-Source Router + SQL Tool + Hybrid Docs RAG + Web Fallback."""

from collections.abc import Iterator
import time
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from . import config, rag, sql_store, web_search

MAX_ATTEMPTS = 2


class RagState(TypedDict):
    question: str
    active_query: str
    top_k: int
    use_hybrid: bool
    use_rerank: bool
    use_grader: bool
    use_router: bool
    use_web_fallback: bool
    rerank_threshold: float
    route: str  # "docs" | "sql" | "both" | "web"
    attempts: int
    candidates: list[dict[str, Any]]
    sources: list[dict[str, Any]]
    rejected_chunks: list[dict[str, Any]]
    sql_result: dict[str, Any] | None
    web_results: list[dict[str, Any]]
    web_ran: bool
    grade: dict[str, Any]
    answer: str
    latest_step: dict[str, Any]
    trace: list[dict[str, Any]]


def _make_step(
    node: str,
    title: str,
    status: str,
    summary: str,
    details: dict[str, Any] | None = None,
    duration_ms: int = 0,
) -> dict[str, Any]:
    return {
        "node": node,
        "title": title,
        "status": status,  # "ok" | "rejected" | "retry" | "skipped" | "info"
        "summary": summary,
        "details": details or {},
        "duration_ms": duration_ms,
    }


def _preview(text: str, limit: int = 160) -> str:
    compact = " ".join(text.split())
    return compact[:limit] + ("..." if len(compact) > limit else "")


def router_node(state: RagState) -> dict[str, Any]:
    """Decide whether the question needs Docs, SQL, Both, or live Web Search."""
    if not state["use_router"]:
        step = _make_step(
            node="router",
            title="Router (skipped)",
            status="skipped",
            summary="SQL Router toggle is OFF — routing straight to Docs.",
            details={"route": "docs", "reason": "Router disabled by user"},
        )
        return {"route": "docs", "latest_step": step, "trace": [*state["trace"], step]}

    t0 = time.perf_counter()
    doc_catalog = rag.get_document_catalog()
    decision = rag.route_question(
        state["question"],
        sql_store.get_schema_summary(),
        doc_catalog=doc_catalog,
    )
    elapsed = int((time.perf_counter() - t0) * 1000)

    route = decision["route"]
    # Never jump straight to Web while local Docs/Images exist — check local first, Web is fallback only!
    if route == "web":
        if rag.get_collection().count() > 0:
            route = "docs"
            decision["reason"] = (
                f"{decision['reason']} (Checking local DOCS/images first; Web will run as fallback if needed.)"
            )
        elif not state["use_web_fallback"]:
            route = "docs"
            decision["reason"] = f"{decision['reason']} (Web Fallback is OFF, checking Docs instead.)"

    step = _make_step(
        node="router",
        title="Multi-Source Router",
        status="ok",
        summary=f"Chose: {route.upper()} — {decision['reason']}",
        details={"route": route, "reason": decision["reason"]},
        duration_ms=elapsed,
    )
    return {"route": route, "latest_step": step, "trace": [*state["trace"], step]}


def sql_query_node(state: RagState) -> dict[str, Any]:
    """Tool node: translate question into safe read-only SQLite SELECT and execute it."""
    t0 = time.perf_counter()
    res = sql_store.text_to_sql_tool(state["question"])
    elapsed = int((time.perf_counter() - t0) * 1000)

    if res.get("error"):
        step = _make_step(
            node="sql_query",
            title="SQL Tool (SQLite)",
            status="rejected",
            summary=f"Query failed: {res['error']}",
            details=res,
            duration_ms=elapsed,
        )
    else:
        step = _make_step(
            node="sql_query",
            title="SQL Tool (SQLite)",
            status="ok",
            summary=f"Ran read-only SELECT → returned {res['row_count']} row(s).",
            details=res,
            duration_ms=elapsed,
        )
    return {"sql_result": res, "latest_step": step, "trace": [*state["trace"], step]}


def retrieve_node(state: RagState) -> dict[str, Any]:
    t0 = time.perf_counter()
    query = state["active_query"]
    candidate_k = max(10, state["top_k"] * 2) if state["use_rerank"] else state["top_k"]
    result = rag.hybrid_search_rrf(
        query=query,
        candidate_k=candidate_k,
        use_hybrid=state["use_hybrid"],
    )
    elapsed = int((time.perf_counter() - t0) * 1000)

    chunks = result["chunks"]
    mode_label = "Hybrid (BM25 + Vector + RRF)" if state["use_hybrid"] else "Vector-only"
    summary = (
        f"Found {result['merged_count']} candidate(s)"
        f" (BM25: {result['bm25_count']}, Vector: {result['vector_count']})"
        if state["use_hybrid"]
        else f"Found {result['vector_count']} vector candidate(s)"
    )

    step = _make_step(
        node="retrieve",
        title=f"{mode_label} · Try {state['attempts']}",
        status="ok" if chunks else "rejected",
        summary=summary if chunks else "No indexed chunks found in ChromaDB.",
        details={
            "query": query,
            "bm25_count": result["bm25_count"],
            "vector_count": result["vector_count"],
            "candidates": [
                {
                    "filename": c["filename"],
                    "chunk_index": c["chunk_index"],
                    "matched_by": c.get("matched_by", []),
                    "bm25_score": c.get("bm25_score"),
                    "vector_score": c.get("vector_score"),
                    "rrf_score": c.get("rrf_score"),
                }
                for c in chunks
            ],
        },
        duration_ms=elapsed,
    )
    return {
        "candidates": chunks,
        "latest_step": step,
        "trace": [*state["trace"], step],
    }


def rerank_node(state: RagState) -> dict[str, Any]:
    candidates = state["candidates"]
    if not state["use_rerank"]:
        accepted = candidates[: state["top_k"]]
        dropped = candidates[state["top_k"] :]
        step = _make_step(
            node="rerank",
            title="Reranker (skipped)",
            status="skipped",
            summary=f"Passed top {len(accepted)} candidate(s) straight through (toggle is OFF).",
        )
        return {
            "sources": accepted,
            "rejected_chunks": [
                {
                    "filename": c["filename"],
                    "chunk_index": c["chunk_index"],
                    "rerank_score": None,
                    "drop_reason": f"Outside top-{state['top_k']}",
                    "preview": _preview(c["text"]),
                }
                for c in dropped
            ],
            "latest_step": step,
            "trace": [*state["trace"], step],
        }

    t0 = time.perf_counter()
    res = rag.rerank_chunks(
        query=state["active_query"],
        candidates=candidates,
        top_k=state["top_k"],
        min_score=state["rerank_threshold"],
    )
    elapsed = int((time.perf_counter() - t0) * 1000)

    accepted = res["accepted"]
    rejected = res["rejected"]
    scores_str = ", ".join(str(c["rerank_score"]) for c in accepted) or "none"
    summary = (
        f"Kept {len(accepted)} chunk(s) [{scores_str}] · "
        f"Rejected {len(rejected)} (threshold {state['rerank_threshold']}/10)"
    )

    step = _make_step(
        node="rerank",
        title=f"Reranker · Try {state['attempts']}",
        status="ok" if accepted else "rejected",
        summary=summary,
        details={
            "accepted": [
                {
                    "filename": c["filename"],
                    "chunk_index": c["chunk_index"],
                    "score": c["rerank_score"],
                    "reason": c.get("rerank_reason", ""),
                    "preview": _preview(c["text"]),
                }
                for c in accepted
            ],
            "rejected": [
                {
                    "filename": c["filename"],
                    "chunk_index": c["chunk_index"],
                    "score": c["rerank_score"],
                    "drop_reason": c.get("drop_reason", ""),
                    "reason": c.get("rerank_reason", ""),
                    "preview": _preview(c["text"]),
                }
                for c in rejected
            ],
        },
        duration_ms=elapsed,
    )
    return {
        "sources": accepted,
        "rejected_chunks": rejected,
        "latest_step": step,
        "trace": [*state["trace"], step],
    }


def grade_node(state: RagState) -> dict[str, Any]:
    if not state["use_grader"]:
        step = _make_step(
            node="grade",
            title="Relevance Grader (skipped)",
            status="skipped",
            summary="Grading toggle is OFF — proceeding straight to answer.",
        )
        return {
            "grade": {"relevant": True, "reason": "skipped", "rewritten_query": ""},
            "latest_step": step,
            "trace": [*state["trace"], step],
        }

    t0 = time.perf_counter()
    grade = rag.grade_chunks(state["question"], state["sources"])
    elapsed = int((time.perf_counter() - t0) * 1000)

    rewritten = (grade.get("rewritten_query") or "").strip()
    is_new_query = bool(rewritten) and rewritten.lower() != state["active_query"].strip().lower()
    will_retry = not grade["relevant"] and state["attempts"] < MAX_ATTEMPTS and is_new_query
    will_web = not grade["relevant"] and not will_retry and state["use_web_fallback"] and not state["web_ran"]

    if grade["relevant"]:
        status = "ok"
        summary = f"Accepted: {grade['reason']}"
    elif will_retry:
        status = "rejected"
        summary = f"Rejected (will rewrite & retry): {grade['reason']}"
    elif will_web:
        status = "rejected"
        summary = f"Insufficient local docs (falling back to Web Search): {grade['reason']}"
    else:
        status = "rejected"
        reason_label = "no useful query rewrite" if state["attempts"] < MAX_ATTEMPTS else "max tries reached"
        summary = f"Insufficient context ({reason_label}): {grade['reason']}"

    step = _make_step(
        node="grade",
        title=f"Grader · Try {state['attempts']}",
        status=status,
        summary=summary,
        details=grade,
        duration_ms=elapsed,
    )
    return {"grade": grade, "latest_step": step, "trace": [*state["trace"], step]}


def rewrite_node(state: RagState) -> dict[str, Any]:
    old_query = state["active_query"]
    new_query = state["grade"].get("rewritten_query") or old_query
    next_attempt = state["attempts"] + 1

    step = _make_step(
        node="rewrite",
        title="Query Rewrite",
        status="retry",
        summary=f'"{old_query}" → "{new_query}"',
        details={"from": old_query, "to": new_query, "next_attempt": next_attempt},
    )
    return {
        "active_query": new_query,
        "attempts": next_attempt,
        "latest_step": step,
        "trace": [*state["trace"], step],
    }


def web_search_node(state: RagState) -> dict[str, Any]:
    """Tool node: live DuckDuckGo web search for external questions or when local docs fall short."""
    t0 = time.perf_counter()
    res = web_search.web_search_tool(state["question"], max_results=3)
    elapsed = int((time.perf_counter() - t0) * 1000)

    results = res.get("results") or []
    if res.get("error"):
        step = _make_step(
            node="web_search",
            title="Web Search Fallback",
            status="rejected",
            summary=res["error"],
            details=res,
            duration_ms=elapsed,
        )
    else:
        step = _make_step(
            node="web_search",
            title="Web Search Fallback",
            status="ok" if results else "rejected",
            summary=f"Found {len(results)} web result(s)." if results else "No web results returned.",
            details=res,
            duration_ms=elapsed,
        )
    return {
        "web_results": results,
        "web_ran": True,
        "latest_step": step,
        "trace": [*state["trace"], step],
    }


def generate_node(state: RagState) -> dict[str, Any]:
    t0 = time.perf_counter()
    has_docs = len(state["sources"]) > 0
    sql_res = state.get("sql_result")
    has_sql = bool(sql_res and not sql_res.get("error"))
    has_web = len(state.get("web_results") or []) > 0

    if not has_docs and not has_sql and not has_web and rag.get_collection().count() == 0:
        answer = "No documents are indexed yet. Upload a .txt or .md file in the sidebar first, then ask your question!"
        status = "info"
        summary = "Skipped LLM call (no documents or tool results)."
    else:
        answer = rag.generate_answer(
            state["question"],
            state["sources"],
            sql_result=sql_res if has_sql else None,
            web_results=state.get("web_results") if has_web else None,
        )
        parts = []
        if has_docs:
            parts.append(f"{len(state['sources'])} doc(s)")
        if has_sql and sql_res is not None:
            parts.append(f"{sql_res['row_count']} SQL row(s)")
        if has_web:
            parts.append(f"{len(state['web_results'])} web hit(s)")
        used = " + ".join(parts) or "0 sources"
        status = "ok" if (has_docs or has_sql or has_web) else "rejected"
        summary = f"Generated grounded answer using {used} ({config.GEMINI_MODEL})."

    elapsed = int((time.perf_counter() - t0) * 1000)
    step = _make_step(
        node="generate",
        title="Answer Generator",
        status=status,
        summary=summary,
        details={"model": config.GEMINI_MODEL, "source_count": len(state["sources"])},
        duration_ms=elapsed,
    )
    return {"answer": answer, "latest_step": step, "trace": [*state["trace"], step]}


def route_after_router(state: RagState) -> str:
    route = state["route"]
    if route in ("sql", "both"):
        return "sql_query"
    # Only skip Docs for Web when the local vector index is completely empty
    if route == "web" and rag.get_collection().count() == 0:
        return "web_search"
    return "retrieve"


def route_after_sql(state: RagState) -> str:
    if state["route"] == "both":
        return "retrieve"
    # Self-correcting fallback: if SQL errored or returned 0 rows, check Docs/images instead of giving up!
    sql_res = state.get("sql_result") or {}
    if sql_res.get("error") or sql_res.get("row_count", 0) == 0:
        return "retrieve"
    return "generate"


def route_after_retrieve(state: RagState) -> str:
    if not state["candidates"]:
        if state["use_web_fallback"] and not state["web_ran"] and state["route"] == "docs":
            return "web_search"
        return "generate"
    return "rerank"


def route_after_grade(state: RagState) -> str:
    if not state["use_grader"]:
        return "generate"
    grade = state.get("grade") or {}
    rewritten = (grade.get("rewritten_query") or "").strip()
    is_new_query = bool(rewritten) and rewritten.lower() != state["active_query"].strip().lower()
    if not grade.get("relevant"):
        if state["attempts"] < MAX_ATTEMPTS and is_new_query:
            return "rewrite"
        if state["use_web_fallback"] and not state["web_ran"] and state["route"] == "docs":
            return "web_search"
    return "generate"


def build_rag_graph():
    builder = StateGraph(RagState)
    builder.add_node("router", router_node)
    builder.add_node("sql_query", sql_query_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("rerank", rerank_node)
    builder.add_node("grade", grade_node)
    builder.add_node("rewrite", rewrite_node)
    builder.add_node("web_search", web_search_node)
    builder.add_node("generate", generate_node)

    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router",
        route_after_router,
        {"sql_query": "sql_query", "web_search": "web_search", "retrieve": "retrieve"},
    )
    builder.add_conditional_edges(
        "sql_query",
        route_after_sql,
        {"retrieve": "retrieve", "generate": "generate"},
    )
    builder.add_conditional_edges(
        "retrieve",
        route_after_retrieve,
        {"rerank": "rerank", "web_search": "web_search", "generate": "generate"},
    )
    builder.add_edge("rerank", "grade")
    builder.add_conditional_edges(
        "grade",
        route_after_grade,
        {"rewrite": "rewrite", "web_search": "web_search", "generate": "generate"},
    )
    builder.add_edge("rewrite", "retrieve")
    builder.add_edge("web_search", "generate")
    builder.add_edge("generate", END)
    return builder.compile()


RAG_GRAPH = build_rag_graph()


def _initial_state(
    question: str,
    top_k: int,
    use_hybrid: bool,
    use_rerank: bool,
    use_grader: bool,
    use_router: bool,
    use_web_fallback: bool,
    rerank_threshold: float,
) -> RagState:
    return {
        "question": question,
        "active_query": question,
        "top_k": top_k,
        "use_hybrid": use_hybrid,
        "use_rerank": use_rerank,
        "use_grader": use_grader,
        "use_router": use_router,
        "use_web_fallback": use_web_fallback,
        "rerank_threshold": rerank_threshold,
        "route": "docs",
        "attempts": 1,
        "candidates": [],
        "sources": [],
        "rejected_chunks": [],
        "sql_result": None,
        "web_results": [],
        "web_ran": False,
        "grade": {},
        "answer": "",
        "latest_step": {},
        "trace": [],
    }


def run_rag_graph(
    question: str,
    top_k: int = config.DEFAULT_TOP_K,
    use_hybrid: bool = True,
    use_rerank: bool = True,
    use_grader: bool = True,
    use_router: bool = True,
    use_web_fallback: bool = True,
    rerank_threshold: float = 4.0,
) -> dict[str, Any]:
    state = RAG_GRAPH.invoke(
        _initial_state(
            question,
            top_k,
            use_hybrid,
            use_rerank,
            use_grader,
            use_router,
            use_web_fallback,
            rerank_threshold,
        )
    )
    return {
        "answer": state["answer"],
        "sources": state["sources"],
        "model": config.GEMINI_MODEL,
        "trace": state["trace"],
    }


def stream_rag_graph(
    question: str,
    top_k: int = config.DEFAULT_TOP_K,
    use_hybrid: bool = True,
    use_rerank: bool = True,
    use_grader: bool = True,
    use_router: bool = True,
    use_web_fallback: bool = True,
    rerank_threshold: float = 4.0,
) -> Iterator[dict[str, Any]]:
    final_answer = ""
    final_sources: list[dict[str, Any]] = []
    all_steps: list[dict[str, Any]] = []

    for update in RAG_GRAPH.stream(
        _initial_state(
            question,
            top_k,
            use_hybrid,
            use_rerank,
            use_grader,
            use_router,
            use_web_fallback,
            rerank_threshold,
        ),
        stream_mode="updates",
    ):
        for _node_name, node_output in update.items():
            if not isinstance(node_output, dict):
                continue
            step = node_output.get("latest_step")
            if step:
                all_steps.append(step)
                yield {"type": "step", "step": step}
            if "sources" in node_output:
                final_sources = node_output["sources"]
            if "answer" in node_output:
                final_answer = node_output["answer"]

    yield {
        "type": "final",
        "data": {
            "answer": final_answer,
            "sources": final_sources,
            "model": config.GEMINI_MODEL,
            "trace": all_steps,
        },
    }
