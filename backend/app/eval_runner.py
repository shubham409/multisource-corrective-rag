"""Offline evaluation runner for comparing Vector-only vs Hybrid (BM25+RRF) vs Hybrid+Rerank.

Reuses the exact same functions from app/rag.py — zero overhead added to live chat!
"""

from datetime import datetime, timezone
import json
import re
import time
from typing import Any

from google.genai import types

from . import config, rag, sql_store

EVAL_DATASET_PATH = config.BASE_DIR / "eval_dataset.json"
EVAL_HISTORY_PATH = config.BASE_DIR / "eval_history.json"
ROUTER_SQL_DATASET_PATH = config.BASE_DIR / "router_sql_dataset.json"
ROUTER_SQL_HISTORY_PATH = config.BASE_DIR / "router_sql_eval_history.json"

MODES = [
    {"id": "vector", "label": "Vector-only", "use_hybrid": False, "use_rerank": False},
    {"id": "hybrid", "label": "Hybrid (BM25 + RRF)", "use_hybrid": True, "use_rerank": False},
    {"id": "hybrid_rerank", "label": "Hybrid + Rerank", "use_hybrid": True, "use_rerank": True},
]


def _call_with_429_retry(fn, max_retries: int = 3, on_wait=None):
    """Retry Gemini API calls automatically if we hit a Free Tier 429 rate limit."""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc)
            if "429" not in msg and "RESOURCE_EXHAUSTED" not in msg:
                raise
            if attempt >= max_retries:
                raise
            match = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, flags=re.IGNORECASE)
            wait_s = min(65.0, float(match.group(1)) + 2.0) if match else 20.0
            note = f"Free-tier rate limit (429) — waiting {wait_s:.0f}s before retry {attempt + 1}/{max_retries}…"
            print(f"  [rate limit] {note}", flush=True)
            if on_wait:
                on_wait(note)
            time.sleep(wait_s)


def _vector_search_from_vec(query_vector: list[float], top_k: int) -> list[dict[str, Any]]:
    """Query ChromaDB using a pre-computed embedding vector (saves duplicate API calls)."""
    collection = rag.get_collection()
    total_chunks = collection.count()
    if total_chunks == 0:
        return []

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, total_chunks),
        include=["documents", "metadatas", "distances"],
    )
    ids = (results.get("ids") or [[]])[0]
    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    dists = (results.get("distances") or [[]])[0]

    hits: list[dict[str, Any]] = []
    for doc_id, doc, meta, dist in zip(ids, docs, metas, dists):
        sim = round(max(0.0, 1.0 - float(dist)), 3)
        hits.append(
            {
                "id": doc_id,
                "filename": (meta or {}).get("filename", "unknown"),
                "chunk_index": int((meta or {}).get("chunk_index", 0)),
                "text": doc,
                "score": sim,
                "vector_score": sim,
            }
        )
    return hits


def _hybrid_search_from_vec(
    query: str,
    query_vector: list[float],
    candidate_k: int,
    use_hybrid: bool,
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    vec_hits = _vector_search_from_vec(query_vector, top_k=candidate_k)
    if not use_hybrid:
        return [{**h, "matched_by": ["vector"], "rrf_score": None} for h in vec_hits]

    bm25_hits = rag.bm25_search(query, top_k=candidate_k)
    merged: dict[str, dict[str, Any]] = {}
    for source_name, hits in (("vector", vec_hits), ("bm25", bm25_hits)):
        for rank, item in enumerate(hits, start=1):
            cid = item["id"]
            if cid not in merged:
                merged[cid] = {
                    "id": cid,
                    "filename": item["filename"],
                    "chunk_index": item["chunk_index"],
                    "text": item["text"],
                    "score": item["score"],
                    "vector_score": None,
                    "bm25_score": None,
                    "rrf_score": 0.0,
                    "matched_by": [],
                }
            merged[cid]["rrf_score"] += 1.0 / (rrf_k + rank)
            if source_name not in merged[cid]["matched_by"]:
                merged[cid]["matched_by"].append(source_name)
            if source_name == "vector":
                merged[cid]["vector_score"] = item["vector_score"]
                merged[cid]["score"] = item["vector_score"]
            else:
                merged[cid]["bm25_score"] = item["bm25_score"]

    results = sorted(merged.values(), key=lambda x: x["rrf_score"], reverse=True)[:candidate_k]
    for item in results:
        item["rrf_score"] = round(item["rrf_score"], 5)
    return results


def load_dataset() -> list[dict[str, Any]]:
    if not EVAL_DATASET_PATH.exists():
        raise FileNotFoundError(f"Eval dataset not found: {EVAL_DATASET_PATH}")
    return json.loads(EVAL_DATASET_PATH.read_text(encoding="utf-8"))


def load_history() -> list[dict[str, Any]]:
    if not EVAL_HISTORY_PATH.exists():
        return []
    try:
        data = json.loads(EVAL_HISTORY_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


def save_run(run_record: dict[str, Any]) -> list[dict[str, Any]]:
    history = load_history()
    history.insert(0, run_record)
    history = history[:20]
    EVAL_HISTORY_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history


def _matches_expected(chunk: dict[str, Any], item: dict[str, Any]) -> bool:
    """Return True if a chunk comes from the expected file and contains all expected terms."""
    exp_file = item.get("expected_filename")
    if exp_file and chunk.get("filename") != exp_file:
        return False
    text_lower = (chunk.get("text") or "").lower()
    terms = [t.lower() for t in (item.get("expected_terms") or [])]
    return all(term in text_lower for term in terms) if terms else True


def _is_refusal(answer: str) -> bool:
    low = (answer or "").lower()
    phrases = (
        "couldn't find",
        "could not find",
        "not contain",
        "not mentioned",
        "no information",
        "does not provide",
        "don't have that information",
        "cannot find",
    )
    return any(p in low for p in phrases)


def judge_faithfulness(question: str, chunks: list[dict[str, Any]], answer: str) -> dict[str, Any]:
    """Offline AI judge: checks whether every claim in the answer is supported by the chunks."""
    if not chunks:
        faithful = _is_refusal(answer)
        return {
            "score": 10.0 if faithful else 0.0,
            "reason": "Correctly refused with empty context." if faithful else "Answered without context.",
        }

    context = "\n---\n".join(c["text"][:600] for c in chunks)
    prompt = f"""You are a strict exam grader checking FAITHFULNESS.
Does every single fact/claim in the Answer come ONLY from the Context below (with no invented facts)?
If the Answer honestly refuses because Context lacks the info, give score 10.
Return ONLY JSON: {{"score": 0 to 10, "reason": "short 1-sentence reason"}}

Question: {question}

Context:
{context}

Answer: {answer}"""

    resp = _call_with_429_retry(
        lambda: rag.generate_with_fallback(
            contents=prompt,
            gen_config=types.GenerateContentConfig(response_mime_type="application/json"),
            preferred_model=config.GEMINI_HELPER_MODEL,
        )
    )
    parsed = rag._parse_json_response(resp.text, fallback={"score": 5.0, "reason": "Judge parse fallback"})
    try:
        score = max(0.0, min(10.0, float(parsed.get("score", 5.0))))
    except (TypeError, ValueError):
        score = 5.0
    return {"score": round(score, 1), "reason": str(parsed.get("reason", "")).strip()}


def iter_eval_suite(
    top_k: int = 3,
    rerank_threshold: float = 4.0,
    include_generation: bool = True,
):
    """Yield live progress events while running the eval suite, ending with {'type': 'done', 'data': record}."""
    dataset = load_dataset()
    run_id = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    active_modes = MODES if include_generation else MODES[:2]
    total_steps = len(active_modes) * len(dataset)
    completed = 0

    yield {
        "type": "progress",
        "done": 0,
        "total": total_steps,
        "message": f"Embedding {len(dataset)} test questions in 1 batch…",
    }

    questions = [item["question"] for item in dataset]
    q_vectors = _call_with_429_retry(lambda: rag.embed_texts(questions, task_type="RETRIEVAL_QUERY"))

    answer_model = config.GEMINI_HELPER_MODEL
    modes_summary: dict[str, Any] = {}

    for mode_idx, mode in enumerate(active_modes, start=1):
        print(f"[{mode_idx}/{len(active_modes)}] Evaluating {mode['label']} ({len(dataset)} Qs)...", flush=True)
        per_question: list[dict[str, Any]] = []
        recall_hits = 0
        answerable_count = 0
        rr_sum = 0.0
        refusal_hits = 0
        unanswerable_count = 0
        faithfulness_scores: list[float] = []
        latencies_ms: list[int] = []

        for q_idx, (item, q_vec) in enumerate(zip(dataset, q_vectors), start=1):
            t0 = time.perf_counter()
            yield {
                "type": "progress",
                "done": completed,
                "total": total_steps,
                "message": f"[{mode_idx}/{len(active_modes)}] {mode['label']} · Q{q_idx}/{len(dataset)}: {item['question'][:48]}…",
            }

            candidate_k = max(8, top_k * 2) if mode["use_rerank"] else top_k
            candidates = _hybrid_search_from_vec(
                query=item["question"],
                query_vector=q_vec,
                candidate_k=candidate_k,
                use_hybrid=mode["use_hybrid"],
            )

            if mode["use_rerank"]:
                rr = _call_with_429_retry(
                    lambda: rag.rerank_chunks(
                        query=item["question"],
                        candidates=candidates,
                        top_k=top_k,
                        min_score=rerank_threshold,
                    )
                )
                chunks = rr["accepted"]
            else:
                chunks = candidates[:top_k]

            if include_generation:
                answer = _call_with_429_retry(
                    lambda: rag.generate_answer(item["question"], chunks, model=answer_model)
                )
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                faith = judge_faithfulness(item["question"], chunks, answer)
                faithfulness_scores.append(faith["score"])
            else:
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                answer = ""
                faith = {"score": None, "reason": "Quick retrieval-only mode (LLM judge skipped)"}

            latencies_ms.append(elapsed_ms)

            hit_rank: int | None = None
            passed = False
            if item.get("answerable", True):
                answerable_count += 1
                for rank_idx, chunk in enumerate(chunks, start=1):
                    if _matches_expected(chunk, item):
                        hit_rank = rank_idx
                        break
                if hit_rank is not None:
                    recall_hits += 1
                    rr_sum += 1.0 / hit_rank
                    passed = True if not include_generation else (faith["score"] >= 7.0)
            else:
                unanswerable_count += 1
                if include_generation:
                    refused = _is_refusal(answer)
                    if refused:
                        refusal_hits += 1
                    passed = refused
                else:
                    refused = None
                    passed = True

            per_question.append(
                {
                    "id": item["id"],
                    "category": item.get("category", ""),
                    "question": item["question"],
                    "answerable": item.get("answerable", True),
                    "hit_rank": hit_rank,
                    "recalled": (hit_rank is not None) if item.get("answerable", True) else None,
                    "refused": refused if not item.get("answerable", True) else None,
                    "faithfulness": faith["score"],
                    "faithfulness_reason": faith["reason"],
                    "passed": passed,
                    "latency_ms": elapsed_ms,
                    "answer_preview": answer[:220],
                    "retrieved_count": len(chunks),
                }
            )
            completed += 1

        modes_summary[mode["id"]] = {
            "id": mode["id"],
            "label": mode["label"],
            "metrics": {
                f"recall_at_{top_k}": round((recall_hits / answerable_count) * 100, 1) if answerable_count else 0.0,
                "mrr": round(rr_sum / answerable_count, 3) if answerable_count else 0.0,
                "faithfulness_pct": round((sum(faithfulness_scores) / (len(faithfulness_scores) * 10.0)) * 100, 1)
                if faithfulness_scores
                else None,
                "refusal_pct": round((refusal_hits / unanswerable_count) * 100, 1)
                if (include_generation and unanswerable_count)
                else None,
                "avg_latency_ms": round(sum(latencies_ms) / len(latencies_ms)) if latencies_ms else 0,
            },
            "details": per_question,
        }

    record = {
        "run_id": run_id,
        "top_k": top_k,
        "eval_type": "full" if include_generation else "retrieval_only",
        "question_count": len(dataset),
        "model": answer_model if include_generation else "retrieval-only",
        "helper_model": config.GEMINI_HELPER_MODEL,
        "embedding_model": config.GEMINI_EMBEDDING_MODEL,
        "modes": modes_summary,
    }
    save_run(record)
    yield {"type": "done", "data": record}


def run_eval_suite(
    top_k: int = 3,
    rerank_threshold: float = 4.0,
    include_generation: bool = True,
) -> dict[str, Any]:
    """Run the golden dataset synchronously and return the final saved record."""
    final_record = None
    for event in iter_eval_suite(
        top_k=top_k,
        rerank_threshold=rerank_threshold,
        include_generation=include_generation,
    ):
        if event["type"] == "done":
            final_record = event["data"]
    if final_record is None:
        raise RuntimeError("Eval suite finished without producing a record.")
    return final_record


# ---------- Phase B: Router & SQL Accuracy Eval ----------
def load_router_sql_history() -> list[dict[str, Any]]:
    if not ROUTER_SQL_HISTORY_PATH.exists():
        return []
    try:
        data = json.loads(ROUTER_SQL_HISTORY_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


def save_router_sql_run(record: dict[str, Any]) -> list[dict[str, Any]]:
    history = load_router_sql_history()
    history.insert(0, record)
    history = history[:20]
    ROUTER_SQL_HISTORY_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history


def _rows_contain_values(rows: list[dict[str, Any]], expected_values: list[str]) -> bool:
    """Return True if all expected string/numeric values appear inside the SQL result rows."""
    if not expected_values:
        return True
    blob = json.dumps(rows, ensure_ascii=False).lower()
    for val in expected_values:
        if val.lower() not in blob:
            return False
    return True


def run_router_sql_eval() -> dict[str, Any]:
    """Evaluate Multi-Source Router accuracy (docs/sql/both/web) and SQL query execution/correctness."""
    if not ROUTER_SQL_DATASET_PATH.exists():
        raise FileNotFoundError(f"Router/SQL dataset not found: {ROUTER_SQL_DATASET_PATH}")

    dataset = json.loads(ROUTER_SQL_DATASET_PATH.read_text(encoding="utf-8"))
    schema = sql_store.get_schema_summary()
    run_id = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    route_hits = 0
    sql_total = 0
    sql_valid_hits = 0
    sql_correct_hits = 0
    details: list[dict[str, Any]] = []

    for idx, item in enumerate(dataset, start=1):
        print(f"  [Router/SQL {idx}/{len(dataset)}] {item['question'][:55]}...", flush=True)
        t0 = time.perf_counter()
        decision = _call_with_429_retry(lambda: rag.route_question(item["question"], schema))
        actual_route = decision["route"]
        route_ok = actual_route == item["expected_route"]
        if route_ok:
            route_hits += 1

        sql_checked = bool(item.get("check_sql"))
        sql_query = ""
        sql_valid = None
        sql_correct = None
        sql_row_count = None
        sql_error = None

        if sql_checked:
            sql_total += 1
            sql_res = _call_with_429_retry(lambda: sql_store.text_to_sql_tool(item["question"]))
            sql_query = sql_res.get("sql", "")
            sql_error = sql_res.get("error")
            sql_valid = sql_error is None
            sql_row_count = sql_res.get("row_count", 0)
            if sql_valid:
                sql_valid_hits += 1
                sql_correct = _rows_contain_values(
                    sql_res.get("rows", []),
                    item.get("expected_sql_values", []),
                )
                if sql_correct:
                    sql_correct_hits += 1
            else:
                sql_correct = False

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        passed = route_ok and (sql_correct if sql_checked else True)
        details.append(
            {
                "id": item["id"],
                "question": item["question"],
                "expected_route": item["expected_route"],
                "actual_route": actual_route,
                "route_ok": route_ok,
                "router_reason": decision.get("reason", ""),
                "sql_checked": sql_checked,
                "sql_query": sql_query,
                "sql_valid": sql_valid,
                "sql_correct": sql_correct,
                "sql_row_count": sql_row_count,
                "sql_error": sql_error,
                "passed": passed,
                "latency_ms": elapsed_ms,
            }
        )

    total = len(dataset)
    record = {
        "run_id": run_id,
        "question_count": total,
        "sql_question_count": sql_total,
        "metrics": {
            "router_accuracy_pct": round((route_hits / total) * 100, 1) if total else 0.0,
            "sql_valid_pct": round((sql_valid_hits / sql_total) * 100, 1) if sql_total else 0.0,
            "sql_correct_pct": round((sql_correct_hits / sql_total) * 100, 1) if sql_total else 0.0,
            "overall_pass_pct": round((sum(1 for d in details if d["passed"]) / total) * 100, 1) if total else 0.0,
        },
        "details": details,
    }
    save_router_sql_run(record)
    return record
