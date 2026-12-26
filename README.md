# Multi-Source Corrective RAG Studio

A full-stack **multimodal, self-correcting Retrieval-Augmented Generation (RAG)** web app built with **FastAPI, Vue 3, LangGraph, Gemini API, ChromaDB, and SQLite**.

Instead of a basic "embed text and hope" chatbot, this app ingests **documents and chart/table images**, fuses **BM25 keyword + vector search (RRF)**, filters results with a **reranker and relevance grader**, routes across **Docs, read-only SQLite SQL, Both, or DuckDuckGo Web fallback**, streams **every LangGraph decision live over SSE**, and includes an **offline Eval Dashboard**.

---

## Key Features

- **Hybrid Retrieval (BM25 + Vector + RRF):** Combines exact keyword matching (`rank-bm25`) and semantic embeddings (`gemini-embedding-001`, 768 dims) via Reciprocal Rank Fusion (`k=60`).
- **Two-Tier Model Routing & Fallback:** Fast helper model (`gemini-3.5-flash-lite`) handles routing, SQL generation, reranking, grading, and Vision OCR; `gemini-3.5-flash` writes final answers. Automatic fallback chain recovers from transient `503`/`429` spikes.
- **Corrective RAG Loop (LangGraph `StateGraph`):** 8-node workflow with conditional routing, bounded query-rewrite retries (max 2 attempts), local-first policy (never skips local Docs for Web), and automatic SQL 0-row/error fallback to Docs.
- **Multimodal Ingestion (Gemini Vision):** Upload `.txt`, `.md`, `.png`, `.jpg`, `.jpeg`, or `.webp`. Images are transcribed (text, tables, chart values) into the unified search index and previewed side-by-side with extracted chunks.
- **Safe Text-to-SQL Tool:** Auto-seeded SQLite DB (`customers`, `orders`, `sla_incidents`) opened strictly in read-only URI mode with `SELECT`-only validation, blocked mutation keywords, and 1 automatic SQL fix retry.
- **Live SSE Trace UI:** Real-time timeline in Vue 3 showing accepted vs. rejected chunks, similarity/RRF/rerank scores, generated SQL + rows, clickable web links, and node latency (`ms`).
- **Document Preview Modal:** Inspect stored ChromaDB chunks (`By Chunks` or `Combined Text`) and original uploaded images with zero extra LLM calls.
- **Prompt-Injection Hardening:** Rules separated via `system_instruction`, untrusted data wrapped in XML tags (`<context_chunk>`, `<sql_result>`, `<web_result>`), and Vue auto-escaped rendering.
- **Offline Eval Dashboard:** Benchmarks **Vector-only vs. Hybrid vs. Hybrid + Rerank** (`Recall@3`, `MRR`, `Faithfulness`, `Refusal`, latency) plus **Router & SQL accuracy** with SSE progress streaming.

---

## Architecture

```text
Vue 3 + Vite (:5173, /api proxy)
  ├── Chat & Live Trace UI (SSE)
  ├── Document & Image Upload + Preview Modal
  └── Offline Eval Dashboard

FastAPI Backend (:8000)
  ├── Ingestion: .txt/.md/.png/.jpg/.webp → Vision OCR (if image) → word-safe chunks
  │              → gemini-embedding-001 (768d) → ChromaDB
  └── Query (LangGraph StateGraph):
        router ──► [SQL / BOTH] ──► sql_query (read-only SQLite + auto-fix)
               │                       ├─ 0 rows / error / "both" ──► retrieve
               │                       └─ success ("sql")         ──► generate
               └──► [DOCS]        ──► retrieve (BM25 + Vector + RRF)
                                       └─► rerank (0–10, drop < 4.0)
                                            └─► grade (relevant?)
                                                 ├─ weak + new query ──► rewrite ─┐
                                                 │                       (loops ↑)│
                                                 ├─ weak + Web ON    ──► web_search
                                                 └─ PASS / done      ──► generate ──► END
```

---

## Benchmark Results (Offline Eval)

| Evaluation | Metric | Result |
| :--- | :--- | :--- |
| **Retrieval Eval** (12 Qs, 2 docs) | Vector-only Recall@3 / MRR | `90.0%` / `0.850` |
| **Retrieval Eval** (12 Qs, 2 docs) | **Hybrid (BM25 + RRF)** Recall@3 / MRR | `90.0%` / **`0.900`** |
| **Router & SQL Eval** (10 Qs) | Router Accuracy (`docs`, chart, `sql`, `both`, `web`) | **`100.0%`** (10/10) |
| **Router & SQL Eval** (5 SQL Qs) | SQL Valid (read-only) / SQL Correct | **`100.0%`** / **`100.0%`** |

*Two-tier routing cut helper-node latency dramatically (`reranker`: `20.6s → 1.4s`, `grader`: `4.3s → 0.8s`).*

---

## Project Structure

```text
├── backend/
│   ├── app/
│   │   ├── config.py        # Env config, models, chunking, allowed types
│   │   ├── schemas.py       # Pydantic request/response models
│   │   ├── rag.py           # Chunking, embeddings, BM25, RRF, rerank, grade, Vision, fallback
│   │   ├── sql_store.py     # Seeded SQLite DB + read-only Text-to-SQL tool
│   │   ├── web_search.py    # DuckDuckGo fallback search tool
│   │   ├── graph.py         # LangGraph 8-node StateGraph + SSE streaming
│   │   ├── eval_runner.py   # Offline Retrieval, Faithfulness & Router/SQL evals
│   │   └── main.py          # FastAPI routes + CORS + /uploads serving
│   ├── sample_docs/         # Sample .txt handbooks + Q4 sales chart image
│   ├── eval.py              # CLI evaluation script
│   ├── eval_dataset.json
│   ├── router_sql_dataset.json
│   ├── .env.example
│   └── requirements.txt
└── frontend/
    ├── vite.config.js       # Dev proxy /api → http://127.0.0.1:8000
    └── src/
        ├── api.js           # fetch() + SSE ReadableStream client
        ├── App.vue          # App state, tabs & layout
        └── components/
            ├── SidebarDocs.vue    # Upload, IMG/TXT badges, preview, delete
            ├── DocumentModal.vue  # Original image + chunked/combined text preview
            ├── ChatPanel.vue      # Pipeline toggles, starter chips & chat
            ├── TraceTimeline.vue  # Live LangGraph step inspector
            └── EvalPanel.vue      # Offline Eval Dashboard
```

---

## Quick Start

### 1. Backend (FastAPI)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Edit `backend/.env` and add your Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

```powershell
uvicorn app.main:app --reload --port 8000
```

- Swagger UI: `http://127.0.0.1:8000/docs`
- SQLite tables preview: `http://127.0.0.1:8000/sql/tables`

### 2. Frontend (Vue 3)

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`, upload files from `backend/sample_docs/`, test the `SQL` / `BOTH` / `DOCS` / `WEB` starter buttons, and explore the **Eval Dashboard** tab.

### 3. CLI Evaluation

```powershell
cd backend
python eval.py          # Quick retrieval-only (~2s)
python eval.py --full   # Full eval with Reranker + Faithfulness judge
```

---

## API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Server status, API key flag, active models, doc count |
| `GET` | `/documents` | List indexed text & image documents |
| `GET` | `/documents/{filename}/chunks` | Preview stored chunks (+ image URL if multimodal) |
| `GET` | `/uploads/{filename}` | Serve original uploaded image |
| `POST` | `/upload` | Upload `.txt`, `.md`, `.png`, `.jpg`, `.jpeg`, `.webp` |
| `DELETE` | `/documents/{filename}` | Remove document, chunks, and saved image |
| `GET` | `/sql/tables` | Preview seeded SQLite tables |
| `POST` | `/ask` | Run full LangGraph pipeline (JSON) |
| `POST` | `/ask-stream` | Stream live LangGraph decisions over SSE |
| `GET` | `/eval/history` | Saved retrieval eval runs |
| `POST` | `/eval/run-stream` | Stream offline retrieval/faithfulness eval progress (SSE) |
| `GET` | `/eval/router-sql/history` | Saved Router & SQL eval runs |
| `POST` | `/eval/router-sql/run` | Run Router & SQL accuracy benchmark |

---

## Production Next Steps

- Authentication & multi-tenant access control (JWT `user_id` injected server-side + Postgres RLS + vector DB pre-filtering)
- Migrate ChromaDB + SQLite to **PostgreSQL + `pgvector`** and object storage (S3/R2)
- Persistent chat memory (`PostgresSaver` checkpointer + sliding window + follow-up query rewriting)
- Async execution (`async def` + `graph.astream()`) with **Celery + Redis** for large background ingestion
- Dedicated cross-encoder reranker (`bge-reranker` / Cohere) and CI/CD eval gates on a 100+ question dataset
