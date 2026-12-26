"""FastAPI backend exposing endpoints for the Vue 3 LangGraph RAG Studio."""

import json
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from . import config, eval_runner, graph, rag, sql_store
from .schemas import (
    AskRequest,
    AskResponse,
    DeleteResponse,
    DocumentContentResponse,
    DocumentInfo,
    HealthResponse,
)

app = FastAPI(
    title="Gemini LangGraph RAG API",
    description="FastAPI backend with BM25 + Vector Hybrid Search (RRF), Reranker, Corrective Grader, and live SSE trace streaming.",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Check server status, API key setup, active models, and indexed document count."""
    docs = rag.list_documents()
    return HealthResponse(
        status="ok",
        api_key_configured=config.is_api_key_configured(),
        model=config.GEMINI_MODEL,
        embedding_model=config.GEMINI_EMBEDDING_MODEL,
        document_count=len(docs),
    )


@app.get("/documents", response_model=list[DocumentInfo])
def get_documents() -> list[DocumentInfo]:
    """List all uploaded documents currently stored in ChromaDB."""
    return [DocumentInfo(**doc) for doc in rag.list_documents()]


@app.post("/upload", response_model=DocumentInfo)
async def upload_document(file: UploadFile = File(...)) -> DocumentInfo:
    """Accept a .txt/.md file or an image (.png/.jpg/.jpeg/.webp), extract text, embed, and store in ChromaDB."""
    raw_name = (file.filename or "").strip()
    safe_name = Path(raw_name).name
    ext = Path(safe_name).suffix.lower()

    if not safe_name or ext not in config.ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(config.ALLOWED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Please upload one of: {allowed}",
        )

    raw_bytes = await file.read()
    if len(raw_bytes) > config.MAX_FILE_SIZE_BYTES:
        raise HTTPException(status_code=400, detail="File is too large (max 5 MB).")

    is_image = ext in config.ALLOWED_IMAGE_EXTENSIONS
    source_type = "image" if is_image else "text"

    try:
        if is_image:
            mime_type = config.IMAGE_MIME_TYPES.get(ext, "image/png")
            extracted = rag.extract_image_text(raw_bytes, mime_type=mime_type, filename=safe_name)
            if not extracted:
                raise ValueError("Gemini Vision could not extract readable content from this image.")
            config.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            (config.UPLOADS_DIR / safe_name).write_bytes(raw_bytes)
            text = f"[Image: {safe_name}]\n\n{extracted}"
        else:
            try:
                text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                try:
                    text = raw_bytes.decode("utf-8-sig")
                except UnicodeDecodeError:
                    text = raw_bytes.decode("latin-1")

        doc_info = rag.ingest_document(safe_name, text, source_type=source_type)
    except rag.MissingApiKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to index file: {exc}") from exc

    return DocumentInfo(**doc_info)


@app.get("/uploads/{filename}")
def get_uploaded_file(filename: str) -> FileResponse:
    """Serve an uploaded image so the Vue Document Preview modal can display it alongside extracted text."""
    safe_name = Path(filename).name
    target = config.UPLOADS_DIR / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail=f"Uploaded file '{safe_name}' not found.")
    return FileResponse(target)


@app.get("/documents/{filename}/chunks", response_model=DocumentContentResponse)
def get_document_content(filename: str) -> DocumentContentResponse:
    """Return all stored chunks for a document so the UI can preview its text (and original image if multimodal)."""
    safe_name = Path(filename).name
    chunks = rag.get_document_chunks(safe_name)
    if not chunks:
        raise HTTPException(status_code=404, detail=f"Document '{safe_name}' not found.")
    source_type = chunks[0].get("source_type", "text")
    image_url = (
        f"/api/uploads/{safe_name}"
        if source_type == "image" and (config.UPLOADS_DIR / safe_name).exists()
        else None
    )
    return DocumentContentResponse(
        filename=safe_name,
        chunk_count=len(chunks),
        source_type=source_type,
        image_url=image_url,
        chunks=chunks,
    )


@app.delete("/documents/{filename}", response_model=DeleteResponse)
def remove_document(filename: str) -> DeleteResponse:
    """Delete an indexed document, all of its chunks, and any saved uploaded image."""
    safe_name = Path(filename).name
    deleted = rag.delete_document(safe_name)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"Document '{safe_name}' not found.")
    saved_upload = config.UPLOADS_DIR / safe_name
    if saved_upload.exists():
        saved_upload.unlink(missing_ok=True)
    return DeleteResponse(filename=safe_name, deleted_chunks=deleted)


@app.get("/sql/tables")
def get_sql_tables() -> list[dict]:
    """Preview the read-only SQLite business tables (customers, orders, sla_incidents)."""
    return sql_store.get_tables_preview()


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    """Run the full LangGraph RAG pipeline and return the final answer, sources, and trace."""
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = graph.run_rag_graph(
            question=question,
            top_k=request.top_k,
            use_hybrid=request.use_hybrid,
            use_rerank=request.use_rerank,
            use_grader=request.use_grader,
            use_router=request.use_router,
            use_web_fallback=request.use_web_fallback,
            rerank_threshold=request.rerank_threshold,
        )
    except rag.MissingApiKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to generate answer: {exc}") from exc

    return AskResponse(**result)


@app.get("/eval/router-sql/history")
def get_router_sql_eval_history() -> list[dict]:
    """Return saved Router + SQL eval runs (newest first)."""
    return eval_runner.load_router_sql_history()


@app.post("/eval/router-sql/run")
def run_router_sql_eval_endpoint() -> dict:
    """Evaluate Multi-Source Router accuracy and SQL query validity/correctness."""
    try:
        return eval_runner.run_router_sql_eval()
    except rag.MissingApiKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Router/SQL eval failed: {exc}") from exc


@app.get("/eval/history")
def get_eval_history() -> list[dict]:
    """Return saved offline eval runs (newest first)."""
    return eval_runner.load_history()


@app.post("/eval/run")
def run_eval(top_k: int = 3, include_generation: bool = False) -> dict:
    """Run offline eval. Defaults to quick retrieval-only (~2s); pass include_generation=true for full LLM judge."""
    try:
        return eval_runner.run_eval_suite(
            top_k=max(1, min(top_k, 8)),
            include_generation=include_generation,
        )
    except rag.MissingApiKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Eval run failed: {exc}") from exc


@app.post("/eval/run-stream")
def run_eval_stream(top_k: int = 3, include_generation: bool = True) -> StreamingResponse:
    """Stream live offline eval progress over SSE so long Free Tier runs never time out."""
    safe_top_k = max(1, min(top_k, 8))

    def event_generator():
        try:
            for event in eval_runner.iter_eval_suite(
                top_k=safe_top_k,
                include_generation=include_generation,
            ):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/ask-stream")
def ask_stream(request: AskRequest) -> StreamingResponse:
    """Stream every LangGraph node decision live over Server-Sent Events (SSE)."""
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    def event_generator():
        try:
            for event in graph.stream_rag_graph(
                question=question,
                top_k=request.top_k,
                use_hybrid=request.use_hybrid,
                use_rerank=request.use_rerank,
                use_grader=request.use_grader,
                use_router=request.use_router,
                use_web_fallback=request.use_web_fallback,
                rerank_threshold=request.rerank_threshold,
            ):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
