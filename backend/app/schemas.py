"""Pydantic models defining the exact JSON shapes for requests and responses."""

from typing import Any
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    api_key_configured: bool
    model: str
    embedding_model: str
    document_count: int


class DocumentInfo(BaseModel):
    filename: str
    chunk_count: int
    uploaded_at: str
    source_type: str = "text"


class ChunkPreview(BaseModel):
    id: str
    chunk_index: int
    text: str
    char_count: int
    embedding_model: str = ""
    uploaded_at: str = ""
    source_type: str = "text"


class DocumentContentResponse(BaseModel):
    filename: str
    chunk_count: int
    source_type: str = "text"
    image_url: str | None = None
    chunks: list[ChunkPreview]


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="User question to answer")
    top_k: int = Field(default=4, ge=1, le=10, description="How many document chunks to keep")
    use_hybrid: bool = Field(default=True, description="Combine BM25 keyword search + Vector search using RRF")
    use_rerank: bool = Field(default=True, description="Score and filter candidates using Gemini reranker")
    use_grader: bool = Field(default=True, description="Grade relevance and rewrite query once if weak")
    use_router: bool = Field(default=True, description="Route between Docs, SQL, Both, or Web Search")
    use_web_fallback: bool = Field(default=True, description="Allow live web search for external/missing questions")
    rerank_threshold: float = Field(default=4.0, ge=0.0, le=10.0, description="Minimum reranker score to keep a chunk")


class SourceChunk(BaseModel):
    filename: str
    chunk_index: int
    score: float
    text: str
    bm25_score: float | None = None
    vector_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    rerank_reason: str | None = None
    matched_by: list[str] = Field(default_factory=list)


class TraceStep(BaseModel):
    node: str
    title: str
    status: str
    summary: str
    details: dict[str, Any] = Field(default_factory=dict)
    duration_ms: int = 0


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    model: str
    trace: list[TraceStep] = Field(default_factory=list)


class DeleteResponse(BaseModel):
    filename: str
    deleted_chunks: int
