"""Central configuration loaded from backend/.env."""

from pathlib import Path
import os

from dotenv import load_dotenv

# Base folder is backend/
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables from backend/.env if present
load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash").strip()
GEMINI_HELPER_MODEL: str = os.getenv("GEMINI_HELPER_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_EMBEDDING_MODEL: str = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip()
EMBEDDING_DIMENSIONS: int = int(os.getenv("EMBEDDING_DIMENSIONS", "768"))

CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "150"))
DEFAULT_TOP_K: int = int(os.getenv("DEFAULT_TOP_K", "4"))

ALLOWED_ORIGINS: list[str] = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    if origin.strip()
]

# Local persistent folder for ChromaDB vectors (swap for cloud DB on deploy)
CHROMA_DIR: Path = BASE_DIR / "chroma_db"
UPLOADS_DIR: Path = BASE_DIR / "uploads"
COLLECTION_NAME: str = "rag_documents"

# Supported text & multimodal image extensions (Gemini Vision extracts text/tables/charts from images)
ALLOWED_TEXT_EXTENSIONS: set[str] = {".txt", ".md"}
ALLOWED_IMAGE_EXTENSIONS: set[str] = {".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_EXTENSIONS: set[str] = ALLOWED_TEXT_EXTENSIONS | ALLOWED_IMAGE_EXTENSIONS
IMAGE_MIME_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}
MAX_FILE_SIZE_BYTES: int = 5 * 1024 * 1024  # 5 MB limit


def is_api_key_configured() -> bool:
    """Return True if a real-looking Gemini API key is set."""
    return bool(GEMINI_API_KEY) and GEMINI_API_KEY != "your_gemini_api_key_here"
