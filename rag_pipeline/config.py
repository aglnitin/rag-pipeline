"""Environment-driven configuration for the RAG pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parent.parent


def _env_path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    return Path(value) if value else default


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    tickets_path: Path
    persist_directory: Path
    collection_name: str
    embedding_model: str
    chat_model: str
    temperature: float
    request_timeout: int
    max_retries: int
    chunk_size: int
    chunk_overlap: int
    retriever_k: int
    vector_weight: float
    keyword_weight: float
    min_relevance_score: float


def get_settings() -> Settings:
    return Settings(
        tickets_path=_env_path("TICKETS_PATH", REPO_ROOT / "data" / "tickets.json"),
        persist_directory=_env_path("CHROMA_PERSIST_DIR", REPO_ROOT / "storage" / "chroma"),
        collection_name=os.getenv("CHROMA_COLLECTION", "support_tickets"),
        embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        temperature=_env_float("LLM_TEMPERATURE", 0.0),
        request_timeout=_env_int("LLM_TIMEOUT", 60),
        max_retries=_env_int("LLM_MAX_RETRIES", 3),
        chunk_size=_env_int("CHUNK_SIZE", 800),
        chunk_overlap=_env_int("CHUNK_OVERLAP", 100),
        retriever_k=_env_int("RETRIEVER_K", 3),
        vector_weight=_env_float("HYBRID_VECTOR_WEIGHT", 0.6),
        keyword_weight=_env_float("HYBRID_KEYWORD_WEIGHT", 0.4),
        min_relevance_score=_env_float("MIN_RELEVANCE_SCORE", 0.5),
    )
