"""Application settings loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    gateway_base_url: str = field(default_factory=lambda: os.getenv("ASKDATA_GATEWAY_URL", "http://127.0.0.1:8000/v1"))
    model: str = field(default_factory=lambda: os.getenv("ASKDATA_MODEL", "auto"))
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("ASKDATA_DATA_DIR", PROJECT_ROOT / "data" / "datasets")))
    max_upload_mb: int = field(default_factory=lambda: _env_int("ASKDATA_MAX_UPLOAD_MB", 5))
    query_timeout_ms: int = field(default_factory=lambda: _env_int("ASKDATA_QUERY_TIMEOUT_MS", 2000))
    max_result_rows: int = field(default_factory=lambda: _env_int("ASKDATA_MAX_RESULT_ROWS", 200))
    max_question_chars: int = 2000
    max_upload_rows: int = 250_000
    sample_rows: int = 4
    max_history_turns: int = 3
    llm_timeout_s: float = field(default_factory=lambda: float(os.getenv("ASKDATA_LLM_TIMEOUT_S", "180")))
    max_document_bytes: int = 1_000_000
    max_documents_per_dataset: int = 25
    rag_chunk_chars: int = 700
    rag_chunk_overlap: int = 100
    embedding_model: str = field(default_factory=lambda: os.getenv("ASKDATA_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))
    sandbox_image: str = field(default_factory=lambda: os.getenv("ASKDATA_SANDBOX_IMAGE", "askdata-sandbox:py312"))
    sandbox_timeout_s: float = field(default_factory=lambda: float(os.getenv("ASKDATA_SANDBOX_TIMEOUT_S", "10")))

    def __post_init__(self) -> None:
        if self.max_upload_mb < 1 or self.max_upload_mb > 100:
            raise ValueError("ASKDATA_MAX_UPLOAD_MB must be between 1 and 100")
        if self.query_timeout_ms < 100 or self.query_timeout_ms > 30000:
            raise ValueError("ASKDATA_QUERY_TIMEOUT_MS must be between 100 and 30000")
        if self.max_result_rows < 1 or self.max_result_rows > 5000:
            raise ValueError("ASKDATA_MAX_RESULT_ROWS must be between 1 and 5000")

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @classmethod
    def from_env(cls) -> Settings:
        return cls()
