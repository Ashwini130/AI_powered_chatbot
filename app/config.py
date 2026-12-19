from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / "..env")
load_dotenv(_PROJECT_ROOT / ".env")


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _parse_float(value: str | None, default: float) -> float:
    if value is None:
        return default
    return float(value.strip())


@dataclass
class Settings:
    llm_provider: str
    embedding_provider: str
    vector_store_provider: str
    bootstrap_data_dir: str | None
    chunk_size: int
    chunk_overlap: int
    top_k: int
    mcp_filesystem_enabled: bool
    mcp_allowed_roots: list[str]
    mcp_runtime_max_files: int
    mcp_runtime_max_chars_per_file: int
    mcp_ingestion_max_files: int
    mcp_ingestion_max_chars_per_file: int
    firecrawl_enabled: bool
    firecrawl_api_key: str | None
    firecrawl_base_url: str
    firecrawl_top_k: int
    firecrawl_max_chars_per_result: int
    firecrawl_allowed_domains: list[str]
    firecrawl_min_faiss_score: float
    hf_embed_model: str = "BAAI/bge-small-en-v1.5"
    hf_embed_device: str = "cpu"
    hf_llm_model: str = "microsoft/Phi-3-mini-4k-instruct"
    hf_llm_max_new_tokens: int = 400
    hf_api_token: str | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            llm_provider=os.getenv("LLM_PROVIDER", "hf_api").strip().lower(),
            embedding_provider=os.getenv("EMBEDDING_PROVIDER", "hf").strip().lower(),
            vector_store_provider=os.getenv("VECTOR_STORE", "faiss").strip().lower(),
            bootstrap_data_dir=os.getenv("BOOTSTRAP_DATA_DIR", "data"),
            chunk_size=int(os.getenv("CHUNK_SIZE", "350")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "60")),
            top_k=int(os.getenv("TOP_K", "5")),
            mcp_filesystem_enabled=_parse_bool(os.getenv("MCP_FILESYSTEM_ENABLED"), default=False),
            mcp_allowed_roots=_parse_csv(os.getenv("MCP_ALLOWED_ROOTS", "")),
            mcp_runtime_max_files=int(os.getenv("MCP_RUNTIME_MAX_FILES", "3")),
            mcp_runtime_max_chars_per_file=int(os.getenv("MCP_RUNTIME_MAX_CHARS_PER_FILE", "2200")),
            mcp_ingestion_max_files=int(os.getenv("MCP_INGESTION_MAX_FILES", "40")),
            mcp_ingestion_max_chars_per_file=int(os.getenv("MCP_INGESTION_MAX_CHARS_PER_FILE", "200000")),
            firecrawl_enabled=_parse_bool(os.getenv("FIRECRAWL_ENABLED"), default=False),
            firecrawl_api_key=(os.getenv("FIRECRAWL_API_KEY") or "").strip() or None,
            firecrawl_base_url=os.getenv("FIRECRAWL_BASE_URL", "https://api.firecrawl.dev").strip(),
            firecrawl_top_k=int(os.getenv("FIRECRAWL_TOP_K", "3")),
            firecrawl_max_chars_per_result=int(os.getenv("FIRECRAWL_MAX_CHARS_PER_RESULT", "2200")),
            firecrawl_allowed_domains=_parse_csv(os.getenv("FIRECRAWL_ALLOWED_DOMAINS", "")),
            firecrawl_min_faiss_score=_parse_float(os.getenv("FIRECRAWL_MIN_FAISS_SCORE", "0.55"), default=0.55),
            hf_embed_model=os.getenv("HF_EMBED_MODEL", "intfloat/e5-small-v2").strip(),
            hf_embed_device=os.getenv("HF_EMBED_DEVICE", "cpu").strip().lower(),
            hf_llm_model=os.getenv("HF_LLM_MODEL", "microsoft/Phi-3-mini-4k-instruct").strip(),
            hf_llm_max_new_tokens=int(os.getenv("HF_LLM_MAX_NEW_TOKENS", "400")),
            hf_api_token=(os.getenv("HF_API_TOKEN") or os.getenv("HF_TOKEN") or "").strip() or None,
        )
