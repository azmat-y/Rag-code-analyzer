"""
Configuration for RAG Code Analyzer.
"""
from __future__ import annotations

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Config:
    # ── LLM (via LiteLLM) ────────────────────────────────────────────────────
    # Model string encodes provider + model name, e.g.:
    #   gemini/gemini-2.0-flash  · ollama/llama3  · gpt-4o-mini
    #   anthropic/claude-3-haiku-20240307  · groq/llama3-70b-8192
    llm_model: str = field(
        default_factory=lambda: os.environ.get("RAG_MODEL", "gemini/gemini-2.0-flash")
    )
    # Optional base URL override (e.g. http://localhost:1234/v1 for LM Studio)
    llm_api_base: str = field(
        default_factory=lambda: os.environ.get("RAG_API_BASE", "")
    )
    # API keys — LiteLLM also reads these from standard env vars automatically
    google_api_key: str = field(
        default_factory=lambda: os.environ.get("GOOGLE_API_KEY", "")
    )

    # ── Embedding ─────────────────────────────────────────────────────────────
    embedding_model: str = "all-MiniLM-L6-v2"

    # ── Vector store ─────────────────────────────────────────────────────────
    chroma_persist_dir: str = field(
        default_factory=lambda: str(
            Path.home() / ".cache" / "rag_analyzer" / "chroma"
        )
    )
    collection_name: str = "codebase"

    # ── Indexing ──────────────────────────────────────────────────────────────
    # Extensions → tree-sitter language name
    LANG_MAP: dict[str, str] = field(
        default_factory=lambda: {
            ".py": "python",
            ".js": "javascript",
            ".ts": "typescript",
            ".tsx": "tsx",
            ".jsx": "javascript",
            ".c": "c",
            ".h": "c",
            ".cpp": "cpp",
            ".cc": "cpp",
            ".cxx": "cpp",
            ".hpp": "cpp",
            ".rs": "rust",
            ".go": "go",
            ".java": "java",
        }
    )

    IGNORE_DIRS: set[str] = field(
        default_factory=lambda: {
            ".git",
            "__pycache__",
            "node_modules",
            ".venv",
            "venv",
            "env",
            "dist",
            "build",
            ".mypy_cache",
            ".pytest_cache",
            ".tox",
            "target",  # Rust
            "vendor",
        }
    )

    # How many characters of code to put in each chunk
    chunk_size: int = 1500
    chunk_overlap: int = 200

    # Retrieval
    top_k_semantic: int = 5
    top_k_graph: int = 10

    # Max context tokens to send to LLM (rough character estimate)
    max_context_chars: int = 12000


# Singleton
_config: Optional[Config] = None


def get_config() -> Config:
    global _config
    if _config is None:
        _config = Config()
    return _config
