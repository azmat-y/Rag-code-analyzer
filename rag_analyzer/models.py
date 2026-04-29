"""
Code symbol data model — the shared vocabulary for the entire system.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CodeSymbol:
    """Represents a single extracted code symbol (function, class, struct, …)."""

    name: str
    kind: str  # "function" | "class" | "struct" | "method" | "variable"
    file: str
    start_line: int
    end_line: int
    source: str          # raw source text of this symbol
    language: str
    docstring: Optional[str] = None
    calls: list[str] = field(default_factory=list)    # names of symbols this calls
    parent: Optional[str] = None  # e.g. class name for methods


@dataclass
class CodeChunk:
    """A chunk of code stored in the vector store."""

    chunk_id: str
    file: str
    start_line: int
    end_line: int
    content: str
    language: str
    symbol_names: list[str] = field(default_factory=list)
