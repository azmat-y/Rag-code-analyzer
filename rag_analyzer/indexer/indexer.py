"""
Top-level indexer: orchestrates walking → parsing → graph building → chunking.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable, Optional

from rag_analyzer.config import get_config
from rag_analyzer.models import CodeSymbol, CodeChunk
from rag_analyzer.indexer.walker import iter_source_files
from rag_analyzer.indexer.parser import parse_file
from rag_analyzer.indexer.graph import CodeGraph


def _chunk_source(
    file: str,
    content: str,
    language: str,
    symbols: list[CodeSymbol],
    chunk_size: int,
    overlap: int,
) -> list[CodeChunk]:
    """
    Split file source into overlapping chunks aligned to symbol boundaries
    where possible.  Falls back to sliding-window if no symbols found.
    """
    chunks: list[CodeChunk] = []

    if symbols:
        # One chunk per symbol
        for sym in symbols:
            lines = content.splitlines()
            sym_lines = lines[sym.start_line - 1 : sym.end_line]
            sym_text = "\n".join(sym_lines)
            # Slide over the symbol if it's very large
            if len(sym_text) <= chunk_size:
                chunk_id = hashlib.md5(
                    f"{file}:{sym.start_line}:{sym.end_line}".encode()
                ).hexdigest()[:12]
                chunks.append(
                    CodeChunk(
                        chunk_id=chunk_id,
                        file=file,
                        start_line=sym.start_line,
                        end_line=sym.end_line,
                        content=sym_text,
                        language=language,
                        symbol_names=[sym.name],
                    )
                )
            else:
                # Slide within the large symbol
                chars = sym_text
                pos = 0
                while pos < len(chars):
                    chunk = chars[pos : pos + chunk_size]
                    chunk_id = hashlib.md5(
                        f"{file}:{sym.start_line}:{pos}".encode()
                    ).hexdigest()[:12]
                    chunks.append(
                        CodeChunk(
                            chunk_id=chunk_id,
                            file=file,
                            start_line=sym.start_line,
                            end_line=sym.end_line,
                            content=chunk,
                            language=language,
                            symbol_names=[sym.name],
                        )
                    )
                    pos += chunk_size - overlap
    else:
        # Fallback: sliding window over raw text
        lines = content.splitlines(keepends=True)
        pos = 0
        line_no = 1
        while pos < len(content):
            end = pos + chunk_size
            chunk = content[pos:end]
            # Count lines for metadata
            num_lines = chunk.count("\n")
            chunk_id = hashlib.md5(f"{file}:{pos}".encode()).hexdigest()[:12]
            chunks.append(
                CodeChunk(
                    chunk_id=chunk_id,
                    file=file,
                    start_line=line_no,
                    end_line=line_no + num_lines,
                    content=chunk,
                    language=language,
                    symbol_names=[],
                )
            )
            line_no += num_lines
            pos += chunk_size - overlap

    return chunks


class Indexer:
    """
    Main entry point for indexing a codebase.

    Usage::

        indexer = Indexer()
        graph, chunks = indexer.index("/path/to/project", progress_cb=print)
    """

    def index(
        self,
        root: str | Path,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> tuple[CodeGraph, list[CodeChunk]]:
        cfg = get_config()
        graph = CodeGraph()
        all_chunks: list[CodeChunk] = []

        files = list(iter_source_files(root))
        total = len(files)

        for i, (file_path, lang) in enumerate(files):
            if progress_cb:
                progress_cb(f"[{i+1}/{total}] Parsing {file_path.name} ({lang})")

            symbols = parse_file(file_path, lang)
            graph.add_symbols(symbols)

            try:
                content = file_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue

            chunks = _chunk_source(
                str(file_path),
                content,
                lang,
                symbols,
                cfg.chunk_size,
                cfg.chunk_overlap,
            )
            all_chunks.extend(chunks)

        return graph, all_chunks
