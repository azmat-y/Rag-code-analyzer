"""
Interactive REPL loop using prompt_toolkit.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Optional

from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from prompt_toolkit.styles import Style
from prompt_toolkit.formatted_text import HTML
from rich.console import Console

from rag_analyzer.config import get_config
from rag_analyzer.indexer.indexer import Indexer
from rag_analyzer.retrieval.embedder import embed_texts
from rag_analyzer.retrieval.store import VectorStore
from rag_analyzer.retrieval.retriever import HybridRetriever
from rag_analyzer.llm.client import LLMClient
from rag_analyzer.llm.prompts import build_prompt
from rag_analyzer.analysis.query_router import route_query
from rag_analyzer.cli import display

console = Console()

_PROMPT_STYLE = Style.from_dict({
    "prompt": "bold ansicyan",
    "rprompt": "dim",
})


class REPL:
    """Main interactive loop."""

    def __init__(self, project_path: str, reindex: bool = False) -> None:
        self._path = Path(project_path).resolve()
        self._reindex = reindex
        self._graph = None
        self._store: Optional[VectorStore] = None
        self._retriever: Optional[HybridRetriever] = None
        self._llm = LLMClient()
        self._known_symbols: set[str] = set()
        self._stats: dict = {}
        self._chunk_count: int = 0

    # ── Indexing ──────────────────────────────────────────────────────────────

    def _do_index(self) -> None:
        cfg = get_config()

        display.print_info(f"Scanning [bold]{self._path}[/bold]…")
        t0 = time.perf_counter()

        indexer = Indexer()
        progress_lines: list[str] = []

        with display.make_progress() as prog:
            task = prog.add_task("Parsing files…", total=None)
            graph, chunks = indexer.index(
                self._path,
                progress_cb=lambda msg: prog.update(task, description=msg),
            )

        elapsed = time.perf_counter() - t0
        display.print_info(f"Parsed in [bold]{elapsed:.1f}s[/bold]")

        # Embed + store
        self._store = VectorStore()
        if self._reindex:
            self._store.clear()

        if self._store.count() == 0 or self._reindex:
            display.print_info(f"Embedding [bold]{len(chunks)}[/bold] chunks…")
            t1 = time.perf_counter()

            texts = [c.content for c in chunks]
            with display.make_progress() as prog:
                task = prog.add_task("Embedding…", total=None)
                embeddings = embed_texts(texts, cfg.embedding_model)

            self._store.add_chunks(chunks, embeddings)
            display.print_info(
                f"Embedded in [bold]{time.perf_counter()-t1:.1f}s[/bold]"
            )
        else:
            display.print_info(
                f"Using cached vector store ({self._store.count()} chunks)"
            )

        self._graph = graph
        self._chunk_count = len(chunks)
        self._known_symbols = {
            d["name"]
            for d in graph.all_symbols()
            if d.get("name")
        }
        self._retriever = HybridRetriever(graph, self._store)

        self._stats = graph.stats()
        self._stats["chunks"] = len(chunks)
        self._stats["llm_model"] = cfg.llm_model

        display.print_welcome(str(self._path), self._stats)

    # ── Command handling ──────────────────────────────────────────────────────

    def _handle_command(self, text: str) -> bool:
        """Return True if it was a special command (not a query)."""
        lower = text.strip().lower()

        if lower in ("quit", "exit", "q"):
            console.print("[dim]Goodbye.[/dim]")
            sys.exit(0)

        if lower == "help":
            display.print_help()
            return True

        if lower == "stats":
            self._show_stats()
            return True

        if lower == "symbols":
            self._show_symbols()
            return True

        if lower == "reindex":
            self._reindex = True
            self._do_index()
            return True

        return False

    def _show_stats(self) -> None:
        from rich.table import Table
        from rich import box

        t = Table(title="Codebase Statistics", box=box.ROUNDED)
        t.add_column("Metric", style="cyan")
        t.add_column("Value", style="bold bright_white")
        t.add_row("Project path", str(self._path))
        t.add_row("LLM model", self._stats.get("llm_model", "?"))
        t.add_row("Functions", str(self._stats.get("by_kind", {}).get("function", 0)))
        t.add_row("Classes/Structs", str(self._stats.get("by_kind", {}).get("class", 0)))
        t.add_row("Call edges", str(self._stats.get("total_edges", 0)))
        t.add_row("Chunks in vector store", str(self._stats.get("chunks", 0)))
        console.print(t)

    def _show_symbols(self) -> None:
        from rich.table import Table
        from rich import box

        all_syms = self._graph.all_symbols() if self._graph else []
        t = Table(title=f"Indexed Symbols ({len(all_syms)})", box=box.SIMPLE_HEAD)
        t.add_column("Kind", style="cyan", width=12)
        t.add_column("Name", style="bold")
        t.add_column("File", style="dim")
        t.add_column("Lines", style="dim", width=10)

        for s in sorted(all_syms, key=lambda x: (x.get("kind", ""), x.get("name", ""))):
            t.add_row(
                s.get("kind", "?"),
                s.get("name", "?"),
                display._short_path(s.get("file", "")),
                f"{s.get('start_line','?')}–{s.get('end_line','?')}",
            )
        console.print(t)

    # ── Query handling ────────────────────────────────────────────────────────

    def _answer_query(self, query: str) -> None:
        if self._retriever is None:
            display.print_error("Project not indexed. Run 'reindex' first.")
            return

        # Route
        routing = route_query(query, self._known_symbols)
        mode = routing["mode"]
        hints = routing["symbol_hints"]
        display.print_thinking(mode, hints)

        # Retrieve
        context = self._retriever.retrieve(query, symbol_hints=hints, mode=mode)

        # Build prompt and call LLM
        prompt = build_prompt(query, mode, context, self._stats)

        if self._llm.is_configured():
            with display.make_progress() as prog:
                task = prog.add_task("Thinking…", total=None)
                answer = self._llm.generate(prompt)
        else:
            # LiteLLM not importable — show raw context
            display.print_raw_context(context)
            answer = (
                "⚠️  **LiteLLM not available** — showing raw retrieved context above.\n\n"
                "Run: `pip install litellm`"
            )

        display.print_answer(answer)

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(self) -> None:
        display.print_banner()

        try:
            self._do_index()
        except KeyboardInterrupt:
            console.print("\n[dim]Interrupted.[/dim]")
            return
        except Exception as e:
            display.print_error(f"Indexing failed: {e}")
            import traceback; traceback.print_exc()
            return

        history_file = Path.home() / ".cache" / "rag_analyzer" / "history"
        history_file.parent.mkdir(parents=True, exist_ok=True)

        session: PromptSession = PromptSession(
            history=FileHistory(str(history_file)),
            style=_PROMPT_STYLE,
        )

        while True:
            try:
                raw = session.prompt(HTML("<prompt>❯ </prompt>"))
                text = raw.strip()
                if not text:
                    continue
                if self._handle_command(text):
                    continue
                self._answer_query(text)
            except KeyboardInterrupt:
                console.print("")
                continue
            except EOFError:
                console.print("[dim]Goodbye.[/dim]")
                break
