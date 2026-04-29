"""
Rich-based display helpers for the REPL.
"""
from __future__ import annotations

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from rich import box

console = Console()


def print_banner() -> None:
    banner = Text()
    banner.append("  ██████╗  █████╗  ██████╗      \n", style="bold bright_cyan")
    banner.append("  ██╔══██╗██╔══██╗██╔════╝      \n", style="bold bright_cyan")
    banner.append("  ██████╔╝███████║██║  ███╗     \n", style="bold cyan")
    banner.append("  ██╔══██╗██╔══██║██║   ██║     \n", style="bold cyan")
    banner.append("  ██║  ██║██║  ██║╚██████╔╝     \n", style="bold blue")
    banner.append("  ╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝      \n", style="bold blue")
    banner.append("  RAG Code Analyzer  v1.0\n", style="bold bright_white")
    banner.append("  Type your question · 'help' · 'quit'\n", style="dim")
    console.print(
        Panel(banner, border_style="bright_cyan", expand=False, padding=(0, 2))
    )


def print_welcome(path: str, stats: dict) -> None:
    kinds = stats.get("by_kind", {})
    table = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
    table.add_column("Label", style="dim")
    table.add_column("Value", style="bold bright_white")
    table.add_row("📁 Path", path)
    table.add_row("🤖 Model", stats.get("llm_model", "—"))
    table.add_row("🔷 Functions", str(kinds.get("function", 0)))
    table.add_row("🟦 Classes", str(kinds.get("class", 0)))
    table.add_row("🔗 Call edges", str(stats.get("total_edges", 0)))
    table.add_row("📦 Chunks", str(stats.get("chunks", 0)))
    console.print(
        Panel(table, title="[bold green]✓ Indexed[/bold green]",
              border_style="green", expand=False)
    )


def print_thinking(mode: str, hints: list[str]) -> None:
    mode_emoji = {
        "flow": "🔀",
        "impact": "💥",
        "structural": "🏗️",
        "onboarding": "🗺️",
        "general": "🔍",
    }.get(mode, "🔍")
    hint_str = ", ".join(hints) if hints else "—"
    console.print(
        f"  {mode_emoji} [dim]Mode:[/dim] [bold]{mode}[/bold]  "
        f"[dim]Symbols:[/dim] [cyan]{hint_str}[/cyan]",
        highlight=False,
    )


def print_answer(text: str) -> None:
    console.print(
        Panel(
            Markdown(text),
            title="[bold bright_cyan]Answer[/bold bright_cyan]",
            border_style="bright_cyan",
            padding=(1, 2),
        )
    )


def print_raw_context(context: dict) -> None:
    """Debug: show what was retrieved without LLM."""
    syms = context.get("graph_symbols", [])
    chunks = context.get("semantic_chunks", [])
    edges = context.get("graph_edges", [])

    if syms:
        table = Table(title="Graph Symbols", box=box.SIMPLE_HEAD, show_lines=False)
        table.add_column("Kind", style="cyan", width=10)
        table.add_column("Name", style="bold")
        table.add_column("File", style="dim")
        table.add_column("Lines", style="dim", width=10)
        for s in syms[:20]:
            table.add_row(
                s.get("kind", "?"),
                s.get("name", "?"),
                _short_path(s.get("file", "")),
                f"{s.get('start_line','?')}–{s.get('end_line','?')}",
            )
        console.print(table)

    if edges:
        console.print("[dim]Call edges:[/dim]")
        for e in edges[:10]:
            console.print(f"  [cyan]→[/cyan] {e}")

    if chunks:
        for c in chunks[:3]:
            lang = c.get("language", "text")
            console.print(
                Syntax(
                    c.get("content", ""),
                    lang,
                    theme="monokai",
                    line_numbers=True,
                    start_line=c.get("start_line", 1),
                )
            )


def print_help() -> None:
    help_text = """\
## RAG Code Analyzer — Help

**Ask anything in natural language:**

| Query Type | Examples |
|---|---|
| **Execution flow** | `how does this program start?`, `what happens after init?` |
| **Impact analysis** | `what breaks if I change Buffer?`, `what depends on write_buffer?` |
| **Structural** | `what does Buffer do?`, `what are the main components?` |
| **Onboarding** | `how do I add a new feature?`, `where should I start reading?` |

**Special commands:**
- `help` — show this message
- `stats` — show codebase statistics
- `symbols` — list all indexed symbols
- `reindex` — re-index the current project
- `quit` / `exit` — exit the analyzer

**Switching models** (restart with `--model`):
```
rag --model ollama/llama3 .
rag --model gemini/gemini-2.0-flash .
rag --model gpt-4o-mini .
rag --model groq/llama3-70b-8192 .
rag --model anthropic/claude-3-haiku-20240307 .
```
"""
    console.print(Markdown(help_text))


def print_error(msg: str) -> None:
    console.print(f"[bold red]✗[/bold red] {msg}")


def print_info(msg: str) -> None:
    console.print(f"[dim cyan]ℹ[/dim cyan] {msg}")


def make_progress() -> Progress:
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
        transient=True,
    )


def _short_path(path: str, max_len: int = 40) -> str:
    if len(path) <= max_len:
        return path
    return "…" + path[-(max_len - 1):]
