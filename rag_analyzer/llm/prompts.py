"""
Prompt templates for different query modes.
"""
from __future__ import annotations

from rag_analyzer.config import get_config


def _format_graph_symbols(symbols: list[dict], max_chars: int = 4000) -> str:
    lines = []
    total = 0
    for s in symbols:
        entry = (
            f"[{s.get('kind','?').upper()}] {s.get('name','?')}  "
            f"({s.get('file','?')}:{s.get('start_line','?')}-{s.get('end_line','?')})"
        )
        if s.get("docstring"):
            entry += f"\n  Docstring: {s['docstring'][:200]}"
        lines.append(entry)
        total += len(entry)
        if total >= max_chars:
            lines.append("... (truncated)")
            break
    return "\n".join(lines) if lines else "(none)"


def _format_semantic_chunks(chunks: list[dict], max_chars: int = 6000) -> str:
    parts = []
    total = 0
    for c in chunks:
        lang = c.get("language", "")
        file = c.get("file", "?")
        sl = c.get("start_line", "?")
        el = c.get("end_line", "?")
        content = c.get("content", "")
        header = f"# {file}  lines {sl}-{el}\n"
        block = f"```{lang}\n{content}\n```\n"
        entry = header + block
        if total + len(entry) > max_chars:
            remaining = max_chars - total
            entry = header + f"```{lang}\n{content[:remaining]}\n... (truncated)\n```\n"
            parts.append(entry)
            break
        parts.append(entry)
        total += len(entry)
    return "\n".join(parts) if parts else "(no code retrieved)"


def _format_edges(edges: list[str]) -> str:
    return "\n".join(f"  • {e}" for e in edges) if edges else "(none)"


# ── Master prompt builder ─────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are an expert code analyst assistant embedded in a RAG-based code understanding tool.
You have access to:
  1. Structural context from a call graph (symbols, call edges, dependencies).
  2. Relevant code snippets retrieved via semantic search.

Rules:
- Ground EVERY claim in the retrieved code or structural context provided.
- Do NOT hallucinate code, function names, or relationships.
- Be precise and concise. Use markdown formatting.
- When referencing code, mention the file and line range.
- If you cannot determine something from the context, say so explicitly.
"""


def build_prompt(
    query: str,
    mode: str,
    context: dict,
    graph_stats: dict | None = None,
) -> str:
    cfg = get_config()

    graph_syms_text = _format_graph_symbols(
        context.get("graph_symbols", []),
        max_chars=cfg.max_context_chars // 3,
    )
    semantic_text = _format_semantic_chunks(
        context.get("semantic_chunks", []),
        max_chars=cfg.max_context_chars * 2 // 3,
    )
    edges_text = _format_edges(context.get("graph_edges", []))

    stats_text = ""
    if graph_stats:
        kinds = graph_stats.get("by_kind", {})
        stats_text = (
            f"Codebase: {kinds.get('function', 0)} functions, "
            f"{kinds.get('class', 0)} classes, "
            f"{graph_stats.get('total_edges', 0)} call edges.\n\n"
        )

    mode_instructions = {
        "flow": (
            "Trace the execution flow step-by-step. "
            "Start from the entry/requested function and follow the call graph. "
            "Explain what each called function does in sequence."
        ),
        "impact": (
            "Identify and explain which parts of the codebase depend on the "
            "mentioned symbol. List them clearly. "
            "Assess what could break if the symbol changes."
        ),
        "structural": (
            "Explain the structure and purpose of the symbol(s). "
            "Describe their relationships (callers, callees, fields). "
            "Be precise about what exists in the code."
        ),
        "onboarding": (
            "Help the user understand how to work with or navigate this codebase. "
            "Identify entry points, explain high-level architecture, "
            "and provide actionable guidance."
        ),
        "general": (
            "Answer the user's question using the provided structural and code context. "
            "Be thorough but grounded."
        ),
    }.get(mode, "Answer the question using the provided context.")

    prompt = f"""{SYSTEM_PROMPT}

{stats_text}## Task
{mode_instructions}

## User Question
{query}

## Structural Context (Call Graph)
### Symbols
{graph_syms_text}

### Call Relationships
{edges_text}

## Code Context (Semantic Retrieval)
{semantic_text}

## Answer
"""
    return prompt
