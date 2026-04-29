"""
Query router — classifies the user's intent and extracts symbol hints.
"""
from __future__ import annotations

import re

# ── Intent patterns ───────────────────────────────────────────────────────────

_FLOW_PATTERNS = [
    r"\bhow does .+ start\b",
    r"\bwhat happens (after|when|if)\b",
    r"\btrace\b",
    r"\bexecution flow\b",
    r"\bflow of\b",
    r"\bcall chain\b",
    r"\bentry point\b",
    r"\bstarting point\b",
    r"\bhow (does|do) .+ work\b",
    r"\bwhat (does|do) .+ do\b",
    r"\bwalk me through\b",
    r"\bstep by step\b",
]

_IMPACT_PATTERNS = [
    r"\bwhat (happens|breaks|changes) if\b",
    r"\bimpact of\b",
    r"\bdepends on\b",
    r"\bdependents? of\b",
    r"\bwhat (uses|calls|depends on)\b",
    r"\bwhat would break\b",
    r"\beffect of (changing|modifying|removing)\b",
    r"\bif i (change|modify|remove|delete)\b",
    r"\bwhat relies on\b",
]

_ONBOARDING_PATTERNS = [
    r"\bhow do i (use|add|implement|create|start|extend)\b",
    r"\bwhere (should i|do i) start\b",
    r"\bwhere (to|should) i (read|look|begin)\b",
    r"\bhow to (use|get started|contribute)\b",
    r"\bonboarding\b",
    r"\bnew (feature|functionality)\b",
    r"\bguide\b",
    r"\btutorial\b",
    r"\bwhere is .+ defined\b",
    r"\bwhere .+ (is|are) (defined|implemented|located)\b",
]

_STRUCTURAL_PATTERNS = [
    r"\bwhat is\b",
    r"\bwhat are\b",
    r"\bwhat does .+(class|struct|type|module|interface)\b",
    r"\bstructure of\b",
    r"\bcomponents\b",
    r"\barchitecture\b",
    r"\boverview\b",
    r"\blist (all|the)\b",
    r"\bshow (me )?(all|the)\b",
    r"\bsummary\b",
    r"\bdescribe\b",
]


def _matches(text: str, patterns: list[str]) -> bool:
    ltext = text.lower()
    return any(re.search(p, ltext) for p in patterns)


# ── Symbol extraction ─────────────────────────────────────────────────────────

# Words that look like code identifiers (snake_case, CamelCase, mixed)
_IDENT_RE = re.compile(r"\b([A-Z][a-zA-Z0-9_]*|[a-z][a-z0-9]*_[a-z0-9_]*)\b")

_STOP_WORDS = {
    "what", "does", "how", "when", "where", "which", "who", "why",
    "the", "this", "that", "these", "those", "then", "after",
    "if", "and", "or", "of", "to", "in", "with", "from", "for",
    "can", "will", "would", "should", "could", "is", "are", "do",
    "my", "all", "any", "new", "add", "use", "get", "set",
    "main", "init", "start", "read", "write",  # too generic
    "code", "file", "function", "class", "module", "struct", "method",
    "program", "project", "codebase", "changes", "change", "modify",
    "break", "impact", "effect", "depend", "depends",
}


def extract_symbol_hints(query: str, known_symbols: set[str]) -> list[str]:
    """
    Extract likely code symbol names from the query.
    Prefers exact matches against known_symbols; falls back to
    identifier-shaped words.
    """
    hints: list[str] = []
    q_lower = query.lower()

    # Exact match against known symbols (case-insensitive)
    for sym in known_symbols:
        if re.search(r"\b" + re.escape(sym) + r"\b", q_lower, re.IGNORECASE):
            hints.append(sym)

    if hints:
        return hints

    # Fallback: identifier-shaped tokens
    for m in _IDENT_RE.finditer(query):
        word = m.group(1)
        if word.lower() not in _STOP_WORDS and len(word) > 2:
            hints.append(word)

    return list(dict.fromkeys(hints))  # deduplicate


# ── Public API ────────────────────────────────────────────────────────────────

def route_query(query: str, known_symbols: set[str] | None = None) -> dict:
    """
    Returns:
      {
        "mode":  "flow" | "impact" | "structural" | "onboarding" | "general",
        "symbol_hints": [list of symbol names found in the query],
      }
    """
    known_symbols = known_symbols or set()
    hints = extract_symbol_hints(query, known_symbols)

    if _matches(query, _IMPACT_PATTERNS):
        mode = "impact"
    elif _matches(query, _FLOW_PATTERNS):
        mode = "flow"
    elif _matches(query, _ONBOARDING_PATTERNS):
        mode = "onboarding"
    elif _matches(query, _STRUCTURAL_PATTERNS):
        mode = "structural"
    else:
        mode = "general"

    return {"mode": mode, "symbol_hints": hints}
