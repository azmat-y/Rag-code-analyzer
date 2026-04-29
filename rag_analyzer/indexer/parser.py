"""
Multi-language AST parser using tree-sitter.
Returns lists of CodeSymbol objects for each file.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import tree_sitter_python
import tree_sitter_javascript
import tree_sitter_typescript
import tree_sitter_c
import tree_sitter_cpp
import tree_sitter_rust
import tree_sitter_go
import tree_sitter_java
from tree_sitter import Language, Parser, Node

from rag_analyzer.models import CodeSymbol

# ── Build language objects ────────────────────────────────────────────────────

_TS_LANGS: dict[str, Language] = {
    "python":     Language(tree_sitter_python.language()),
    "javascript": Language(tree_sitter_javascript.language()),
    "typescript": Language(tree_sitter_typescript.language_typescript()),
    "tsx":        Language(tree_sitter_typescript.language_tsx()),
    "c":          Language(tree_sitter_c.language()),
    "cpp":        Language(tree_sitter_cpp.language()),
    "rust":       Language(tree_sitter_rust.language()),
    "go":         Language(tree_sitter_go.language()),
    "java":       Language(tree_sitter_java.language()),
}

_PARSERS: dict[str, Parser] = {}


def _get_parser(lang: str) -> Optional[Parser]:
    if lang not in _TS_LANGS:
        return None
    if lang not in _PARSERS:
        p = Parser(_TS_LANGS[lang])
        _PARSERS[lang] = p
    return _PARSERS[lang]


# ── Node type sets per language ───────────────────────────────────────────────

# Nodes whose text gives the symbol name (identifier child)
_FUNC_NODES: dict[str, set[str]] = {
    "python":     {"function_definition", "async_function_def"},
    "javascript": {"function_declaration", "arrow_function", "function_expression",
                   "method_definition"},
    "typescript": {"function_declaration", "arrow_function", "function_expression",
                   "method_definition"},
    "tsx":        {"function_declaration", "arrow_function", "function_expression",
                   "method_definition"},
    "c":          {"function_definition"},
    "cpp":        {"function_definition"},
    "rust":       {"function_item"},
    "go":         {"function_declaration", "method_declaration"},
    "java":       {"method_declaration", "constructor_declaration"},
}

_CLASS_NODES: dict[str, set[str]] = {
    "python":     {"class_definition"},
    "javascript": {"class_declaration", "class_expression"},
    "typescript": {"class_declaration", "class_expression", "interface_declaration"},
    "tsx":        {"class_declaration", "class_expression", "interface_declaration"},
    "c":          {"struct_specifier"},
    "cpp":        {"struct_specifier", "class_specifier"},
    "rust":       {"struct_item", "impl_item", "trait_item", "enum_item"},
    "go":         {"type_declaration"},
    "java":       {"class_declaration", "interface_declaration"},
}

_CALL_NODES: dict[str, str] = {
    "python":     "call",
    "javascript": "call_expression",
    "typescript": "call_expression",
    "tsx":        "call_expression",
    "c":          "call_expression",
    "cpp":        "call_expression",
    "rust":       "call_expression",
    "go":         "call_expression",
    "java":       "method_invocation",
}


# ── Helper: get name from node ────────────────────────────────────────────────

def _name_of(node: Node, src: bytes) -> Optional[str]:
    """Try to extract an identifier name from a declaration node."""
    # Most languages have a child called 'name' or first identifier
    for child in node.children:
        if child.type in ("identifier", "name", "property_identifier",
                          "type_identifier"):
            return src[child.start_byte:child.end_byte].decode("utf-8", errors="replace")
    return None


def _collect_calls(node: Node, src: bytes, call_type: str) -> list[str]:
    """Recursively collect all function call names within *node*."""
    results: list[str] = []
    if node.type == call_type:
        func_node = node.child_by_field_name("function")
        if func_node is None and node.children:
            func_node = node.children[0]
        if func_node is not None:
            raw = src[func_node.start_byte:func_node.end_byte].decode(
                "utf-8", errors="replace"
            )
            # Strip member access: foo.bar → bar, self.foo → foo
            name = raw.split(".")[-1].strip()
            if re.match(r"^[A-Za-z_]\w*$", name):
                results.append(name)
    for child in node.children:
        results.extend(_collect_calls(child, src, call_type))
    return results


def _extract_docstring(node: Node, src: bytes, lang: str) -> Optional[str]:
    """Best-effort docstring extraction."""
    if lang == "python":
        body = node.child_by_field_name("body")
        if body and body.children:
            first = body.children[0]
            if first.type == "expression_statement":
                inner = first.children[0] if first.children else None
                if inner and inner.type in ("string", "concatenated_string"):
                    return src[inner.start_byte:inner.end_byte].decode(
                        "utf-8", errors="replace"
                    ).strip("\"'")
    return None


def _walk_symbols(
    node: Node,
    src: bytes,
    lang: str,
    file_str: str,
    symbols: list[CodeSymbol],
    parent: Optional[str] = None,
) -> None:
    func_types = _FUNC_NODES.get(lang, set())
    class_types = _CLASS_NODES.get(lang, set())
    call_type = _CALL_NODES.get(lang, "call_expression")

    node_type = node.type

    if node_type in func_types or node_type in class_types:
        name = _name_of(node, src)
        if name:
            kind = "function" if node_type in func_types else "class"
            source_text = src[node.start_byte:node.end_byte].decode(
                "utf-8", errors="replace"
            )
            calls = _collect_calls(node, src, call_type)
            docstring = _extract_docstring(node, src, lang)

            sym = CodeSymbol(
                name=name,
                kind=kind,
                file=file_str,
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                source=source_text,
                language=lang,
                docstring=docstring,
                calls=list(dict.fromkeys(calls)),  # dedup, preserve order
                parent=parent,
            )
            symbols.append(sym)

            # Recurse with this as parent (for nested classes / methods)
            for child in node.children:
                _walk_symbols(child, src, lang, file_str, symbols, parent=name)
            return  # don't double-recurse below

    for child in node.children:
        _walk_symbols(child, src, lang, file_str, symbols, parent=parent)


# ── Public API ────────────────────────────────────────────────────────────────

def parse_file(file_path: Path, lang: str) -> list[CodeSymbol]:
    """
    Parse *file_path* and return all extracted CodeSymbol objects.
    Returns an empty list if the language is unsupported or the file
    cannot be read.
    """
    parser = _get_parser(lang)
    if parser is None:
        return []

    try:
        src = file_path.read_bytes()
    except OSError:
        return []

    tree = parser.parse(src)
    symbols: list[CodeSymbol] = []
    _walk_symbols(tree.root_node, src, lang, str(file_path), symbols)
    return symbols
