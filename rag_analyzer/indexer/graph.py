"""
Call graph and dependency graph builder using NetworkX.
"""
from __future__ import annotations

from typing import Optional
import networkx as nx

from rag_analyzer.models import CodeSymbol


class CodeGraph:
    """
    Encapsulates:
      - A directed call graph  (caller → callee)
      - Symbol registry by name and by file
    """

    def __init__(self) -> None:
        self.graph: nx.DiGraph = nx.DiGraph()
        # name → list[CodeSymbol]  (multiple symbols may share a name)
        self._by_name: dict[str, list[CodeSymbol]] = {}
        # file → list[CodeSymbol]
        self._by_file: dict[str, list[CodeSymbol]] = {}

    # ── Population ────────────────────────────────────────────────────────────

    def add_symbols(self, symbols: list[CodeSymbol]) -> None:
        for sym in symbols:
            # Register in lookup tables
            self._by_name.setdefault(sym.name, []).append(sym)
            self._by_file.setdefault(sym.file, []).append(sym)

            # Add node
            node_id = self._node_id(sym)
            self.graph.add_node(
                node_id,
                name=sym.name,
                kind=sym.kind,
                file=sym.file,
                start_line=sym.start_line,
                end_line=sym.end_line,
                language=sym.language,
                docstring=sym.docstring or "",
                parent=sym.parent or "",
            )

        # Second pass: add edges (caller → callee)
        for sym in symbols:
            caller_id = self._node_id(sym)
            for callee_name in sym.calls:
                callee_syms = self._by_name.get(callee_name, [])
                if callee_syms:
                    for cs in callee_syms:
                        self.graph.add_edge(caller_id, self._node_id(cs))
                else:
                    # External / unknown callee — add stub node
                    stub_id = f"__ext__{callee_name}"
                    if not self.graph.has_node(stub_id):
                        self.graph.add_node(
                            stub_id,
                            name=callee_name,
                            kind="external",
                            file="",
                            start_line=0,
                            end_line=0,
                            language="",
                            docstring="",
                            parent="",
                        )
                    self.graph.add_edge(caller_id, stub_id)

    @staticmethod
    def _node_id(sym: CodeSymbol) -> str:
        return f"{sym.file}::{sym.name}::{sym.start_line}"

    # ── Lookup helpers ────────────────────────────────────────────────────────

    def find_by_name(self, name: str) -> list[dict]:
        """Return node attribute dicts for all symbols matching *name*."""
        syms = self._by_name.get(name, [])
        result = []
        for sym in syms:
            nid = self._node_id(sym)
            if self.graph.has_node(nid):
                result.append({"id": nid, **self.graph.nodes[nid]})
        return result

    def find_by_file(self, file: str) -> list[dict]:
        """Return all symbols defined in *file*."""
        return [
            {"id": self._node_id(s), **self.graph.nodes[self._node_id(s)]}
            for s in self._by_file.get(file, [])
            if self.graph.has_node(self._node_id(s))
        ]

    def callers_of(self, name: str, depth: int = 2) -> list[dict]:
        """Return nodes that (transitively) call *name*."""
        targets = {self._node_id(s) for s in self._by_name.get(name, [])}
        result: list[dict] = []
        for target in targets:
            if not self.graph.has_node(target):
                continue
            for ancestor in nx.ancestors(self.graph, target):
                d = self.graph.nodes[ancestor]
                if d.get("kind") != "external":
                    result.append({"id": ancestor, **d})
        return result

    def callees_of(self, name: str, depth: int = 3) -> list[dict]:
        """Return nodes that *name* (transitively) calls."""
        sources = {self._node_id(s) for s in self._by_name.get(name, [])}
        result: list[dict] = []
        visited: set[str] = set()

        def _dfs(node_id: str, remaining: int) -> None:
            if remaining <= 0 or node_id in visited:
                return
            visited.add(node_id)
            for succ in self.graph.successors(node_id):
                d = self.graph.nodes[succ]
                if d.get("kind") != "external":
                    result.append({"id": succ, **d})
                _dfs(succ, remaining - 1)

        for src in sources:
            _dfs(src, depth)
        return result

    def dependents_of(self, name: str) -> list[dict]:
        """All symbols that depend on *name* (reverse direction)."""
        return self.callers_of(name)

    def entry_points(self) -> list[dict]:
        """
        Symbols with no incoming edges (not called by anyone in the codebase).
        Usually: main(), top-level scripts, exported functions, etc.
        """
        result = []
        for node_id, data in self.graph.nodes(data=True):
            if data.get("kind") in ("function", "class") and \
               self.graph.in_degree(node_id) == 0:
                result.append({"id": node_id, **data})
        return result

    def all_symbols(self) -> list[dict]:
        return [
            {"id": nid, **data}
            for nid, data in self.graph.nodes(data=True)
            if data.get("kind") not in ("external",)
        ]

    def stats(self) -> dict:
        kinds: dict[str, int] = {}
        for _, data in self.graph.nodes(data=True):
            k = data.get("kind", "unknown")
            kinds[k] = kinds.get(k, 0) + 1
        return {
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "by_kind": kinds,
        }
