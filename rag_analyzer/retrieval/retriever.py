"""
Hybrid retriever: combines graph-based structural context with
semantic vector search.
"""
from __future__ import annotations

from rag_analyzer.config import get_config
from rag_analyzer.indexer.graph import CodeGraph
from rag_analyzer.retrieval.store import VectorStore
from rag_analyzer.retrieval.embedder import embed_query


class HybridRetriever:
    """
    Given a natural-language query and optionally a list of symbol names
    extracted by the query router, returns a merged context dict suitable
    for building an LLM prompt.
    """

    def __init__(self, graph: CodeGraph, store: VectorStore) -> None:
        self._graph = graph
        self._store = store

    def retrieve(
        self,
        query: str,
        symbol_hints: list[str] | None = None,
        mode: str = "general",  # "flow" | "impact" | "structural" | "onboarding" | "general"
    ) -> dict:
        """
        Returns a context dict with keys:
          - semantic_chunks: list of relevant code chunks from vector store
          - graph_symbols: list of symbol dicts from the call graph
          - graph_edges: list of (from, to) edge descriptions
        """
        cfg = get_config()

        # ── 1. Semantic retrieval ─────────────────────────────────────────────
        q_emb = embed_query(query, cfg.embedding_model)
        semantic_chunks = self._store.query(q_emb, top_k=cfg.top_k_semantic)

        # ── 2. Graph retrieval based on mode + hints ──────────────────────────
        graph_symbols: list[dict] = []
        graph_edges: list[str] = []

        hints = symbol_hints or []

        for sym_name in hints:
            if mode == "flow":
                # callees: what does sym_name call?
                callees = self._graph.callees_of(sym_name, depth=3)
                for c in callees[:cfg.top_k_graph]:
                    graph_symbols.append(c)
                    graph_edges.append(f"{sym_name} → {c['name']}")

                # Also look up the symbol itself
                for s in self._graph.find_by_name(sym_name):
                    graph_symbols.append(s)

            elif mode == "impact":
                # callers: what calls sym_name?
                callers = self._graph.callers_of(sym_name)
                for c in callers[:cfg.top_k_graph]:
                    graph_symbols.append(c)
                    graph_edges.append(f"{c['name']} → {sym_name}")

            elif mode in ("structural", "general"):
                for s in self._graph.find_by_name(sym_name):
                    graph_symbols.append(s)
                callees = self._graph.callees_of(sym_name, depth=2)
                graph_symbols.extend(callees[:5])
                callers = self._graph.callers_of(sym_name)
                graph_symbols.extend(callers[:5])

            elif mode == "onboarding":
                entries = self._graph.entry_points()
                graph_symbols.extend(entries[:cfg.top_k_graph])

        # De-duplicate graph symbols by id
        seen: set[str] = set()
        unique_symbols: list[dict] = []
        for s in graph_symbols:
            sid = s.get("id", s.get("name", ""))
            if sid not in seen:
                seen.add(sid)
                unique_symbols.append(s)

        return {
            "semantic_chunks": semantic_chunks,
            "graph_symbols": unique_symbols,
            "graph_edges": graph_edges,
        }

    def entry_points(self) -> list[dict]:
        return self._graph.entry_points()

    def all_symbols(self) -> list[dict]:
        return self._graph.all_symbols()

    def graph_stats(self) -> dict:
        return self._graph.stats()
