"""
ChromaDB vector store wrapper.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings

from rag_analyzer.models import CodeChunk
from rag_analyzer.config import get_config


class VectorStore:
    """
    Persistent ChromaDB collection for code chunks.
    """

    def __init__(self, persist_dir: Optional[str] = None, collection: Optional[str] = None):
        cfg = get_config()
        persist_dir = persist_dir or cfg.chroma_persist_dir
        collection_name = collection or cfg.collection_name

        os.makedirs(persist_dir, exist_ok=True)
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._col = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[CodeChunk], embeddings: list[list[float]]) -> None:
        """Upsert chunks + pre-computed embeddings into the collection."""
        if not chunks:
            return

        ids = [c.chunk_id for c in chunks]
        documents = [c.content for c in chunks]
        metadatas = [
            {
                "file": c.file,
                "start_line": c.start_line,
                "end_line": c.end_line,
                "language": c.language,
                "symbols": ",".join(c.symbol_names),
            }
            for c in chunks
        ]

        # Batch upsert to avoid hitting ChromaDB limits
        BATCH = 500
        for i in range(0, len(ids), BATCH):
            self._col.upsert(
                ids=ids[i : i + BATCH],
                embeddings=embeddings[i : i + BATCH],
                documents=documents[i : i + BATCH],
                metadatas=metadatas[i : i + BATCH],
            )

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[dict]:
        """
        Return top_k most relevant chunks.
        Each result dict has: content, file, start_line, end_line, language,
        symbols, distance.
        """
        results = self._col.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self._col.count() or 1),
            include=["documents", "metadatas", "distances"],
        )

        output = []
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        dists = results["distances"][0]

        for doc, meta, dist in zip(docs, metas, dists):
            output.append(
                {
                    "content": doc,
                    "file": meta.get("file", ""),
                    "start_line": meta.get("start_line", 0),
                    "end_line": meta.get("end_line", 0),
                    "language": meta.get("language", ""),
                    "symbols": [s for s in meta.get("symbols", "").split(",") if s],
                    "distance": dist,
                }
            )
        return output

    def count(self) -> int:
        return self._col.count()

    def clear(self) -> None:
        """Drop and re-create the collection."""
        cfg = get_config()
        self._client.delete_collection(cfg.collection_name)
        self._col = self._client.get_or_create_collection(
            name=cfg.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
