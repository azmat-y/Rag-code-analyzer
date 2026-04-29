"""
Sentence-transformer based embedder.
Lazy-loads the model on first use.
"""
from __future__ import annotations

from typing import Optional
import numpy as np

_model = None


def _get_model(model_name: str):
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(model_name)
    return _model


def embed_texts(texts: list[str], model_name: str = "all-MiniLM-L6-v2") -> list[list[float]]:
    """Embed a list of texts, returning a list of float vectors."""
    if not texts:
        return []
    model = _get_model(model_name)
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return embeddings.tolist()


def embed_query(text: str, model_name: str = "all-MiniLM-L6-v2") -> list[float]:
    return embed_texts([text], model_name)[0]
