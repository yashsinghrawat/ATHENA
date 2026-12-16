
"""Semantic retrieval over ATHENA's SQLite journal memory."""

import json

import numpy as np

from src.config import DB_PATH
from src.embedding_engine import embed


EMBEDDING_DIM = 384


def cosine_similarity(vector_a, vector_b):
    """Calculate cosine similarity between two vectors."""
    a = np.asarray(vector_a, dtype=np.float32)
    b = np.asarray(vector_b, dtype=np.float32)

    if a.shape != (EMBEDDING_DIM,) or b.shape != (EMBEDDING_DIM,):
        raise ValueError("Expected two 384-dimensional vectors.")

    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Vectors must contain finite values.")

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return float(np.dot(a, b) / (norm_a * norm_b))


def rank_candidates(
    query_embedding,
    candidates,
    top_k=5,
    min_similarity=0.25,
):
    """Rank candidate entries by cosine similarity."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    if not -1.0 <= min_similarity <= 1.0:
        raise ValueError("min_similarity must be between -1 and 1.")

    ranked = []

    for entry in candidates:
        try:
            score = cosine_similarity(
                query_embedding,
                entry["embedding"],
            )
        except (ValueError, TypeError, KeyError):
            continue

        if score >= min_similarity:
            result = {
                key: value
                for key, value in entry.items()
                if key != "embedding"
            }
            result["similarity"] = round(score, 4)
            ranked.append(result)

    ranked.sort(
        key=lambda item: item["similarity"],
        reverse=True,
    )

    return ranked[:top_k]


def retrieve_similar_entries(
    query_text,
    top_k=5,
    min_similarity=0.25,
    exclude_entry_id=None,
    user_id="default_user",
):
    """Retrieve semantically similar historical journal entries."""
    if not query_text or not query_text.strip():
        raise ValueError("Search query cannot be empty.")

    query_embedding = embed(query_text)

    if query_embedding.shape != (EMBEDDING_DIM,):
        raise ValueError("Query embedding has an unexpected dimension.")

    import sqlite3

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    try:
        rows = conn.execute("""
            SELECT id, text, timestamp, emotional_state,
                   topics, confidence, embedding
            FROM entries
            WHERE embedding IS NOT NULL
	    AND user_id = ?
            ORDER BY timestamp DESC
        """, (user_id,)).fetchall()
    finally:
        conn.close()

    candidates = []

    for row in rows:
        if exclude_entry_id is not None and row["id"] == exclude_entry_id:
            continue

        try:
            vector = np.frombuffer(
                row["embedding"],
                dtype=np.float32,
            )

            if vector.shape != (EMBEDDING_DIM,):
                continue

            candidates.append({
                "id": row["id"],
                "text": row["text"],
                "timestamp": row["timestamp"],
                "emotional_state": json.loads(row["emotional_state"]),
                "topics": json.loads(row["topics"]),
                "confidence": row["confidence"],
                "embedding": vector,
            })
        except (ValueError, TypeError, json.JSONDecodeError):
            continue

    return rank_candidates(
        query_embedding,
        candidates,
        top_k=top_k,
        min_similarity=min_similarity,
    )
