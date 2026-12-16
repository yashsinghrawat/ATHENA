
import numpy as np
import pytest

from src.retrieval_engine import (
    cosine_similarity,
    rank_candidates,
)


def vector(*values):
    return np.array(values + (0.0,) * (384 - len(values)),
                    dtype=np.float32)


def test_identical_vectors_have_similarity_one():
    a = vector(1.0, 0.0)
    assert cosine_similarity(a, a) == pytest.approx(1.0)


def test_orthogonal_vectors_have_similarity_zero():
    a = vector(1.0, 0.0)
    b = vector(0.0, 1.0)
    assert cosine_similarity(a, b) == pytest.approx(0.0)


def test_opposite_vectors_have_similarity_negative_one():
    a = vector(1.0, 0.0)
    b = vector(-1.0, 0.0)
    assert cosine_similarity(a, b) == pytest.approx(-1.0)


def test_ranking_returns_most_similar_first():
    query = vector(1.0, 0.0)

    candidates = [
        {"id": 1, "embedding": vector(0.0, 1.0)},
        {"id": 2, "embedding": vector(1.0, 0.0)},
        {"id": 3, "embedding": vector(0.8, 0.6)},
    ]

    results = rank_candidates(query, candidates, min_similarity = -1.0,)

    assert [item["id"] for item in results] == [2, 3, 1]
    assert results[0]["similarity"] == pytest.approx(1.0)


def test_minimum_similarity_filters_results():
    query = vector(1.0, 0.0)

    candidates = [
        {"id": 1, "embedding": vector(1.0, 0.0)},
        {"id": 2, "embedding": vector(0.0, 1.0)},
    ]

    results = rank_candidates(
        query,
        candidates,
        min_similarity=0.5,
    )

    assert [item["id"] for item in results] == [1]


def test_top_k_limits_results():
    query = vector(1.0, 0.0)

    candidates = [
        {"id": i, "embedding": vector(1.0, i * 0.01)}
        for i in range(1, 5)
    ]

    results = rank_candidates(query, candidates, top_k=2)

    assert len(results) == 2


def test_zero_vector_is_handled():
    assert cosine_similarity(
        vector(0.0, 0.0),
        vector(1.0, 0.0),
    ) == 0.0


def test_invalid_vector_dimension_is_rejected():
    with pytest.raises(ValueError):
        cosine_similarity(
            np.array([1.0, 0.0]),
            vector(1.0, 0.0),
        )


def test_empty_query_is_rejected(monkeypatch):
    from src import retrieval_engine

    monkeypatch.setattr(
        retrieval_engine,
        "embed",
        lambda text: pytest.fail("Embedding should not be generated"),
    )

    with pytest.raises(ValueError, match="cannot be empty"):
        retrieval_engine.retrieve_similar_entries("   ")
def test_retrieval_only_returns_entries_for_requested_user(
    monkeypatch,
    tmp_path,
):
    import json
    import sqlite3
    from src import retrieval_engine

    db_path = tmp_path / "test_athena.db"
    query_vector = vector(1.0, 0.0)

    conn = sqlite3.connect(db_path)

    conn.execute("""
        CREATE TABLE entries (
            id INTEGER PRIMARY KEY,
            user_id TEXT NOT NULL,
            text TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            emotional_state TEXT NOT NULL,
            topics TEXT NOT NULL,
            confidence REAL NOT NULL,
            embedding BLOB
        )
    """)

    for entry_id, user_id in [(1, "user_a"), (2, "user_b")]:
        conn.execute(
            """
            INSERT INTO entries
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry_id,
                user_id,
                f"Journal entry {entry_id}",
                "2026-11-29T10:00:00+00:00",
                json.dumps({"stress": 0.8}),
                json.dumps(["deadlines"]),
                0.9,
                query_vector.tobytes(),
            ),
        )

    conn.commit()
    conn.close()

    monkeypatch.setattr(retrieval_engine, "DB_PATH", db_path)
    monkeypatch.setattr(
        retrieval_engine,
        "embed",
        lambda text: query_vector,
    )

    results = retrieval_engine.retrieve_similar_entries(
        "I feel stressed about deadlines.",
        user_id="user_a",
        min_similarity=0.0,
    )

    assert len(results) == 1
    assert results[0]["id"] == 1
    assert results[0]["text"] == "Journal entry 1"
