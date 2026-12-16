
from src.insight_engine import generate_insights


def sample_pattern():
    return {
        "pattern_type": "emotional_cooccurrence",
        "title": "Stress and Fatigue co-occur",
        "description": "Both dimensions were elevated together.",
        "support_count": 3,
        "evidence_entry_ids": [1, 2, 3],
        "evidence": [
            {"entry_id": 1},
            {"entry_id": 2},
            {"entry_id": 3},
        ],
    }


def test_generates_supported_pattern_insight():
    result = generate_insights(
        patterns=[sample_pattern()],
        memories=[],
        current_entry_id=3,
    )

    assert result["insight_count"] == 1
    assert result["insights"][0]["type"] == "longitudinal_pattern"
    assert result["insights"][0]["evidence_entry_ids"] == [1, 2, 3]


def test_excludes_unrelated_patterns():
    result = generate_insights(
        patterns=[sample_pattern()],
        memories=[],
        current_entry_id=10,
    )

    assert result["insight_count"] == 0


def test_excludes_insufficient_pattern_evidence():
    pattern = sample_pattern()
    pattern["support_count"] = 2

    result = generate_insights(
        patterns=[pattern],
        memories=[],
    )

    assert result["insight_count"] == 0


def test_includes_relevant_semantic_memories():
    memories = [
        {
            "id": 10,
            "similarity": 0.85,
            "timestamp": "2026-11-29",
            "topics": ["deadlines"],
            "emotional_state": {"stress": 0.8},
        }
    ]

    result = generate_insights([], memories)

    assert result["insight_count"] == 1
    assert result["insights"][0]["type"] == "semantic_memory"
    assert result["insights"][0]["evidence_entry_ids"] == [10]


def test_filters_weak_semantic_matches():
    memories = [
        {
            "id": 10,
            "similarity": 0.20,
            "topics": [],
            "emotional_state": {},
        }
    ]

    result = generate_insights([], memories)

    assert result["insight_count"] == 0


def test_combines_patterns_and_memories():
    memories = [
        {
            "id": 10,
            "similarity": 0.90,
            "topics": ["exams"],
            "emotional_state": {"stress": 0.8},
        }
    ]

    result = generate_insights(
        [sample_pattern()],
        memories,
        current_entry_id=3,
    )

    assert result["insight_count"] == 2


def test_empty_evidence_returns_clear_message():
    result = generate_insights([], [])

    assert result["insight_count"] == 0
    assert "Insufficient evidence" in result["message"]
