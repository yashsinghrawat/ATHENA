
from src.pattern_engine import (
    analyze_patterns,
    detect_cooccurrence,
    detect_topic_associations,
    detect_sustained_changes,
)


def make_entry(entry_id, stress=0.3, anxiety=0.3,
               motivation=0.5, fatigue=0.3,
               social_connection=0.5, topics=None):
    return {
        "id": entry_id,
        "timestamp": f"2026-11-{entry_id:02d}T10:00:00+00:00",
        "emotional_state": {
            "stress": stress,
            "anxiety": anxiety,
            "motivation": motivation,
            "fatigue": fatigue,
            "social_connection": social_connection,
        },
        "topics": topics or [],
    }


def test_detects_emotional_cooccurrence():
    entries = [
        make_entry(1, stress=0.8, anxiety=0.8),
        make_entry(2, stress=0.9, anxiety=0.7),
        make_entry(3, stress=0.7, anxiety=0.9),
        make_entry(4, stress=0.2, anxiety=0.3),
    ]

    patterns = detect_cooccurrence(entries)

    assert patterns
    assert patterns[0]["support_count"] >= 3
    assert set(patterns[0]["evidence_entry_ids"]) == {1, 2, 3}


def test_detects_topic_state_association():
    entries = [
        make_entry(1, stress=0.9, topics=["deadlines"]),
        make_entry(2, stress=0.8, topics=["deadlines"]),
        make_entry(3, stress=0.9, topics=["deadlines"]),
        make_entry(4, stress=0.2),
        make_entry(5, stress=0.3),
        make_entry(6, stress=0.2),
    ]

    patterns = detect_topic_associations(entries)

    stress_pattern = next(
        p for p in patterns
        if p["topic"].casefold() == "deadlines"
        and p["dimension"] == "stress"
    )

    assert stress_pattern["delta"] >= 0.15
    assert stress_pattern["support_count"] == 3
    assert set(stress_pattern["evidence_entry_ids"]) == {1, 2, 3}


def test_detects_sustained_increase():
    entries = [
        make_entry(1, stress=0.2),
        make_entry(2, stress=0.3),
        make_entry(3, stress=0.2),
        make_entry(4, stress=0.3),
        make_entry(5, stress=0.8),
        make_entry(6, stress=0.9),
        make_entry(7, stress=0.8),
    ]

    patterns = detect_sustained_changes(entries)

    stress_pattern = next(
        p for p in patterns if p["dimension"] == "stress"
    )

    assert stress_pattern["delta"] > 0
    assert stress_pattern["support_count"] == 3
    assert set(stress_pattern["evidence_entry_ids"]) == {5, 6, 7}


def test_insufficient_entries_produce_no_patterns():
    entries = [
        make_entry(1, stress=0.9, anxiety=0.9),
        make_entry(2, stress=0.9, anxiety=0.9),
    ]

    result = analyze_patterns(entries)

    assert result["pattern_count"] == 0
    assert result["patterns"] == []
    assert "Insufficient evidence" in result["message"]


def test_invalid_scores_are_not_used():
    entries = [
        make_entry(1, stress=0.9),
        make_entry(2, stress=0.9),
        make_entry(3, stress=0.9),
        make_entry(4, stress=0.2),
        make_entry(5, stress=0.2),
        make_entry(6, stress=0.2),
    ]

    entries[0]["emotional_state"]["stress"] = 2.0

    patterns = detect_topic_associations(entries)

    assert all(
        0.0 <= p["topic_mean"] <= 1.0
        for p in patterns
    )
