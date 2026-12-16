
"""Deterministic, evidence-backed pattern detection for ATHENA.

This module uses transparent statistical rules. It does not make
clinical claims or infer causation from topic-state associations.
"""

from itertools import combinations

from src.config import STATE_DIMENSIONS


# Exploratory thresholds; these are not clinically validated.
ELEVATED_THRESHOLD = 0.65
MIN_COOCCURRENCE = 3
MIN_TOPIC_ENTRIES = 3
MIN_COMPARISON_ENTRIES = 3
MIN_TOPIC_DELTA = 0.15
RECENT_WINDOW = 3
MIN_BASELINE_ENTRIES = 3
MIN_SUSTAINED_DELTA = 0.15


def _valid_entries(entries):
    """Keep entries with usable IDs and emotional-state dictionaries."""
    valid = []

    for entry in entries:
        state = entry.get("emotional_state")
        if entry.get("id") is None or not isinstance(state, dict):
            continue

        valid.append(entry)

    return valid


def _score(entry, dimension):
    """Return a valid score, or None if it is missing/invalid."""
    value = entry.get("emotional_state", {}).get(dimension)

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None

    if not 0.0 <= value <= 1.0:
        return None

    return float(value)


def detect_cooccurrence(entries):
    """Find dimension pairs elevated together in multiple entries."""
    entries = _valid_entries(entries)
    patterns = []

    for first, second in combinations(STATE_DIMENSIONS, 2):
        evidence = []

        for entry in entries:
            first_score = _score(entry, first)
            second_score = _score(entry, second)

            if (
                first_score is not None
                and second_score is not None
                and first_score >= ELEVATED_THRESHOLD
                and second_score >= ELEVATED_THRESHOLD
            ):
                evidence.append({
                    "entry_id": entry["id"],
                    "timestamp": entry.get("timestamp"),
                    "scores": {
                        first: first_score,
                        second: second_score,
                    },
                })

        if len(evidence) >= MIN_COOCCURRENCE:
            patterns.append({
                "pattern_type": "emotional_cooccurrence",
                "title": f"{first.replace('_', ' ').title()} and "
                         f"{second.replace('_', ' ').title()} co-occur",
                "description": (
                    f"Both dimensions were at or above "
                    f"{ELEVATED_THRESHOLD:.2f} in "
                    f"{len(evidence)} entries."
                ),
                "support_count": len(evidence),
                "evidence_entry_ids": [
                    item["entry_id"] for item in evidence
                ],
                "evidence": evidence,
            })

    return patterns


def detect_topic_associations(entries):
    """Compare dimension scores in topic-containing entries vs others."""
    entries = _valid_entries(entries)
    patterns = []

    topics = sorted({
        topic.strip()
        for entry in entries
        for topic in entry.get("topics", [])
        if isinstance(topic, str) and topic.strip()
    }, key=str.casefold)

    for topic in topics:
        matching = [
            entry for entry in entries
            if any(
                isinstance(item, str)
                and item.strip().casefold() == topic.casefold()
                for item in entry.get("topics", [])
            )
        ]

        non_matching = [
            entry for entry in entries
            if not any(
                isinstance(item, str)
                and item.strip().casefold() == topic.casefold()
                for item in entry.get("topics", [])
            )
        ]

        for dimension in STATE_DIMENSIONS:
            topic_scores = [
                (entry, _score(entry, dimension))
                for entry in matching
            ]
            topic_scores = [
                (entry, score)
                for entry, score in topic_scores
                if score is not None
            ]

            other_scores = [
                _score(entry, dimension)
                for entry in non_matching
            ]
            other_scores = [
                score for score in other_scores if score is not None
            ]

            if (
                len(topic_scores) < MIN_TOPIC_ENTRIES
                or len(other_scores) < MIN_COMPARISON_ENTRIES
            ):
                continue

            topic_mean = sum(
                score for _, score in topic_scores
            ) / len(topic_scores)

            other_mean = sum(other_scores) / len(other_scores)
            delta = topic_mean - other_mean

            if abs(delta) < MIN_TOPIC_DELTA:
                continue

            direction = "higher" if delta > 0 else "lower"

            evidence = [
                {
                    "entry_id": entry["id"],
                    "timestamp": entry.get("timestamp"),
                    "score": score,
                }
                for entry, score in topic_scores
            ]

            patterns.append({
                "pattern_type": "topic_state_association",
                "title": f"{dimension.replace('_', ' ').title()} and {topic}",
                "description": (
                    f"Average {dimension.replace('_', ' ')} was "
                    f"{abs(delta):.2f} points {direction} in entries "
                    f"mentioning '{topic}' compared with other entries."
                ),
                "topic": topic,
                "dimension": dimension,
                "topic_mean": round(topic_mean, 3),
                "comparison_mean": round(other_mean, 3),
                "delta": round(delta, 3),
                "support_count": len(topic_scores),
                "comparison_count": len(other_scores),
                "evidence_entry_ids": [
                    item["entry_id"] for item in evidence
                ],
                "evidence": evidence,
            })

    return patterns


def detect_sustained_changes(entries):
    """Find dimensions consistently shifted across the latest entries."""
    entries = _valid_entries(entries)
    patterns = []

    if len(entries) < MIN_BASELINE_ENTRIES + RECENT_WINDOW:
        return patterns

    baseline_entries = entries[:-RECENT_WINDOW]
    recent_entries = entries[-RECENT_WINDOW:]

    for dimension in STATE_DIMENSIONS:
        baseline_scores = [
            _score(entry, dimension) for entry in baseline_entries
        ]
        baseline_scores = [
            score for score in baseline_scores if score is not None
        ]

        recent_scores = [
            (entry, _score(entry, dimension))
            for entry in recent_entries
        ]
        recent_scores = [
            (entry, score)
            for entry, score in recent_scores
            if score is not None
        ]

        if (
            len(baseline_scores) < MIN_BASELINE_ENTRIES
            or len(recent_scores) != RECENT_WINDOW
        ):
            continue

        baseline_mean = sum(baseline_scores) / len(baseline_scores)
        recent_mean = sum(
            score for _, score in recent_scores
        ) / len(recent_scores)

        delta = recent_mean - baseline_mean

        # Every recent entry must remain on the same side of the baseline.
        if delta >= MIN_SUSTAINED_DELTA and all(
            score > baseline_mean for _, score in recent_scores
        ):
            direction = "increased"
        elif delta <= -MIN_SUSTAINED_DELTA and all(
            score < baseline_mean for _, score in recent_scores
        ):
            direction = "decreased"
        else:
            continue

        evidence = [
            {
                "entry_id": entry["id"],
                "timestamp": entry.get("timestamp"),
                "score": score,
            }
            for entry, score in recent_scores
        ]

        patterns.append({
            "pattern_type": "sustained_change",
            "title": f"{dimension.replace('_', ' ').title()} {direction}",
            "description": (
                f"{dimension.replace('_', ' ').title()} was consistently "
                f"{direction} across the latest {RECENT_WINDOW} entries "
                f"compared with the earlier baseline."
            ),
            "dimension": dimension,
            "baseline_mean": round(baseline_mean, 3),
            "recent_mean": round(recent_mean, 3),
            "delta": round(delta, 3),
            "support_count": len(recent_scores),
            "evidence_entry_ids": [
                item["entry_id"] for item in evidence
            ],
            "evidence": evidence,
        })

    return patterns


def analyze_patterns(entries):
    """Return all supported patterns, with transparent sample counts."""
    entries = _valid_entries(entries)

    patterns = (
        detect_cooccurrence(entries)
        + detect_topic_associations(entries)
        + detect_sustained_changes(entries)
    )

    return {
        "entry_count": len(entries),
        "pattern_count": len(patterns),
        "patterns": patterns,
        "message": (
            "Exploratory patterns only. Associations do not establish "
            "causation or clinical significance."
            if patterns
            else "Insufficient evidence to identify reliable patterns yet."
        ),
    }
