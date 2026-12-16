
"""Evidence-backed insight generation for ATHENA.

Combines deterministic longitudinal patterns with semantic memories.
Does not make clinical claims or infer causation.
"""


def generate_insights(
    patterns,
    memories,
    current_entry_id=None,
    min_memory_similarity=0.35,
):
    """Generate structured insights from existing evidence."""

    insights = []

    # 1. Longitudinal pattern insights
    for pattern in patterns:
        evidence_ids = pattern.get("evidence_entry_ids", [])
        support_count = pattern.get("support_count", 0)

        if not evidence_ids or support_count < 3:
            continue

        if (
            current_entry_id is not None
            and current_entry_id not in evidence_ids
        ):
            continue

        insights.append({
            "type": "longitudinal_pattern",
            "title": pattern["title"],
            "description": pattern["description"],
            "support_count": support_count,
            "evidence_entry_ids": evidence_ids,
            "evidence": pattern.get("evidence", []),
            "evidence_strength": (
                "moderate" if support_count >= 5 else "limited"
            ),
            "interpretation": (
                "An observed historical association. "
                "It does not establish causation or clinical significance."
            ),
        })

    # 2. Semantic memory insights
    relevant_memories = []

    for memory in memories:
        similarity = memory.get("similarity", 0)

        if similarity < min_memory_similarity:
            continue

        relevant_memories.append({
            "entry_id": memory["id"],
            "similarity": similarity,
            "timestamp": memory.get("timestamp"),
            "topics": memory.get("topics", []),
            "emotional_state": memory.get("emotional_state", {}),
        })

    if relevant_memories:
        insights.append({
            "type": "semantic_memory",
            "title": "Relevant historical experiences",
            "description": (
                f"Found {len(relevant_memories)} semantically "
                "similar historical journal entries."
            ),
            "support_count": len(relevant_memories),
            "evidence_entry_ids": [
                memory["entry_id"]
                for memory in relevant_memories
            ],
            "evidence": relevant_memories,
            "evidence_strength": (
                "moderate" if len(relevant_memories) >= 3 else "limited"
            ),
            "interpretation": (
                "These entries are semantically similar to the current "
                "experience. Similarity does not imply identical "
                "emotional states or circumstances."
            ),
        })

    return {
        "insight_count": len(insights),
        "insights": insights,
        "message": (
            "Insights are based on recorded evidence and exploratory "
            "rules. They are not diagnoses or causal conclusions."
            if insights
            else "Insufficient evidence to generate supported insights."
        ),
    }
