from collections import Counter
from pathlib import Path

from src.dataset_loader import (
    load_goemotions_split,
    load_label_mapping,
)

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from src import storage, temporal_engine
from src.config import STATE_DIMENSIONS


from src.retrieval_engine import retrieve_similar_entries
from src.insight_engine import generate_insights

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="ATHENA",
    page_icon="🧠",
    layout="wide",
)


# ─────────────────────────────────────────────
# STYLING
# ─────────────────────────────────────────────

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        .metric-card {
            padding: 1rem;
            border-radius: 12px;
            border: 1px solid rgba(128,128,128,0.25);
            background: rgba(128,128,128,0.05);
        }

        .subtitle {
            color: #888;
            font-size: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────

st.title("ATHENA")

st.markdown(
    '<div class="subtitle">'
    "Affective Thought & Human Experience Neural Analysis"
    "</div>",
    unsafe_allow_html=True,
)

st.markdown(
    "Longitudinal behavioral and emotional state analysis."
)

st.divider()


# ─────────────────────────────────────────────
# RESEARCH & DATASET ANALYTICS
# ─────────────────────────────────────────────

@st.cache_data(show_spinner="Loading GoEmotions dataset...")
def load_research_dataset():
    splits = {
        "Training": load_goemotions_split("train"),
        "Validation": load_goemotions_split("validation"),
        "Testing": load_goemotions_split("test"),
    }

    return splits


st.header("Research & Dataset Analytics")

st.markdown(
    "ATHENA uses the GoEmotions benchmark to study categorical "
    "emotion recognition against human-annotated data."
)

dataset_path = Path("data/external/goemotions").resolve()

with st.expander("Dataset information and location", expanded=True):
    st.markdown("**Dataset:** GoEmotions — Google Research")
    st.markdown(
        "**Source:** Reddit comments annotated with 27 emotion "
        "categories and Neutral."
    )
    st.code(str(dataset_path), language="text")
    st.caption(
        "This public research dataset is separate from ATHENA's "
        "private journal database."
    )

try:
    with st.spinner("Loading all GoEmotions splits..."):
        research_splits = load_research_dataset()

    labels = load_label_mapping()

    all_records = [
        record
        for split_records in research_splits.values()
        for record in split_records
    ]

    total_examples = len(all_records)
    total_assignments = sum(
        len(record["labels"]) for record in all_records
    )

    emotion_counts = Counter(
        label
        for record in all_records
        for label in record["labels"]
    )

    multi_label_counts = Counter(
        len(record["labels"]) for record in all_records
    )

    st.divider()
    st.subheader("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Examples", f"{total_examples:,}")
    col2.metric("Emotion Categories", len(labels))
    col3.metric("Label Assignments", f"{total_assignments:,}")
    col4.metric("Invalid Records", 0)

    st.subheader("Dataset Splits")

    split_columns = st.columns(3)

    for column, (split_name, records) in zip(
        split_columns, research_splits.items()
    ):
        column.metric(split_name, f"{len(records):,} examples")

    split_df = pd.DataFrame([
        {
            "Split": name,
            "Examples": len(records),
        }
        for name, records in research_splits.items()
    ])

    split_fig = go.Figure(
        go.Bar(
            x=split_df["Split"],
            y=split_df["Examples"],
            text=split_df["Examples"],
            textposition="auto",
        )
    )

    split_fig.update_layout(
        title="Dataset Split Distribution",
        xaxis_title="Split",
        yaxis_title="Number of Examples",
        template="plotly_dark",
    )

    st.plotly_chart(split_fig, use_container_width=True)

    st.divider()
    st.subheader("Emotion Distribution")

    emotion_df = pd.DataFrame([
        {
            "Emotion": label,
            "Count": emotion_counts[label],
        }
        for label in labels
    ]).sort_values("Count", ascending=True)

    emotion_fig = go.Figure(
        go.Bar(
            x=emotion_df["Count"],
            y=emotion_df["Emotion"],
            orientation="h",
            text=emotion_df["Count"],
            textposition="auto",
        )
    )

    emotion_fig.update_layout(
        title="Frequency of All 28 Emotion Labels",
        xaxis_title="Number of Annotations",
        yaxis_title="Emotion",
        height=750,
        template="plotly_dark",
    )

    st.plotly_chart(emotion_fig, use_container_width=True)

    st.divider()
    st.subheader("Multi-label Annotation Analysis")

    multi_col1, multi_col2 = st.columns(2)

    single_label_examples = multi_label_counts.get(1, 0)
    multiple_label_examples = total_examples - single_label_examples

    multi_col1.metric(
        "Single-label Examples",
        f"{single_label_examples:,}",
    )

    multi_col2.metric(
        "Multi-label Examples",
        f"{multiple_label_examples:,}",
    )

    multi_df = pd.DataFrame([
        {
            "Labels per Example": count,
            "Examples": frequency,
        }
        for count, frequency in sorted(multi_label_counts.items())
    ])

    multi_fig = go.Figure(
        go.Bar(
            x=multi_df["Labels per Example"].astype(str),
            y=multi_df["Examples"],
            text=multi_df["Examples"],
            textposition="auto",
        )
    )

    multi_fig.update_layout(
        title="Number of Emotion Labels per Comment",
        xaxis_title="Labels per Example",
        yaxis_title="Number of Examples",
        template="plotly_dark",
    )

    st.plotly_chart(multi_fig, use_container_width=True)

    st.divider()
    st.subheader("Emotion Frequency by Dataset Split")

    split_emotion_data = []

    for split_name, records in research_splits.items():
        counts = Counter(
            label
            for record in records
            for label in record["labels"]
        )

        for label in labels:
            split_emotion_data.append({
                "Emotion": label,
                "Split": split_name,
                "Count": counts[label],
            })

    split_emotion_df = pd.DataFrame(split_emotion_data)

    comparison_fig = go.Figure()

    for split_name in research_splits:
        subset = split_emotion_df[
            split_emotion_df["Split"] == split_name
        ]

        comparison_fig.add_trace(
            go.Bar(
                name=split_name,
                x=subset["Emotion"],
                y=subset["Count"],
            )
        )

    comparison_fig.update_layout(
        title="Emotion Distribution Across Train, Validation and Test",
        xaxis_title="Emotion",
        yaxis_title="Annotation Count",
        barmode="group",
        template="plotly_dark",
        height=600,
    )

    st.plotly_chart(comparison_fig, use_container_width=True)

    st.divider()
    st.subheader("Dataset Explorer")

    selected_emotion = st.selectbox(
        "Explore comments by emotion",
        labels,
    )

    matching_records = [
        record
        for record in all_records
        if selected_emotion in record["labels"]
    ]

    st.caption(
        f"{len(matching_records):,} examples contain "
        f"the emotion '{selected_emotion}'."
    )

    if st.checkbox("Show sample comments"):
        for record in matching_records[:5]:
            with st.expander(
                f"Example {record['example_id']} — "
                f"{', '.join(record['labels'])}"
            ):
                st.write(record["text"])

    st.success(
        f"GoEmotions loaded successfully: "
        f"{total_examples:,} examples across all three splits."
    )

except Exception as e:
    st.error(f"Could not load GoEmotions dataset: {e}")


st.divider()

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────

entries = storage.get_entries()

if "latest_entry_id" not in st.session_state:
    st.session_state.latest_entry_id = None

if not entries:
    st.warning("No entries found. Add journal entries first.")
    st.stop()


comparison = temporal_engine.compare_to_baseline(entries)


# ─────────────────────────────────────────────
# CURRENT STATE
# ─────────────────────────────────────────────

st.subheader("Current State")

cols = st.columns(len(STATE_DIMENSIONS))

for col, dimension in zip(cols, STATE_DIMENSIONS):
    stats = comparison[dimension]

    delta = stats["delta"]

    col.metric(
        dimension.replace("_", " ").title(),
        f"{stats['current']:.2f}",
        f"{delta:+.2f}",
    )


st.divider()


# ─────────────────────────────────────────────
# STATE TRAJECTORY
# ─────────────────────────────────────────────

st.subheader("State Trajectory")


# ─────────────────────────────────────────────
# EMOTIONAL STATE TRAJECTORY
# ─────────────────────────────────────────────

st.subheader("Emotional State Trajectory")

st.caption(
    "Track how your emotional dimensions change "
    "across your latest journal entries."
)
selected_dimension = st.selectbox(
    "Select emotional dimension",
    STATE_DIMENSIONS,
    format_func=lambda x: x.replace("_", " ").title(),
)

trajectory_entries = entries[-20:]


scores = [
    entry["emotional_state"].get(selected_dimension)
    for entry in trajectory_entries
]

entry_numbers = list(range(1, len(trajectory_entries) + 1))

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=entry_numbers,
        y=scores,
        mode="lines+markers",
        name=selected_dimension.replace("_", " ").title(),
        line=dict(width=3),
        marker=dict(size=8),
        connectgaps=False,
        customdata=[
            entry["timestamp"][:10]
            for entry in trajectory_entries
        ],
        hovertemplate=(
            "Entry %{x}<br>"
            "Score: %{y:.2f}<br>"
            "Date: %{customdata}"
            "<extra></extra>"
        ),
    )
)

fig.update_layout(
    title=selected_dimension.replace("_", " ").title(),
    xaxis_title="Journal Entry Sequence",
    yaxis=dict(
        range=[0, 1],
        title="Emotional Score",
    ),
    xaxis=dict(
        tickmode="linear",
        dtick=1,
    ),
    hovermode="x unified",
    height=450,
)

st.plotly_chart(fig, use_container_width=True)

st.divider()


# ─────────────────────────────────────────────
# BASELINE ANALYSIS
# ─────────────────────────────────────────────

left, right = st.columns(2)


with left:

    st.subheader("Personal Baseline")

    baseline_data = []

    for dimension in STATE_DIMENSIONS:

        stats = comparison[dimension]

        baseline_data.append(
            {
                "Dimension": dimension.replace("_", " ").title(),
                "Baseline": stats["baseline"],
                "Current": stats["current"],
                "Delta": stats["delta"],
                "Status": (
                    "Significant change"
                    if stats["flagged"]
                    else "Stable"
                ),
            }
        )

    baseline_df = pd.DataFrame(baseline_data)

    st.dataframe(
        baseline_df,
        hide_index=True,
        use_container_width=True,
    )


with right:

    st.subheader("Detected Signals")

    flagged = [
        dimension.replace("_", " ").title()
        for dimension in STATE_DIMENSIONS
        if comparison[dimension]["flagged"]
    ]

    if flagged:

        for dimension in flagged:
            st.warning(
                f"{dimension}: significant deviation from baseline"
            )

    else:

        st.success(
            "No dimensions currently show a significant deviation."
        )


st.divider()


# ─────────────────────────────────────────────
# PERSONAL PATTERN INTELLIGENCE
# ─────────────────────────────────────────────

from src.pattern_engine import analyze_patterns

st.divider()
st.subheader("Personal Pattern Intelligence")
st.caption(
    "Exploratory patterns detected from historical journal entries. "
    "Associations do not establish causation or clinical significance."
)

pattern_result = analyze_patterns(entries)


# ─────────────────────────────────────────────
# EVIDENCE-BACKED INSIGHTS
# ─────────────────────────────────────────────

st.divider()
st.subheader("Evidence-Backed Insights")

latest_entry = entries[-1]

with st.spinner("Connecting historical evidence..."):
    memories = retrieve_similar_entries(
        latest_entry["text"],
        top_k=5,
        min_similarity=0.35,
        exclude_entry_id=latest_entry["id"],
        user_id="default_user",
    )

insight_result = generate_insights(
    patterns=pattern_result["patterns"],
    memories=memories,
)

st.metric("Insights generated", insight_result["insight_count"])

if not insight_result["insights"]:
    st.info(insight_result["message"])

else:
    for insight in insight_result["insights"]:
        with st.container(border=True):
            st.markdown(f"### {insight['title']}")
            st.write(insight["description"])

            st.caption(
                f"Evidence strength: {insight['evidence_strength'].title()} "
                f"| Supporting entries: {insight['support_count']}"
            )

            st.write("**Supporting entry IDs:**")
            st.write(
                ", ".join(
                    f"#{entry_id}"
                    for entry_id in insight["evidence_entry_ids"]
                )
            )

            st.info(insight["interpretation"])

            with st.expander("Inspect evidence"):
                st.json(insight["evidence"])

st.caption(insight_result["message"])

pattern_col1, pattern_col2 = st.columns(2)
pattern_col1.metric("Entries analyzed", pattern_result["entry_count"])
pattern_col2.metric("Patterns detected", pattern_result["pattern_count"])

if not pattern_result["patterns"]:
    st.info(pattern_result["message"])
else:
    patterns = pattern_result["patterns"]

    # Group pairwise relationships sharing the same evidence entries.
    cooccurrence_groups = {}
    other_patterns = []

    for pattern in patterns:
        if pattern["pattern_type"] == "emotional_cooccurrence":
            evidence_key = tuple(sorted(pattern["evidence_entry_ids"]))
            group = cooccurrence_groups.setdefault(
                evidence_key,
                {"dimensions": set(), "relationships": []},
            )

            for dimension in pattern["evidence"][0]["scores"]:
                group["dimensions"].add(
                    dimension.replace("_", " ").title()
                )

            group["relationships"].append(pattern)
        else:
            other_patterns.append(pattern)

    if cooccurrence_groups:
        st.markdown("#### Emotional Co-occurrence")

        for evidence_ids, group in cooccurrence_groups.items():
            dimensions = sorted(group["dimensions"])

            st.markdown(
                "**Connected dimensions:** "
                + " · ".join(dimensions)
            )
            st.write(
                f"These dimensions were elevated together in "
                f"{len(evidence_ids)} historical entries."
            )

            with st.expander(
                f"View evidence — Entries "
                f"{', '.join(map(str, evidence_ids))}"
            ):
                for entry_id in evidence_ids:
                    entry = next(
                        (item for item in entries if item["id"] == entry_id),
                        None,
                    )

                    if entry is None:
                        st.warning(f"Entry {entry_id} could not be retrieved.")
                        continue

                    st.markdown(
                        f"**Entry #{entry_id} — "
                        f"{entry['timestamp'][:10]}**"
                    )

                    scores = entry["emotional_state"]
                    relevant_dimensions = [
                        dimension.lower().replace(" ", "_")
                        for dimension in dimensions
                    ]

                    st.write({
                        dimension: scores.get(dimension)
                        for dimension in relevant_dimensions
                    })

                    with st.expander(f"Read entry #{entry_id}"):
                        st.write(entry["text"])

                    st.divider()

    if other_patterns:
        st.markdown("#### Topic Associations and Sustained Changes")

        for pattern in other_patterns:
            with st.container(border=True):
                st.markdown(f"**{pattern['title']}**")
                st.write(pattern["description"])
                st.caption(
                    f"Supporting entries: "
                    f"{', '.join(map(str, pattern['evidence_entry_ids']))}"
                )

                with st.expander("View supporting evidence"):
                    for evidence_id in pattern["evidence_entry_ids"]:
                        entry = next(
                            (
                                item for item in entries
                                if item["id"] == evidence_id
                            ),
                            None,
                        )
                        if entry:
                            st.markdown(
                                f"**Entry #{evidence_id} — "
                                f"{entry['timestamp'][:10]}**"
                            )
                            st.write(entry["text"])

st.caption(pattern_result["message"])


# ─────────────────────────────────────────────
# RECENT ENTRIES
# ─────────────────────────────────────────────

st.subheader("Recent Journal Entries")

for entry in reversed(entries[-5:]):

    with st.expander(
        f"Entry {entry['id']} — {entry['timestamp'][:10]}"
    ):

        st.write(entry["text"])

        if entry.get("topics"):
            st.caption(
                "Topics: "
                + ", ".join(entry["topics"])
            )

        if entry.get("context"):
            st.caption(
                "Context: "
                + ", ".join(entry["context"])
            )

        st.caption(
            f"Analysis confidence: "
            f"{entry.get('confidence', 0):.2f}"
        )


# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────

st.divider()

st.caption(
    "ATHENA — Research prototype | "
    "Gemini 3.5 Flash-Lite + Pydantic + Sentence Transformers + SQLite"
)

st.divider()

st.subheader("Analyze New Journal Entry")

journal_text = st.text_area(
    "Enter a journal entry",
    placeholder="Write something about how you have been feeling lately..."
)

if st.button("Analyze with ATHENA"):
    if not journal_text.strip():
        st.warning("Please enter a journal entry.")
    else:
        try:
            from src.emotion_engine import analyze
            from src.embedding_engine import embed

            with st.spinner("ATHENA is analyzing the entry..."):
                analysis = analyze(journal_text)
                embedding = embed(journal_text)

            entry_id = storage.save_entry(analysis, embedding = embedding)
            st.session_state.latest_entry_id = entry_id

            st.success("Entry analyzed and saved successfully.")

            st.json(analysis["emotional_state"])

            st.caption(
                f"Confidence: {analysis['confidence']:.2f}"
            )

            st.subheader("Relevant Historical Memories")

            from src.retrieval_engine import retrieve_similar_entries

            memories = retrieve_similar_entries(
                journal_text,
                top_k=5,
                min_similarity=0.25,
                exclude_entry_id=entry_id,
            )

            if not memories:
                st.info("No sufficiently similar historical memories found.")
            else:
                for memory in memories:
                    with st.expander(
                        f"Entry #{memory['id']} | "
                        f"Similarity: {memory['similarity']:.2f}"
                    ):
                        st.write(memory["text"])
                        st.caption(f"Date: {memory['timestamp']}")

                        st.write("**Topics:**")
                        st.write(", ".join(memory["topics"]) or "None recorded")

                        st.write("**Historical emotional state:**")
                        st.json(memory["emotional_state"])

            st.rerun()

        except Exception  as e:
            st.error(f"Analysis failed: {e}")
# ─────────────────────────────────────────────
# RELEVANT HISTORICAL MEMORIES
# ─────────────────────────────────────────────

latest_entry_id = st.session_state.latest_entry_id

if latest_entry_id is not None:
    st.divider()
    st.subheader("Relevant Historical Memories")

    try:
        from src.retrieval_engine import retrieve_similar_entries

        latest_entry = next(
            (
                entry for entry in storage.get_entries()
                if entry["id"] == latest_entry_id
            ),
            None,
        )

        if latest_entry:
            memories = retrieve_similar_entries(
                latest_entry["text"],
                top_k=5,
                min_similarity=0.25,
                exclude_entry_id=latest_entry_id,
            )

            if memories:
                for memory in memories:
                    with st.expander(
                        f"Entry #{memory['id']} — "
                        f"Similarity: {memory['similarity']:.2f}"
                    ):
                        st.write(memory["text"])
                        st.caption(f"Date: {memory['timestamp']}")
                        st.write("**Topics:**", ", ".join(memory["topics"]))
                        st.write("**Emotional state:**")
                        st.json(memory["emotional_state"])
            else:
                st.info("No sufficiently similar historical memories found.")

    except Exception as e:
        st.error(f"Memory retrieval failed: {e}")
