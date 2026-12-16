import pytest

from src.dataset_loader import (
    load_label_mapping,
    load_goemotions_split,
)


@pytest.fixture
def sample_dataset(tmp_path):
    labels = [
        "admiration",
        "amusement",
        "anger",
        "annoyance",
        "approval",
        "caring",
        "confusion",
        "curiosity",
        "desire",
        "disappointment",
        "disapproval",
        "disgust",
        "embarrassment",
        "excitement",
        "fear",
        "gratitude",
        "grief",
        "joy",
        "love",
        "nervousness",
        "optimism",
        "pride",
        "realization",
        "relief",
        "remorse",
        "sadness",
        "surprise",
        "neutral",
    ]

    (tmp_path / "emotions.txt").write_text(
        "\n".join(labels),
        encoding="utf-8",
    )

    (tmp_path / "train.tsv").write_text(
        "I feel happy\t1,17\texample_1\n"
        "Nothing special\t27\texample_2\n",
        encoding="utf-8",
    )

    return tmp_path


def test_load_label_mapping(sample_dataset):
    labels = load_label_mapping(sample_dataset)

    assert len(labels) == 28
    assert labels[0] == "admiration"
    assert labels[27] == "neutral"


def test_load_split(sample_dataset):
    records = load_goemotions_split("train", sample_dataset)

    assert len(records) == 2
    assert records[0]["text"] == "I feel happy"
    assert records[0]["labels"] == ["amusement", "joy"]
    assert records[0]["label_ids"] == [1, 17]


def test_preserves_multiple_labels(sample_dataset):
    records = load_goemotions_split("train", sample_dataset)

    assert len(records[0]["labels"]) == 2


def test_preserves_example_id(sample_dataset):
    records = load_goemotions_split("train", sample_dataset)

    assert records[0]["example_id"] == "example_1"


def test_invalid_split_raises_error(sample_dataset):
    with pytest.raises(ValueError):
        load_goemotions_split("unknown", sample_dataset)


def test_missing_split_raises_error(sample_dataset):
    with pytest.raises(FileNotFoundError):
        load_goemotions_split("test", sample_dataset)
