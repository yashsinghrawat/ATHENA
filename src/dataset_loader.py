import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "external" / "goemotions"

VALID_SPLITS = {
    "train": "train.tsv",
    "validation": "dev.tsv",
    "test": "test.tsv",
}


def load_label_mapping(data_dir=DEFAULT_DATA_DIR):
    """Load the official GoEmotions label mapping."""
    label_file = Path(data_dir) / "emotions.txt"

    if not label_file.exists():
        raise FileNotFoundError(f"Label mapping not found: {label_file}")

    with label_file.open(encoding="utf-8") as file:
        labels = [line.strip() for line in file if line.strip()]

    if len(labels) != 28:
        raise ValueError(
            f"Expected 28 emotion labels, found {len(labels)}"
        )

    return labels


def load_goemotions_split(split, data_dir=DEFAULT_DATA_DIR):
    """
    Load one GoEmotions split.

    Returns a list of dictionaries containing:
    - text
    - label_ids
    - labels
    - example_id

    Multi-label annotations are preserved.
    """
    if split not in VALID_SPLITS:
        raise ValueError(
            f"Invalid split '{split}'. Choose from {list(VALID_SPLITS)}"
        )

    data_dir = Path(data_dir)
    file_path = data_dir / VALID_SPLITS[split]

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset split not found: {file_path}")

    label_mapping = load_label_mapping(data_dir)
    records = []

    with file_path.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file, delimiter="\t")

        for line_number, row in enumerate(reader, start=1):
            if len(row) != 3:
                raise ValueError(
                    f"Malformed row at line {line_number}: "
                    f"expected 3 columns, found {len(row)}"
                )

            text, raw_labels, example_id = row

            try:
                label_ids = [
                    int(value.strip())
                    for value in raw_labels.split(",")
                ]
            except ValueError as exc:
                raise ValueError(
                    f"Invalid label ID at line {line_number}"
                ) from exc

            if not label_ids:
                raise ValueError(
                    f"Missing labels at line {line_number}"
                )

            if any(
                label_id < 0 or label_id >= len(label_mapping)
                for label_id in label_ids
            ):
                raise ValueError(
                    f"Out-of-range label ID at line {line_number}"
                )

            records.append({
                "text": text,
                "label_ids": label_ids,
                "labels": [label_mapping[i] for i in label_ids],
                "example_id": example_id,
            })

    return records
