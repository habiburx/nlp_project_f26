"""Extract separate HTML views into processed JSONL files.

Requires ``beautifulsoup4`` and ``pyarrow``. Read in small Parquet
batches, then each HTML document is parsed individually to bound peak memory.

"""

import json
import re
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from bs4 import BeautifulSoup, Comment, NavigableString, Tag


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" 
RAW_DATA_FALLBACK_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed" 
SPLITS = ("train", "test")
BATCH_SIZE = 16
NON_VISIBLE_TAGS = {"head", "script", "style", "noscript", "template"}


# Check whether an HTML tag is hidden through attributes or inline CSS.
def _is_hidden(tag: Tag) -> bool:
    if tag.has_attr("hidden") or str(tag.get("aria-hidden", "")).lower() == "true":
        return True

    if tag.name == "input" and str(tag.get("type", "")).lower() == "hidden":
        return True

    styles = {}
    for declaration in str(tag.get("style", "")).split(";"):
        property_name, separator, value = declaration.partition(":")
        if separator:
            styles[property_name.strip().lower()] = value.strip().lower()

    if styles.get("display") == "none":
        return True
    if styles.get("visibility") in {"hidden", "collapse"}:
        return True
    if styles.get("opacity") in {"0", "0.0", "0%"}:
        return True

    return False


# Check whether any ancestor of an HTML tag is hidden.
def _has_hidden_ancestor(tag: Tag) -> bool:
    parent = tag.parent
    while isinstance(parent, Tag):
        if _is_hidden(parent):
            return True
        parent = parent.parent
    return False


# Determine whether an HTML tag is in a hidden or non-visible context.
def _is_invisible_context(tag: Tag) -> bool:
    current: Tag | None = tag
    while current is not None:
        if current.name in NON_VISIBLE_TAGS or _is_hidden(current):
            return True
        parent = current.parent
        current = parent if isinstance(parent, Tag) else None
    return False


# Parse HTML and extract the visible text and auxiliary data views.
def extract_views(html: str) -> dict[str, Any]:
    """Extract visible text, comments, hidden markup, and selected attributes."""
    soup = BeautifulSoup(html, "html.parser")
    comments = [str(node) for node in soup.find_all(string=lambda value: isinstance(value, Comment))]

    hidden_elements = [
        str(tag)
        for tag in soup.find_all(True)
        if _is_hidden(tag) and not _has_hidden_ancestor(tag)
    ]

    visible_parts = []
    for node in soup.descendants:
        if not isinstance(node, NavigableString) or isinstance(node, Comment):
            continue
        parent = node.parent
        if not isinstance(parent, Tag) or _is_invisible_context(parent):
            continue
        text = str(node).strip()
        if text:
            visible_parts.append(text)

    attribute_values = []
    for tag in soup.find_all(True):
        for name, value in tag.attrs.items():
            if name.startswith("data-") or name in {"alt", "title"}:
                if isinstance(value, list):
                    value = " ".join(str(item) for item in value)
                attribute_values.append(
                    {"tag": tag.name, "attribute": name, "value": str(value)}
                )

    return {
        "visible_text": re.sub(r"\s+", " ", " ".join(visible_parts)).strip(),
        "comments": comments,
        "hidden_elements": hidden_elements,
        "attribute_values": attribute_values,
    }


# Read validated records from a Parquet file and yield extracted views.
def _iter_records(parquet_path: Path) -> Iterator[dict[str, Any]]:
    parquet_file = pq.ParquetFile(parquet_path)
    required_columns = {"content", "label"}
    missing_columns = required_columns.difference(parquet_file.schema_arrow.names)
    if missing_columns:
        raise ValueError(
            f"{parquet_path} is missing required columns: {', '.join(sorted(missing_columns))}"
        )

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE, columns=["content", "label"]
    ):
        for row in batch.to_pylist():
            html = row["content"]
            if not isinstance(html, str):
                raise ValueError(f"{parquet_path} contains a non-string content value")
            yield {"label": row["label"], **extract_views(html)}


# Process one data split and write its records to an atomic JSONL file.
def preprocess_split(
    split: str,
    raw_dir: Path = RAW_DATA_DIR,
    output_dir: Path = PROCESSED_DATA_DIR,
) -> Path:
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {', '.join(SPLITS)}")

    source = raw_dir / f"{split}.parquet"
    if not source.is_file():
        fallback_source = RAW_DATA_FALLBACK_DIR / f"{split}.parquet"
        if raw_dir == RAW_DATA_DIR and fallback_source.is_file():
            source = fallback_source
        else:
            raise FileNotFoundError(f"Dataset split not found: {source}")

    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"{split}.jsonl"
    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_dir,
            prefix=f".{split}.",
            suffix=".part",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            for record in _iter_records(source):
                temporary_file.write(json.dumps(record, ensure_ascii=False) + "\n")

        temporary_path.replace(destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    print(f"Saved {destination}")
    return destination


# Process the configured train and test dataset splits.
def preprocess_dataset() -> list[Path]:
    """Process both dataset splits."""
    return [preprocess_split(split) for split in SPLITS]


if __name__ == "__main__":
    preprocess_dataset()