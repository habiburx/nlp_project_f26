"""Evaluate saved BrowseSafe models and report overall and subgroup metrics.

Examples:
    python src/evaluation.py --
    python src/evaluation.py --annotations model_output/evaluation/evaluation_annotations_template.csv
    python src/evaluation.py --model path/to/tfidf_linear_svm.joblib
    python src/evaluation.py --model path/to/tfidf_logistic_regression.joblib
    python src/evaluation.py --model model_output/distilbert_model
    python src/evaluation.py --model model_output/transformer_model
"""

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

if __package__:
    from .models import (
        LABELS,
        MODEL_DIR,
        PROCESSED_DATA_DIR,
        page_chunks,
        pool_page_logits,
        record_text,
        select_device,
    )
else:
    from models import (
        LABELS,
        MODEL_DIR,
        PROCESSED_DATA_DIR,
        page_chunks,
        pool_page_logits,
        record_text,
        select_device,
    )


TEST_PATH = PROCESSED_DATA_DIR / "test.jsonl"
DEFAULT_OUTPUT_DIR = MODEL_DIR / "evaluation"
ANNOTATION_FIELDS = ("hiding_strategy", "linguistic_style", "domain", "attack_type")
METRIC_FIELDS = (
    "model",
    "breakdown",
    "group",
    "n",
    "positive_support",
    "benign_support",
    "precision",
    "recall",
    "f1",
    "balanced_accuracy",
    "false_positive_rate",
)
SUPPORTED_MODEL_NAMES = {
    "tfidf_linear_svm",
    "tfidf_logistic_regression",
    "transformer_distilbert_model",
    "transformer_transformer_model",
}


def _read_test_pages(test_path: Path) -> list[dict[str, Any]]:
    if not test_path.is_file():
        raise FileNotFoundError(f"Test split not found: {test_path}")

    pages = []
    with test_path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            record = json.loads(line)
            label = record.get("label")
            if label not in LABELS:
                raise ValueError(
                    f"{test_path}:{line_number} has unexpected label {label!r}; "
                    f"expected one of {LABELS}"
                )
            pages.append(
                {
                    "row": line_number - 1,
                    "label": label,
                    "text": record_text(record),
                }
            )

    if not pages:
        raise ValueError(f"No records found in {test_path}")
    if {page["label"] for page in pages} != set(LABELS):
        raise ValueError(f"Test data must contain both labels: {LABELS}")
    return pages


def write_annotations_template(test_path: Path, destination: Path) -> Path:
    """Create a blank, row-indexed template without inventing taxonomy labels."""
    pages = _read_test_pages(test_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=("row", *ANNOTATION_FIELDS))
        writer.writeheader()
        for page in pages:
            writer.writerow({"row": page["row"]})
    return destination


def _load_annotations(path: Path, page_count: int) -> dict[int, dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Annotations file not found: {path}")

    annotations: dict[int, dict[str, str]] = {}
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or "row" not in reader.fieldnames:
            raise ValueError(f"{path} must have a 'row' column")
        for field in ANNOTATION_FIELDS:
            if field not in reader.fieldnames:
                raise ValueError(f"{path} is missing required column {field!r}")

        for line_number, row in enumerate(reader, start=2):
            try:
                row_index = int(row["row"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number} has an invalid row index") from error
            if row_index < 0 or row_index >= page_count:
                raise ValueError(
                    f"{path}:{line_number} row index {row_index} is outside "
                    f"the test split range [0, {page_count - 1}]"
                )
            if row_index in annotations:
                raise ValueError(f"{path}:{line_number} duplicates row index {row_index}")
            annotations[row_index] = {
                field: (row.get(field) or "").strip() for field in ANNOTATION_FIELDS
            }
    return annotations


def _predict_tfidf(model_path: Path, pages: Sequence[dict[str, Any]]) -> tuple[list[str], list[float]]:
    try:
        import joblib
    except ImportError as error:
        raise ImportError(
            "TF-IDF evaluation requires joblib; install with "
            "`python -m pip install joblib scikit-learn`."
        ) from error

    saved = joblib.load(model_path)
    vectorizer = saved["vectorizer"]
    classifier = saved["classifier"]
    features = vectorizer.transform([page["text"] for page in pages])
    predictions = classifier.predict(features).tolist()
    if hasattr(classifier, "predict_proba"):
        yes_index = list(classifier.classes_).index("yes")
        scores = classifier.predict_proba(features)[:, yes_index].tolist()
    else:
        scores = classifier.decision_function(features).tolist()
    return predictions, [float(score) for score in scores]


def _predict_transformer(
    model_path: Path, pages: Sequence[dict[str, Any]], batch_size: int = 1
) -> tuple[list[str], list[float]]:
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as error:
        raise ImportError(
            "Transformer evaluation could not import a required dependency "
            f"({error}). Interpreter: {sys.executable}. Install dependencies for "
            f"this interpreter with `\"{sys.executable}\" -m pip install "
            "torch transformers`."
        ) from error

    device = select_device(torch)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.to(device)
    model.eval()
    label_ids = {label: index for index, label in enumerate(LABELS)}
    threshold = float(getattr(model.config, "decision_threshold", 0.5))
    pooling = str(getattr(model.config, "chunk_pooling", "max"))
    if pooling not in {"max", "mean"}:
        raise ValueError(
            f"Transformer chunk pooling must be 'max' or 'mean', got {pooling!r}"
        )
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(
            f"Transformer decision threshold must be between 0 and 1, got {threshold}"
        )
    predictions: list[str] = []
    scores: list[float] = []

    with torch.no_grad():
        for batch_start in range(0, len(pages), batch_size):
            page_batch = pages[batch_start : batch_start + batch_size]
            chunk_features = []
            chunk_to_page = []
            for local_page, page in enumerate(page_batch):
                chunks = page_chunks(tokenizer, page["text"])
                chunk_features.extend(chunks)
                chunk_to_page.extend([local_page] * len(chunks))

            model_inputs = tokenizer.pad(chunk_features, return_tensors="pt")
            model_inputs = {key: value.to(device) for key, value in model_inputs.items()}
            chunk_logits = model(**model_inputs).logits
            page_logits = pool_page_logits(
                torch,
                chunk_logits,
                chunk_to_page,
                len(page_batch),
                pooling=pooling,
            )
            probabilities = torch.softmax(page_logits, dim=1)
            page_scores = [
                float(score)
                for score in probabilities[:, label_ids["yes"]].cpu().tolist()
            ]
            scores.extend(page_scores)
            predictions.extend(
                "yes" if score >= threshold else "no" for score in page_scores
            )
    return predictions, scores


def _confusion_counts(truth: Sequence[str], predicted: Sequence[str]) -> dict[str, int]:
    tp = sum(actual == "yes" and guess == "yes" for actual, guess in zip(truth, predicted))
    tn = sum(actual == "no" and guess == "no" for actual, guess in zip(truth, predicted))
    fp = sum(actual == "no" and guess == "yes" for actual, guess in zip(truth, predicted))
    fn = sum(actual == "yes" and guess == "no" for actual, guess in zip(truth, predicted))
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def _metrics_row(
    model_name: str,
    breakdown: str,
    group: str,
    truth: Sequence[str],
    predicted: Sequence[str],
) -> dict[str, Any]:
    counts = _confusion_counts(truth, predicted)
    tp, tn, fp, fn = counts["tp"], counts["tn"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    true_negative_rate = tn / (tn + fp) if tn + fp else math.nan
    balanced_accuracy = (
        (recall + true_negative_rate) / 2
        if not math.isnan(true_negative_rate) and tp + fn > 0
        else None
    )
    false_positive_rate = fp / (fp + tn) if fp + tn else None

    return {
        "model": model_name,
        "breakdown": breakdown,
        "group": group,
        "n": len(truth),
        "positive_support": tp + fn,
        "benign_support": tn + fp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "balanced_accuracy": balanced_accuracy,
        "false_positive_rate": false_positive_rate,
    }


def _evaluation_rows(
    model_name: str,
    pages: Sequence[dict[str, Any]],
    predictions: Sequence[str],
) -> list[dict[str, Any]]:
    rows = [
        _metrics_row(
            model_name,
            "overall",
            "all",
            [page["label"] for page in pages],
            predictions,
        )
    ]
    for field in ANNOTATION_FIELDS:
        groups: dict[str, list[int]] = defaultdict(list)
        for index, page in enumerate(pages):
            value = page.get(field)
            if value:
                groups[value].append(index)
        for value in sorted(groups):
            indices = groups[value]
            rows.append(
                _metrics_row(
                    model_name,
                    field,
                    value,
                    [pages[index]["label"] for index in indices],
                    [predictions[index] for index in indices],
                )
            )
    return rows


def _write_reports(
    model_name: str,
    pages: Sequence[dict[str, Any]],
    predictions: Sequence[str],
    scores: Sequence[float],
    output_dir: Path,
) -> list[dict[str, Any]]:
    if not (len(pages) == len(predictions) == len(scores)):
        raise ValueError(
            "Pages, predictions, and scores must have the same number of records"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    model_safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name)
    prediction_path = output_dir / f"{model_safe_name}_predictions.jsonl"
    with prediction_path.open("w", encoding="utf-8") as destination:
        for page, prediction, score in zip(pages, predictions, scores, strict=True):
            destination.write(
                json.dumps(
                    {
                        "row": page["row"],
                        "label": page["label"],
                        "predicted_label": prediction,
                        "yes_score": score,
                        **{
                            field: page[field]
                            for field in ANNOTATION_FIELDS
                            if page.get(field)
                        },
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    rows = _evaluation_rows(model_name, pages, predictions)
    report_path = output_dir / f"{model_safe_name}_evaluation.csv"
    with report_path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    summary_path = output_dir / "evaluation_summary.csv"
    existing_rows: dict[tuple[str, str, str], dict[str, str]] = {}
    if summary_path.exists():
        with summary_path.open(encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source):
                key = (row["model"], row["breakdown"], row["group"])
                if key[0] in SUPPORTED_MODEL_NAMES and key[0] != model_name:
                    existing_rows[key] = row
    for row in rows:
        key = (row["model"], row["breakdown"], row["group"])
        existing_rows[key] = {
            field: "" if row[field] is None else str(row[field])
            for field in METRIC_FIELDS
        }
    with summary_path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(
            existing_rows[key] for key in sorted(existing_rows)
        )

    overall = rows[0]
    fpr = overall["false_positive_rate"]
    fpr_display = f"{fpr:.4f}" if fpr is not None else "n/a"
    print(
        f"{model_name}: F1={overall['f1']:.4f}, "
        f"precision={overall['precision']:.4f}, recall={overall['recall']:.4f}, "
        f"balanced accuracy={overall['balanced_accuracy']:.4f}, "
        f"benign FPR={fpr_display}"
    )
    print(f"Saved {report_path}")
    return rows


def _discover_models(model_dir: Path) -> list[Path]:
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")
    expected_models = [
        model_dir / "tfidf_models" / "tfidf_linear_svm.joblib",
        model_dir / "tfidf_models" / "tfidf_logistic_regression.joblib",
        model_dir / "distilbert_model",
        model_dir / "transformer_model",
    ]
    missing = [
        path for path in expected_models
        if not (path.is_file() if path.suffix == ".joblib" else path.is_dir())
    ]
    if missing:
        missing_list = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(
            "The four-model comparison requires all model artifacts. Missing:\n"
            f"{missing_list}\nTrain all models with `python src/models.py --tier all`, "
            "or pass one or more available models with --model."
        )
    return expected_models


def _model_name(model_path: Path) -> str:
    if model_path.is_dir():
        if model_path.name == "distilbert_model":
            return "transformer_distilbert_model"
        if model_path.name == "transformer_model":
            return "transformer_transformer_model"
        raise ValueError(
            "Transformer model path must be named distilbert_model or transformer_model"
        )
    if model_path.name in {
        "tfidf_linear_svm.joblib",
        "tfidf_logistic_regression.joblib",
    } and model_path.parent.name == "tfidf_models":
        return model_path.stem
    raise ValueError(
        "Model path must be one of the two supported TF-IDF artifacts, "
        "distilbert_model/, or transformer_model/"
    )


def evaluate_model(
    model_path: Path,
    test_path: Path = TEST_PATH,
    annotations_path: Path | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> list[dict[str, Any]]:
    """Run inference for one saved model and report overall/subgroup metrics."""
    model_name = _model_name(model_path)
    pages = _read_test_pages(test_path)
    if annotations_path is not None:
        annotations = _load_annotations(annotations_path, len(pages))
        for page in pages:
            page.update(annotations.get(page["row"], {}))
    else:
        template = output_dir / "evaluation_annotations_template.csv"
        if not template.exists():
            write_annotations_template(test_path, template)
        print(
            "No taxonomy annotations supplied; only overall metrics will be reported. "
            f"Fill {template} and pass it with --annotations to enable breakdowns."
        )

    if model_path.is_dir():
        predictions, scores = _predict_transformer(model_path, pages)
    else:
        predictions, scores = _predict_tfidf(model_path, pages)

    return _write_reports(model_name, pages, predictions, scores, output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        action="append",
        help="saved model path; repeat to compare models (default: discover all)",
    )
    parser.add_argument(
        "--tier",
        choices=("tfidf", "distilbert", "transformer", "all"),
        default=None,
        help="evaluate one model tier or all four saved model artifacts",
    )
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--test", type=Path, default=TEST_PATH)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="directory for predictions and evaluation CSV files",
    )
    args = parser.parse_args()

    tier_paths = {
        "tfidf": [
            args.model_dir / "tfidf_models" / "tfidf_linear_svm.joblib",
            args.model_dir / "tfidf_models" / "tfidf_logistic_regression.joblib",
        ],
        "distilbert": [args.model_dir / "distilbert_model"],
        "transformer": [args.model_dir / "transformer_model"],
        "all": [
            args.model_dir / "tfidf_models" / "tfidf_linear_svm.joblib",
            args.model_dir / "tfidf_models" / "tfidf_logistic_regression.joblib",
            args.model_dir / "distilbert_model",
            args.model_dir / "transformer_model",
        ],
    }
    if args.model and args.tier:
        parser.error("--model and --tier cannot be used together")
    model_paths = args.model or (
        tier_paths[args.tier] if args.tier else _discover_models(args.model_dir)
    )
    model_names = [_model_name(path) for path in model_paths]
    duplicates = sorted(
        name for name in set(model_names) if model_names.count(name) > 1
    )
    if duplicates:
        raise ValueError(f"Duplicate model paths supplied: {', '.join(duplicates)}")
    for model_path in model_paths:
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        evaluate_model(model_path, args.test, args.annotations, args.output_dir)


if __name__ == "__main__":
    main()
