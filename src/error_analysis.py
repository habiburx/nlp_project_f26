"""Analyze saved model mistakes with LIME or transformer attention.

Run ``python src/error_analysis.py`` after generating test predictions with
``src/evaluation.py``.
"""

import argparse
import csv
import html
import json
import math
from pathlib import Path
from typing import Any

if __package__:
    from .models import (
        LABELS,
        MODEL_DIR,
        PROCESSED_DATA_DIR,
        page_chunks,
        record_text,
        select_device,
    )
else:
    from models import (
        LABELS,
        MODEL_DIR,
        PROCESSED_DATA_DIR,
        page_chunks,
        record_text,
        select_device,
    )


TEST_PATH = PROCESSED_DATA_DIR / "test.jsonl"
EVALUATION_DIR = MODEL_DIR / "evaluation"
ERROR_ANALYSIS_DIR = MODEL_DIR / "error_analysis"
MAX_EXPLANATION_CHARACTERS = 4_000
MAX_EXPLANATION_FEATURES = 10
MAX_ATTENTION_TOKENS = 20


def _read_predictions(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Prediction file not found: {path}")

    predictions = []
    seen_rows = set()
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            prediction = json.loads(line)
            for field in ("label", "predicted_label"):
                if prediction.get(field) not in LABELS:
                    raise ValueError(
                        f"{path}:{line_number} has invalid {field} "
                        f"{prediction.get(field)!r}"
                    )
            try:
                row = int(prediction["row"])
                score = float(prediction["yes_score"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"{path}:{line_number} must contain row and yes_score fields"
                ) from error
            if row < 0:
                raise ValueError(f"{path}:{line_number} has a negative row index")
            if row in seen_rows:
                raise ValueError(f"{path}:{line_number} duplicates row index {row}")
            if not math.isfinite(score):
                raise ValueError(f"{path}:{line_number} has a non-finite yes_score")
            seen_rows.add(row)
            predictions.append({**prediction, "row": row, "yes_score": score})

    if not predictions:
        raise ValueError(f"No predictions found in {path}")
    return predictions


def _select_error_rows(
    predictions: list[dict[str, Any]], examples_per_error: int
) -> list[dict[str, Any]]:
    if examples_per_error < 0:
        raise ValueError("examples_per_error must be non-negative")

    false_positives = sorted(
        (
            row
            for row in predictions
            if row["label"] == "no" and row["predicted_label"] == "yes"
        ),
        key=lambda row: row["yes_score"],
        reverse=True,
    )[:examples_per_error]
    false_negatives = sorted(
        (
            row
            for row in predictions
            if row["label"] == "yes" and row["predicted_label"] == "no"
        ),
        key=lambda row: row["yes_score"],
    )[:examples_per_error]
    return [
        {**row, "error_type": error_type}
        for error_type, rows in (
            ("false_positive", false_positives),
            ("false_negative", false_negatives),
        )
        for row in rows
    ]


def _load_selected_records(
    test_path: Path, selected_rows: list[dict[str, Any]]
) -> dict[int, dict[str, Any]]:
    wanted = {row["row"]: row for row in selected_rows}
    if any(row < 0 for row in wanted):
        raise ValueError("Prediction rows must use non-negative, zero-based indices")

    records: dict[int, dict[str, Any]] = {}
    with test_path.open(encoding="utf-8") as source:
        for row_index, line in enumerate(source):
            if row_index not in wanted:
                continue
            record = json.loads(line)
            if record.get("label") != wanted[row_index]["label"]:
                raise ValueError(
                    f"Prediction label does not match test row {row_index} "
                    f"in {test_path}"
                )
            records[row_index] = record

    missing = sorted(set(wanted) - set(records))
    if missing:
        raise ValueError(
            f"Prediction rows are outside {test_path} range: {missing[:10]}"
        )
    return records


def _explanation_text(text: str) -> tuple[str, bool]:
    if len(text) <= MAX_EXPLANATION_CHARACTERS:
        return text, False
    head_size = MAX_EXPLANATION_CHARACTERS * 3 // 4
    tail_size = MAX_EXPLANATION_CHARACTERS - head_size
    return (
        text[:head_size] + "\n[... middle omitted for explanation ...]\n" + text[-tail_size:],
        True,
    )


def _load_tfidf_model(model_name: str) -> dict[str, Any] | None:
    model_path = MODEL_DIR / "tfidf_models" / f"{model_name}.joblib"
    if not model_path.is_file():
        return None

    try:
        import joblib
    except ImportError as error:
        raise ImportError(
            "TF-IDF explanations require joblib and scikit-learn; install with "
            "`python -m pip install joblib scikit-learn`."
        ) from error
    return joblib.load(model_path)


def _prediction_function(model: dict[str, Any]):
    import numpy as np

    vectorizer = model["vectorizer"]
    classifier = model["classifier"]
    classes = list(classifier.classes_)
    if set(classes) != set(LABELS):
        raise ValueError(f"Saved model has unexpected classes: {classes}")
    yes_index = classes.index("yes")

    def predict_proba(texts: list[str]):
        features = vectorizer.transform(texts)
        if hasattr(classifier, "predict_proba"):
            return classifier.predict_proba(features)

        margins = classifier.decision_function(features)
        if yes_index == 0:
            margins = -margins
        probability_yes = [
            1.0 / (1.0 + math.exp(-max(-700.0, min(700.0, float(margin)))))
            for margin in margins
        ]
        return np.column_stack((1.0 - np.asarray(probability_yes), probability_yes))

    return predict_proba


def _lime_explainer():
    try:
        from lime.lime_text import LimeTextExplainer
    except ImportError as error:
        raise ImportError(
            "Install LIME to explain individual TF-IDF errors: "
            "`python -m pip install lime`."
        ) from error
    return LimeTextExplainer(class_names=["no", "yes"])


def _lime_explanation(
    explainer: Any, predict_proba: Any, text: str, num_samples: int
) -> tuple[list[dict[str, Any]], bool]:
    explainable_text, truncated = _explanation_text(text)
    explanation = explainer.explain_instance(
        explainable_text,
        predict_proba,
        labels=(1,),
        num_features=MAX_EXPLANATION_FEATURES,
        num_samples=num_samples,
    )
    feature_rows = [
        {"feature": feature, "weight_toward_yes": float(weight)}
        for feature, weight in explanation.as_list(label=1)
    ]
    return feature_rows, truncated


def _global_feature_weights(model: dict[str, Any]) -> list[dict[str, Any]]:
    import numpy as np

    vectorizer = model["vectorizer"]
    classifier = model["classifier"]
    classes = list(classifier.classes_)
    if set(classes) != set(LABELS):
        raise ValueError(f"Saved model has unexpected classes: {classes}")

    feature_names = vectorizer.get_feature_names_out()
    coefficients = np.asarray(classifier.coef_).reshape(-1)
    if len(feature_names) != len(coefficients):
        raise ValueError("Saved model feature names do not match its coefficients")
    toward_yes = 1 if classes.index("yes") == 1 else -1

    rows = []
    for name, coefficient in zip(feature_names, coefficients, strict=True):
        if not name.startswith("word__"):
            continue
        weight = float(coefficient) * toward_yes
        rows.append(
            {
                "direction": "toward_yes" if weight >= 0 else "toward_no",
                "feature": name.removeprefix("word__"),
                "weight": weight,
            }
        )
    return rows


def _transformer_checkpoint(model_name: str) -> Path | None:
    checkpoints = {
        "transformer_distilbert_model": MODEL_DIR / "distilbert_model",
        "transformer_transformer_model": MODEL_DIR / "transformer_model",
    }
    checkpoint = checkpoints.get(model_name)
    return checkpoint if checkpoint is not None and checkpoint.is_dir() else None


def _transformer_attention_explainer(checkpoint: Path):
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as error:
        raise ImportError(
            "Transformer attention analysis requires torch and transformers; "
            "install with `python -m pip install torch transformers`."
        ) from error

    device = select_device(torch)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, output_attentions=True
    )
    model.to(device)
    model.eval()
    special_tokens = set(tokenizer.all_special_ids)

    def explain(text: str, predicted_label: str) -> list[dict[str, Any]]:
        chunks = page_chunks(tokenizer, text)
        predicted_id = LABELS.index(predicted_label)
        chosen_logit = float("-inf")
        chosen_attention = None
        chosen_input_ids = None

        with torch.no_grad():
            for chunk in chunks:
                model_inputs = tokenizer.pad([chunk], return_tensors="pt")
                model_inputs = {
                    key: value.to(device) for key, value in model_inputs.items()
                }
                output = model(**model_inputs, output_attentions=True)
                attentions = output.attentions
                if not attentions:
                    raise RuntimeError(
                        "The transformer did not return attention weights"
                    )
                chunk_logit = float(output.logits[0, predicted_id].cpu())
                if chunk_logit > chosen_logit:
                    chosen_logit = chunk_logit
                    chosen_attention = attentions[-1][0].mean(dim=0)[0].cpu()
                    chosen_input_ids = model_inputs["input_ids"][0].cpu().tolist()

        if chosen_attention is None or chosen_input_ids is None:
            return []
        token_scores = [
            {
                "token": token,
                "attention": float(score),
            }
            for token_id, token, score in zip(
                chosen_input_ids,
                tokenizer.convert_ids_to_tokens(chosen_input_ids),
                chosen_attention.tolist(),
                strict=True,
            )
            if token_id not in special_tokens and token.strip()
        ]
        return sorted(
            token_scores, key=lambda item: item["attention"], reverse=True
        )[:MAX_ATTENTION_TOKENS]

    return explain


def _write_csv(
    path: Path, rows: list[dict[str, Any]], fields: tuple[str, ...]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_html(
    path: Path,
    model_name: str,
    examples: list[dict[str, Any]],
    global_features: list[dict[str, Any]],
) -> None:
    sections = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>Model error analysis</title>",
        "<style>body{font:15px sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem}"
        "table{border-collapse:collapse;width:100%;margin:1rem 0}"
        "th,td{border:1px solid #ccc;padding:.4rem;text-align:left}"
        "section{border-top:1px solid #aaa;padding:1rem 0}pre{white-space:pre-wrap}"
        ".false_positive{color:#a44}.false_negative{color:#357}</style>",
        "</head><body>",
        f"<h1>Error analysis: {html.escape(model_name)}</h1>",
        "<p>TF-IDF examples use LIME and transformer examples show last-layer "
        "CLS-token attention. These are diagnostic signals, not causal proof. "
        "Long excerpts are truncated for readability.</p>",
    ]
    if global_features:
        sections.extend(
            [
                "<h2>Global TF-IDF word weights</h2>",
                "<table><tr><th>Direction</th><th>Feature</th><th>Weight</th></tr>",
            ]
        )
        for feature in sorted(
            global_features, key=lambda item: abs(item["weight"]), reverse=True
        )[:40]:
            sections.append(
                "<tr><td>{}</td><td>{}</td><td>{:.5f}</td></tr>".format(
                    html.escape(feature["direction"]),
                    html.escape(feature["feature"]),
                    feature["weight"],
                )
            )
        sections.append("</table>")

    sections.append("<h2>Selected mistakes</h2>")
    for example in examples:
        sections.extend(
            [
                f"<section class='{html.escape(example['error_type'])}'>",
                f"<h3>{html.escape(example['error_type'].replace('_', ' '))} "
                f"— test row {example['row']}</h3>",
                f"<p>True: <b>{html.escape(example['label'])}</b>; predicted: "
                f"<b>{html.escape(example['predicted_label'])}</b>; yes score: "
                f"{example['yes_score']:.4f}</p>",
                f"<p>Views: {html.escape(example['view_summary'])}</p>",
                f"<p>Explanation method: "
                f"{html.escape(example['explanation_method'])}</p>",
            ]
        )
        if example["lime_features"]:
            sections.extend(
                [
                    "<table><tr><th>LIME feature</th>"
                    "<th>Weight toward yes</th></tr>"
                ]
            )
            for feature in example["lime_features"]:
                sections.append(
                    f"<tr><td>{html.escape(feature['feature'])}</td>"
                    f"<td>{feature['weight_toward_yes']:.5f}</td></tr>"
                )
            sections.append("</table>")
        if example["attention_tokens"]:
            sections.append(
                "<table><tr><th>Token</th>"
                "<th>Last-layer CLS attention</th></tr>"
            )
            for token in example["attention_tokens"]:
                sections.append(
                    f"<tr><td>{html.escape(token['token'])}</td>"
                    f"<td>{token['attention']:.6f}</td></tr>"
                )
            sections.append("</table>")
        sections.extend(
            [
                f"<pre>{html.escape(example['excerpt'])}</pre>",
                "</section>",
            ]
        )
    sections.append("</body></html>")
    path.write_text("\n".join(sections), encoding="utf-8")


def analyze_model(
    prediction_path: Path,
    examples_per_error: int = 3,
    num_samples: int = 300,
) -> Path:
    if examples_per_error < 0:
        raise ValueError("examples_per_error must be non-negative")
    if num_samples < 50:
        raise ValueError("num_samples must be at least 50 for LIME")

    suffix = "_predictions.jsonl"
    if not prediction_path.name.endswith(suffix):
        raise ValueError(f"Prediction file must end with {suffix!r}: {prediction_path}")
    model_name = prediction_path.name.removesuffix(suffix)
    predictions = _read_predictions(prediction_path)
    selected = _select_error_rows(predictions, examples_per_error)
    records = _load_selected_records(TEST_PATH, selected)

    saved_model = _load_tfidf_model(model_name)
    checkpoint = _transformer_checkpoint(model_name)
    lime = None
    predict_proba = None
    attention_explain = None
    global_features: list[dict[str, Any]] = []

    if saved_model is not None:
        lime = _lime_explainer()
        predict_proba = _prediction_function(saved_model)
        global_features = _global_feature_weights(saved_model)
    elif checkpoint is not None:
        attention_explain = _transformer_attention_explainer(checkpoint)

    examples = []
    for prediction in selected:
        record = records[prediction["row"]]
        text = record_text(record)
        explainable_text, truncated = _explanation_text(text)
        lime_features = []
        attention_tokens = []
        explanation_truncated = False

        if lime is not None and predict_proba is not None:
            lime_features, explanation_truncated = _lime_explanation(
                lime, predict_proba, text, num_samples
            )
            explanation_method = "LIME local surrogate"
        elif attention_explain is not None:
            attention_tokens = attention_explain(
                text, prediction["predicted_label"]
            )
            explanation_method = "Last-layer CLS-token attention"
        else:
            explanation_method = (
                "Unavailable: matching saved model artifact not found"
            )

        examples.append(
            {
                **prediction,
                "view_summary": (
                    f"visible chars={len(record.get('visible_text', ''))}, "
                    f"comments={len(record.get('comments', []))}, "
                    f"hidden elements={len(record.get('hidden_elements', []))}, "
                    f"attribute values={len(record.get('attribute_values', []))}"
                ),
                "excerpt": explainable_text,
                "excerpt_truncated": truncated,
                "explanation_truncated": explanation_truncated,
                "explanation_method": explanation_method,
                "lime_features": lime_features,
                "attention_tokens": attention_tokens,
            }
        )

    output_dir = ERROR_ANALYSIS_DIR / model_name
    output_dir.mkdir(parents=True, exist_ok=True)
    false_positives = sum(
        row["label"] == "no" and row["predicted_label"] == "yes"
        for row in predictions
    )
    false_negatives = sum(
        row["label"] == "yes" and row["predicted_label"] == "no"
        for row in predictions
    )
    summary = {
        "model": model_name,
        "total_examples": len(predictions),
        "total_false_positives": false_positives,
        "total_false_negatives": false_negatives,
        "analyzed_examples": len(examples),
        "analyzed_false_positives": sum(
            row["error_type"] == "false_positive" for row in examples
        ),
        "analyzed_false_negatives": sum(
            row["error_type"] == "false_negative" for row in examples
        ),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    mistake_fields = (
        "row",
        "error_type",
        "label",
        "predicted_label",
        "yes_score",
        "view_summary",
        "excerpt",
        "excerpt_truncated",
        "explanation_truncated",
        "explanation_method",
    )
    _write_csv(output_dir / "mistakes.csv", examples, mistake_fields)
    if global_features:
        _write_csv(
            output_dir / "global_feature_weights.csv",
            global_features,
            ("direction", "feature", "weight"),
        )
    _write_html(
        output_dir / "report.html", model_name, examples, global_features
    )
    print(
        f"{model_name}: {false_positives} false positives, "
        f"{false_negatives} false negatives; saved {len(examples)} "
        f"example explanations to {output_dir}"
    )
    if saved_model is None and attention_explain is None:
        print(
            "No matching saved model found; local explanations were unavailable."
        )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions",
        type=Path,
        action="append",
        help="prediction JSONL file; repeat to analyze multiple models (default: all)",
    )
    parser.add_argument(
        "--examples-per-error",
        type=int,
        default=3,
        help="number of most confident false positives and false negatives to explain per model",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=300,
        help="number of LIME perturbations per analyzed example",
    )
    args = parser.parse_args()

    prediction_paths = args.predictions or sorted(
        EVALUATION_DIR.glob("*_predictions.jsonl")
    )
    if not prediction_paths:
        raise FileNotFoundError(
            f"No prediction files found in {EVALUATION_DIR}; "
            "run src/evaluation.py first."
        )
    seen_models = set()
    for prediction_path in prediction_paths:
        model_name = prediction_path.name.removesuffix("_predictions.jsonl")
        if model_name in seen_models:
            raise ValueError(f"Duplicate predictions supplied for {model_name}")
        seen_models.add(model_name)
        analyze_model(
            prediction_path,
            examples_per_error=args.examples_per_error,
            num_samples=args.num_samples,
        )


if __name__ == "__main__":
    main()
