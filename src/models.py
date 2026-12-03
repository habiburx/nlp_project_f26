"""Train and save BrowseSafe page classification models.

Examples:
    python -m pip install torch transformers
    python src/models.py --tier tfidf
    python src/models.py --tier distilbert
    python src/models.py --tier transformer
    python src/models.py --tier transformer --transformer-model microsoft/MiniLM-L12-H384-uncased
    python src/models.py --tier all

"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "model_output"
TRAIN_PATH = PROCESSED_DATA_DIR / "train.jsonl"
LABELS = ("no", "yes")
DEFAULT_TRANSFORMER = "microsoft/MiniLM-L12-H384-uncased"
MAX_LENGTH = 256
CHUNK_STRIDE = 64
MAX_CHUNKS_PER_PAGE = 8
TRAIN_BATCH_SIZE = 1
MIN_CUDA_FREE_GB = 3
VALIDATION_FRACTION = 0.1
DEFAULT_TRANSFORMER_EPOCHS = 3


def record_text(record: dict[str, Any]) -> str:
    """Combine the extracted page views into a single model input."""
    parts: list[str] = []
    visible_text = record.get("visible_text")
    if isinstance(visible_text, str):
        parts.append(visible_text)

    for key in ("comments", "hidden_elements"):
        values = record.get(key, [])
        if isinstance(values, list):
            parts.extend(str(value) for value in values)

    attributes = record.get("attribute_values", [])
    if isinstance(attributes, list):
        parts.extend(
            str(attribute["value"])
            for attribute in attributes
            if isinstance(attribute, dict) and "value" in attribute
        )
    return "\n".join(parts)


def load_training_pages(path: Path = TRAIN_PATH) -> list[tuple[str, str]]:
    """Load training labels and extracted page text from JSONL."""
    if not path.is_file():
        raise FileNotFoundError(f"Training split not found: {path}")

    pages = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            record = json.loads(line)
            label = record.get("label")
            if label not in LABELS:
                raise ValueError(
                    f"{path}:{line_number} has unexpected label {label!r}; "
                    f"expected one of {LABELS}"
                )
            pages.append((label, record_text(record)))

    if not pages:
        raise ValueError(f"No records found in {path}")
    if {label for label, _ in pages} != set(LABELS):
        raise ValueError(f"Training data must contain both labels: {LABELS}")
    return pages


def train_tfidf_models(
    train_path: Path = TRAIN_PATH,
    output_dir: Path = MODEL_DIR / "tfidf_models",
) -> list[Path]:
    """Train and save word+character TF-IDF logistic regression and SVM."""
    try:
        import joblib
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import FeatureUnion
        from sklearn.svm import LinearSVC
    except ImportError as error:
        raise ImportError(
            "The TF-IDF tier requires scikit-learn and joblib; install with "
            "`python -m pip install scikit-learn joblib`."
        ) from error

    pages = load_training_pages(train_path)
    labels = [label for label, _ in pages]
    texts = [text for _, text in pages]
    vectorizer = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=200_000,
                    sublinear_tf=True,
                ),
            ),
            (
                "character",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_features=200_000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    features = vectorizer.fit_transform(texts)
    classifiers = (
        (
            "tfidf_logistic_regression",
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        ),
        ("tfidf_linear_svm", LinearSVC(class_weight="balanced", random_state=42)),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    for name, classifier in classifiers:
        classifier.fit(features, labels)
        destination = output_dir / f"{name}.joblib"
        joblib.dump({"vectorizer": vectorizer, "classifier": classifier}, destination)
        saved_paths.append(destination)
        print(f"Saved {destination}")
    return saved_paths


def page_chunks(tokenizer: Any, text: str) -> list[dict[str, list[int]]]:
    """Tokenize a page into overlapping, capped chunks."""
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=MAX_LENGTH,
        stride=CHUNK_STRIDE,
        return_overflowing_tokens=True,
        padding=False,
    )
    input_ids = encoded["input_ids"]
    attention_masks = encoded["attention_mask"]
    if input_ids and isinstance(input_ids[0], int):
        input_ids = [input_ids]
        attention_masks = [attention_masks]

    if len(input_ids) > MAX_CHUNKS_PER_PAGE:
        indices = [
            round(index * (len(input_ids) - 1) / (MAX_CHUNKS_PER_PAGE - 1))
            for index in range(MAX_CHUNKS_PER_PAGE)
        ]
        input_ids = [input_ids[index] for index in indices]
        attention_masks = [attention_masks[index] for index in indices]

    return [
        {"input_ids": list(ids), "attention_mask": list(mask)}
        for ids, mask in zip(input_ids, attention_masks, strict=True)
    ]


def pool_page_logits(
    torch: Any,
    chunk_logits: Any,
    chunk_to_page: list[int],
    page_count: int,
    pooling: str = "max",
) -> Any:
    """Pool chunk logits into page logits with max or mean pooling."""
    if pooling not in {"max", "mean"}:
        raise ValueError("pooling must be 'max' or 'mean'")

    def pooled(logits: Any) -> Any:
        return logits.max(dim=0).values if pooling == "max" else logits.mean(dim=0)

    return torch.stack(
        [
            pooled(chunk_logits[
                torch.tensor(
                    [
                        index
                        for index, page_index in enumerate(chunk_to_page)
                        if page_index == page
                    ],
                    device=chunk_logits.device,
                )
            ])
            for page in range(page_count)
        ]
    )


def select_device(torch: Any, requested: str = "auto") -> Any:
    """Choose a device, avoiding CUDA when it lacks headroom for fine-tuning."""
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be 'auto', 'cpu', or 'cuda'")
    if requested == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        if requested == "cuda":
            raise RuntimeError("CUDA was requested but is not available")
        print("CUDA is unavailable; using CPU.")
        return torch.device("cpu")

    free_bytes, _ = torch.cuda.mem_get_info()
    free_gb = free_bytes / 1024**3
    if free_gb < MIN_CUDA_FREE_GB:
        if requested == "cuda":
            raise RuntimeError(
                f"CUDA was requested, but only {free_gb:.2f} GiB is free; "
                f"at least {MIN_CUDA_FREE_GB} GiB is recommended. Close other GPU "
                "workloads or use --device cpu."
            )
        print(
            f"Only {free_gb:.2f} GiB of CUDA memory is free; "
            "using CPU to avoid an out-of-memory error."
        )
        return torch.device("cpu")
    return torch.device("cuda")


def _split_training_pages(
    pages: list[tuple[str, str]], seed: int
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    randomizer = random.Random(seed)
    train_indices: list[int] = []
    validation_indices: list[int] = []
    for label in LABELS:
        indices = [index for index, (page_label, _) in enumerate(pages) if page_label == label]
        if len(indices) < 2:
            raise ValueError(
                f"At least two training examples per label are required; "
                f"found {len(indices)} for {label!r}"
            )
        randomizer.shuffle(indices)
        validation_count = max(1, round(len(indices) * VALIDATION_FRACTION))
        validation_indices.extend(indices[:validation_count])
        train_indices.extend(indices[validation_count:])

    randomizer.shuffle(train_indices)
    randomizer.shuffle(validation_indices)
    return (
        [pages[index] for index in train_indices],
        [pages[index] for index in validation_indices],
    )


def _transformer_page_scores(
    torch: Any,
    model: Any,
    tokenizer: Any,
    pages: list[tuple[str, str]],
    device: Any,
    pooling: str = "max",
) -> list[float]:
    scores = []
    label_ids = {label: index for index, label in enumerate(LABELS)}
    model.eval()
    with torch.no_grad():
        for _, text in pages:
            chunks = page_chunks(tokenizer, text)
            chunk_to_page = [0] * len(chunks)
            model_inputs = tokenizer.pad(chunks, return_tensors="pt")
            model_inputs = {key: value.to(device) for key, value in model_inputs.items()}
            chunk_logits = model(**model_inputs).logits
            page_logits = pool_page_logits(
                torch, chunk_logits, chunk_to_page, 1, pooling=pooling
            )
            yes_probability = torch.softmax(page_logits, dim=1)[
                0, label_ids["yes"]
            ]
            scores.append(float(yes_probability.cpu()))
    return scores


def _select_f1_threshold(
    labels: list[str], scores: list[float]
) -> tuple[float, float]:
    if len(labels) != len(scores) or not labels:
        raise ValueError("Validation labels and scores must be non-empty and aligned")

    candidates = sorted({0.0, 1.0, *scores})
    best_threshold = 0.5
    best_f1 = -1.0
    best_balanced_accuracy = -1.0
    for threshold in candidates:
        predictions = ["yes" if score >= threshold else "no" for score in scores]
        true_positive = sum(
            actual == "yes" and predicted == "yes"
            for actual, predicted in zip(labels, predictions, strict=True)
        )
        false_positive = sum(
            actual == "no" and predicted == "yes"
            for actual, predicted in zip(labels, predictions, strict=True)
        )
        false_negative = sum(
            actual == "yes" and predicted == "no"
            for actual, predicted in zip(labels, predictions, strict=True)
        )
        true_negative = sum(
            actual == "no" and predicted == "no"
            for actual, predicted in zip(labels, predictions, strict=True)
        )
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        true_negative_rate = (
            true_negative / (true_negative + false_positive)
            if true_negative + false_positive
            else 0.0
        )
        balanced_accuracy = (recall + true_negative_rate) / 2
        if (f1, balanced_accuracy) > (best_f1, best_balanced_accuracy):
            best_threshold = threshold
            best_f1 = f1
            best_balanced_accuracy = balanced_accuracy
    return best_threshold, best_f1


def train_transformer_model(
    train_path: Path = TRAIN_PATH,
    output_dir: Path = MODEL_DIR / "transformer_model",
    model_name: str = DEFAULT_TRANSFORMER,
    epochs: int = DEFAULT_TRANSFORMER_EPOCHS,
    seed: int = 42,
    device_name: str = "auto",
    pooling: str = "max",
) -> Path:
    """Fine-tune one transformer and select its checkpoint on validation F1."""
    if pooling not in {"max", "mean"}:
        raise ValueError("pooling must be 'max' or 'mean'")
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as error:
        raise ImportError(
            "The transformer tier could not import a required dependency "
            f"({error}). Interpreter: {sys.executable}. Install dependencies for "
            f"this interpreter with `\"{sys.executable}\" -m pip install "
            "torch transformers`."
        ) from error

    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    pages = load_training_pages(train_path)
    training_pages, validation_pages = _split_training_pages(pages, seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = select_device(torch, device_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(LABELS)
    )
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    label_ids = {label: index for index, label in enumerate(LABELS)}

    output_dir.mkdir(parents=True, exist_ok=True)
    best_validation_f1 = -1.0
    best_threshold = 0.5
    for epoch in range(epochs):
        model.train()
        order = list(range(len(training_pages)))
        random.shuffle(order)
        running_loss = 0.0
        for batch_start in range(0, len(order), TRAIN_BATCH_SIZE):
            page_indices = order[batch_start : batch_start + TRAIN_BATCH_SIZE]
            chunk_features: list[dict[str, list[int]]] = []
            chunk_to_page = []
            for local_page, page_index in enumerate(page_indices):
                chunks = page_chunks(tokenizer, training_pages[page_index][1])
                chunk_features.extend(chunks)
                chunk_to_page.extend([local_page] * len(chunks))

            model_inputs = tokenizer.pad(chunk_features, return_tensors="pt")
            model_inputs = {key: value.to(device) for key, value in model_inputs.items()}
            chunk_logits = model(**model_inputs).logits
            page_logits = pool_page_logits(
                torch,
                chunk_logits,
                chunk_to_page,
                len(page_indices),
                pooling=pooling,
            )
            labels = torch.tensor(
                [label_ids[training_pages[index][0]] for index in page_indices],
                dtype=torch.long,
                device=device,
            )
            loss = torch.nn.functional.cross_entropy(page_logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += float(loss.detach().cpu())

        validation_scores = _transformer_page_scores(
            torch, model, tokenizer, validation_pages, device, pooling=pooling
        )
        validation_labels = [label for label, _ in validation_pages]
        threshold, validation_f1 = _select_f1_threshold(
            validation_labels, validation_scores
        )
        average_loss = running_loss / len(order)
        print(
            f"Epoch {epoch + 1}/{epochs}: loss={average_loss:.4f}, "
            f"validation F1={validation_f1:.4f}, threshold={threshold:.4f}"
        )
        if validation_f1 > best_validation_f1:
            best_validation_f1 = validation_f1
            best_threshold = threshold
            model.config.decision_threshold = best_threshold
            model.config.chunk_pooling = pooling
            model.save_pretrained(output_dir)

    tokenizer.save_pretrained(output_dir)
    print(
        f"Saved best transformer checkpoint to {output_dir}; "
        f"validation F1={best_validation_f1:.4f}, threshold={best_threshold:.4f}"
    )
    return output_dir


def train_distilbert_model(
    train_path: Path = TRAIN_PATH,
    output_dir: Path = MODEL_DIR / "distilbert_model",
    epochs: int = DEFAULT_TRANSFORMER_EPOCHS,
    seed: int = 42,
    device_name: str = "auto",
    pooling: str = "max",
) -> Path:
    """Train the DistilBERT member of the four-model comparison."""
    return train_transformer_model(
        train_path=train_path,
        output_dir=output_dir,
        model_name="distilbert-base-uncased",
        epochs=epochs,
        seed=seed,
        device_name=device_name,
        pooling=pooling,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tier",
        choices=("tfidf", "distilbert", "transformer", "all"),
        default="tfidf",
        help="model tier(s) to train",
    )
    parser.add_argument("--transformer-model", default=DEFAULT_TRANSFORMER)
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_TRANSFORMER_EPOCHS,
        help="transformer fine-tuning epochs; best validation-F1 checkpoint is kept",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="use CPU, CUDA, or automatically avoid CUDA with less than 3 GiB free",
    )
    parser.add_argument(
        "--pooling",
        choices=("max", "mean"),
        default="max",
        help="chunk pooling strategy for transformer page scores",
    )
    args = parser.parse_args()

    if args.tier in {"tfidf", "all"}:
        train_tfidf_models()
    if args.tier in {"distilbert", "all"}:
        train_distilbert_model(
            epochs=args.epochs,
            device_name=args.device,
            pooling=args.pooling,
        )
    if args.tier in {"transformer", "all"}:
        train_transformer_model(
            model_name=args.transformer_model,
            epochs=args.epochs,
            device_name=args.device,
            pooling=args.pooling,
        )


if __name__ == "__main__":
    main()
