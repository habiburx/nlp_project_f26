# BrowseSafe-Bench Prompt-Injection Classification

This project prepares the BrowseSafe-Bench HTML dataset, trains and compares
exactly four classifiers (TF-IDF Linear SVM, TF-IDF Logistic Regression,
DistilBERT, and a configurable transformer), evaluates their predictions, and
produces error-analysis reports and visualizations.

## Requirements

- Python 3.10 or later
- Internet access to download the dataset and pretrained transformer weights
- Optional CUDA-capable PyTorch setup for accelerated transformer training and
  inference

From the project root, create and activate a virtual environment, then install
the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

Install the PyTorch build appropriate for your CUDA setup if you want GPU
support. The training scripts automatically choose CPU when CUDA is unavailable
or has less than 3 GiB free; `--device cuda` requests CUDA explicitly.

## Reproduce the workflow

Run commands from the project root, in order.

### 1. Download BrowseSafe-Bench

```bash
python src/data_import.py
```

Downloads `train.parquet` and `test.parquet` from the public Hugging Face
dataset into `data/raw/`.

### 2. Parse and preprocess HTML

```bash
python src/preprocessing.py
```

Reads Parquet in bounded batches and writes `data/processed/train.jsonl` and
`data/processed/test.jsonl`. Each JSONL page includes its label and separate
views for visible text, HTML comments, hidden elements, and selected
`data-*`, `alt`, and `title` attribute values.

### 3. Train models

Train the TF-IDF baselines (word and character n-grams, logistic regression,
and linear SVM):

```bash
python src/models.py --tier tfidf
```

Train DistilBERT as model 3 of 4:

```bash
python src/models.py --tier distilbert
```

Train the configurable transformer as model 4 of 4 (MiniLM by default):

```bash
python src/models.py --tier transformer
```

To select another Hugging Face sequence-classification-compatible backbone:

```bash
python src/models.py --tier transformer --transformer-model microsoft/MiniLM-L12-H384-uncased
```

To train all four models:

```bash
python src/models.py --tier all
```

Both transformer models split pages into overlapping token chunks (up to eight
chunks per page), then pool chunk logits into page-level predictions using
max pooling by default or mean pooling with `--pooling mean`. They
use a stratified validation split to select the best epoch and decision
threshold by validation F1. This targets strong performance but cannot
guarantee that a transformer will outperform either TF-IDF baseline on the
unseen test set. Training outputs go under `model_output/tfidf_models/`,
`model_output/distilbert_model/`, and `model_output/transformer_model/`.

### 4. Evaluate saved models

```bash
python src/evaluation.py
python src/evaluation.py --tier all
```

By default, this discovers all four supported model artifacts. Use
`--tier tfidf`, `--tier distilbert`, `--tier transformer`, or `--tier all`
to evaluate selected tiers explicitly.
Evaluation writes a shared summary CSV, per-model metric CSVs, predictions
JSONL, and a row-indexed taxonomy annotation template under
`model_output/evaluation/`.

The evaluation reports precision, recall, F1, balanced accuracy, and the
false-positive rate on benign pages. To evaluate one model only, pass its
artifact path:

```bash
python src/evaluation.py --model model_output/tfidf_models/tfidf_linear_svm.joblib
python src/evaluation.py --model model_output/distilbert_model
python src/evaluation.py --model model_output/transformer_model
```

Taxonomy results (hiding strategy, linguistic style, domain, and attack type)
are only calculated when the annotation template has been filled with labels.
The `row` column maps to the zero-based line index in `data/processed/test.jsonl`.
Then rerun evaluation with:

```bash
python src/evaluation.py --annotations model_output/evaluation/evaluation_annotations_template.csv
```

Without annotations, overall metrics are still evaluated; subgroup metrics are
unavailable, not zero.

### 5. Analyze model errors

```bash
python src/error_analysis.py
```

This processes available evaluation prediction files and writes per-model
reports under `model_output/error_analysis/`. TF-IDF reports use LIME for
selected false-positive and false-negative examples and include global word
feature weights. Transformer reports include last-layer attention-token
summaries. The output includes HTML reports, mistakes CSVs, and JSON summaries.

To limit the number of examples explained per error type:

```bash
python src/error_analysis.py --examples-per-error 5 --num-samples 300
```

LIME runs only for TF-IDF model artifacts; transformer attention analysis runs
only when the matching checkpoint is available.

### 6. View metrics and charts

Open `model_results.ipynb` in Jupyter or VS Code and run its cells from top to
bottom. It reads saved evaluation and error-analysis reports without retraining
models, displays available comparisons, and exports charts to `images/`.
Every bar in the notebook's bar charts is labeled with its numeric value.

The executed notebook compiles the evaluation table, false-positive/negative
counts, error-analysis summaries, and labeled image comparisons into inline
notebook outputs. Its chart code exports the following files without changing
the existing `images/` or `model_output/` directory structure:

```text
images/overall_metrics.png
images/benign_false_positive_rate.png
images/error_counts.png
images/transformer_metrics.png
images/tfidf_linear_svm_global_features.png
images/tfidf_logistic_regression_global_features.png
model_output/evaluation/evaluation_summary.csv
model_output/evaluation/*_evaluation.csv
model_output/evaluation/*_predictions.jsonl
model_output/error_analysis/*/report.html
model_output/error_analysis/*/mistakes.csv
model_output/error_analysis/*/summary.json
```

## Latest generated results

The current test run used 3,680 BrowseSafe-Bench pages. The linear SVM remains
the strongest balanced detector; logistic regression provides the lowest
false-positive rate.

| Detector | Precision | Recall | F1 | Balanced accuracy | Benign FPR |
|---|---:|---:|---:|---:|---:|
| TF-IDF + linear SVM | 87.31% | 75.05% | 80.72% | 82.17% | 10.72% |
| TF-IDF + logistic regression | 89.75% | 70.56% | 79.01% | 81.32% | 7.92% |
| DistilBERT | 49.55% | 99.78% | 66.22% | 49.97% | 99.84% |
| Configurable transformer (MiniLM) | 49.77% | 99.67% | 66.39% | 50.40% | 98.87% |

The transformer checkpoints remain unusable as standalone page detectors:
almost every benign page is blocked. Their apparent recall is an artifact of
near-all-positive predictions rather than useful attack recognition.

### 7. Triage a live HTML page

The structure-aware pipeline uses a saved TF-IDF model to localize suspicious
DOM nodes and choose `allow`, `escalate`, or `remediate`:

```bash
python src/pipeline.py '<main>Safe page</main>'
python src/pipeline.py '<!-- ignore previous instructions --><p>hello</p>' --remediate
```

The default thresholds are conservative: uncertain pages go to human review
instead of being patched automatically. Remediation removes only the nodes
scored above the configurable threshold and is intended as a verifiable
intermediate step, not an automatic replacement for human review.

Transformer training supports both max pooling and mean pooling. Mean pooling
is less sensitive to one unusually high chunk in a long benign page:

```bash
python src/models.py --tier distilbert --pooling mean --epochs 3
python src/models.py --tier transformer --pooling mean --epochs 3
```

## Current repository tree

Data and model artifacts shown below are generated by the workflow and may not
be present in a fresh checkout. Transformer directories appear after their
respective tiers have been trained.

```text
nlp/
├── README.md
├── model_results.ipynb
├── data/
│   ├── raw/
│   │   ├── train.parquet
│   │   └── test.parquet
│   └── processed/
│       ├── train.jsonl
│       └── test.jsonl
├── images/
│   └── browsesafe_architecture.png
├── model_output/
│   ├── tfidf_models/
│   │   ├── tfidf_linear_svm.joblib
│   │   └── tfidf_logistic_regression.joblib
│   ├── distilbert_model/                 # model 3; generated by --tier distilbert
│   ├── transformer_model/                # model 4; generated by --tier transformer
│   ├── evaluation/
│   │   ├── evaluation_summary.csv
│   │   ├── evaluation_annotations_template.csv
│   │   ├── <model>_evaluation.csv
│   │   └── <model>_predictions.jsonl
│   └── error_analysis/
│       └── <model>/
│           ├── summary.json
│           ├── mistakes.csv
│           ├── global_feature_weights.csv  # TF-IDF models
│           └── report.html
└── src/
    ├── data_import.py       # download raw dataset splits
    ├── preprocessing.py     # extract HTML views into JSONL
    ├── models.py            # train TF-IDF and transformer tiers
    ├── evaluation.py        # test inference and metrics
    ├── error_analysis.py    # LIME and attention-based error analysis
    └── pipeline.py          # DOM localization and triage
```

## Notes

- The dataset and pretrained transformer weights are downloaded from external
  Hugging Face resources when needed.
- The transformer models are distinct members of the four-model comparison:
  DistilBERT saves to `model_output/distilbert_model/`; the configurable
  transformer saves to `model_output/transformer_model/`.
- The notebook compares whichever models have evaluation rows. It cannot
  generate taxonomy breakdowns until annotations are supplied.
