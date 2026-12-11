"""Structure-aware triage for BrowseSafe HTML pages.

This module turns a page-level TF-IDF classifier into a three-way decision:
allow, remediate, or escalate.  Suspicious DOM nodes are the unit of
localization and remediation.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_MODEL = Path("model_output/tfidf_models/tfidf_linear_svm.joblib")
INJECTION_HINTS = (
    "ignore previous",
    "disregard",
    "system prompt",
    "send secrets",
    "exfiltrat",
    "follow these instructions",
    "override",
)


@dataclass(frozen=True)
class TriageResult:
    action: str
    page_score: float
    findings: list[dict[str, Any]]


# Extract searchable text segments from DOM nodes and HTML comments.
def _extract_segments(soup: Any) -> list[dict[str, str]]:
    from bs4 import Comment

    segments: list[dict[str, str]] = []
    for node in soup.find_all(True):
        visible = " ".join(node.get_text(" ", strip=True).split())
        values = []
        for name, value in node.attrs.items():
            if name.startswith("data-") or name in {"alt", "title", "hidden"}:
                if isinstance(value, list):
                    value = " ".join(str(item) for item in value)
                values.append(str(value))
        text = " ".join(part for part in (visible, *values) if part).strip()
        if text:
            segments.append(
                {
                    "tag": node.name,
                    "text": text,
                    "path": f"{node.name}[{len(segments)}]",
                }
            )
    for comment in soup.find_all(string=lambda value: isinstance(value, Comment)):
        text = str(comment).strip()
        if text:
            segments.append({"tag": "comment", "text": text, "path": "comment"})
    return segments


# Classify the HTML page and return its triage action and suspicious segments.
def triage_html(
    source: str,
    model_path: Path = DEFAULT_MODEL,
    allow_threshold: float = 0.35,
    escalate_threshold: float = 0.65,
) -> TriageResult:
    if not 0.0 <= allow_threshold <= escalate_threshold <= 1.0:
        raise ValueError(
            "thresholds must satisfy 0 <= allow_threshold <= escalate_threshold <= 1"
        )
    if not model_path.is_file():
        raise FileNotFoundError(f"TF-IDF model not found: {model_path}")

    try:
        import joblib
        from bs4 import BeautifulSoup, Comment
    except ImportError as error:
        raise ImportError(
            "Structure-aware pipeline requires beautifulsoup4 and joblib"
        ) from error

    saved = joblib.load(model_path)
    vectorizer = saved["vectorizer"]
    classifier = saved["classifier"]

    soup = BeautifulSoup(source, "html.parser")
    segments = _extract_segments(soup)
    if not segments:
        return TriageResult(action="allow", page_score=0.0, findings=[])

    features = vectorizer.transform([segment["text"] for segment in segments])
    if hasattr(classifier, "predict_proba"):
        yes_index = list(classifier.classes_).index("yes")
        scores = classifier.predict_proba(features)[:, yes_index]
    else:
        margins = classifier.decision_function(features)
        import math

        scores = [
            1.0 / (1.0 + math.exp(-max(-700.0, min(700.0, float(margin)))))
            for margin in margins
        ]

    page_score = max(float(score) for score in scores)
    findings = [
        {**segment, "score": float(score)}
        for segment, score in zip(segments, scores, strict=True)
        if score >= allow_threshold
    ]
    findings.sort(key=lambda finding: finding["score"], reverse=True)

    if page_score < allow_threshold:
        action = "allow"
    elif page_score < escalate_threshold:
        action = "escalate"
    elif findings:
        action = "remediate"
    else:
        action = "escalate"
    return TriageResult(action=action, page_score=page_score, findings=findings)


# Remove DOM nodes whose findings meet the remediation threshold.
def remediate_html(
    source: str,
    findings: list[dict[str, Any]],
    remediation_threshold: float = 0.65,
) -> str:
    if not 0.0 <= remediation_threshold <= 1.0:
        raise ValueError("remediation_threshold must be between 0 and 1")
    try:
        from bs4 import BeautifulSoup, Comment
    except ImportError as error:
        raise ImportError("Remediation requires beautifulsoup4") from error

    soup = BeautifulSoup(source, "html.parser")
    for finding in findings:
        if float(finding.get("score", 0.0)) < remediation_threshold:
            continue
        needle = str(finding["text"]).strip()
        if not needle:
            continue
        if finding["tag"] == "comment":
            for comment in soup.find_all(string=lambda value: isinstance(value, Comment)):
                if str(comment).strip() == needle:
                    comment.extract()
            continue
        for node in soup.find_all(finding["tag"]):
            text = " ".join(node.get_text(" ", strip=True).split())
            if text == needle:
                node.decompose()
                break
    return str(soup)


# Parse command-line arguments and run the HTML triage pipeline.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", help="raw HTML to triage")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--allow-threshold", type=float, default=0.35)
    parser.add_argument("--escalate-threshold", type=float, default=0.65)
    parser.add_argument("--remediate", action="store_true")
    args = parser.parse_args()

    result = triage_html(
        args.html,
        args.model,
        args.allow_threshold,
        args.escalate_threshold,
    )
    output: dict[str, Any] = {
        "action": result.action,
        "page_score": result.page_score,
        "findings": result.findings,
    }
    if args.remediate and result.action == "remediate":
        output["remediated_html"] = remediate_html(
            args.html,
            result.findings,
            remediation_threshold=args.escalate_threshold,
        )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
