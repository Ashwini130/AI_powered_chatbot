from __future__ import annotations

import json
import re
from pathlib import Path


_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "if",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "were",
    "will",
    "with",
}


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.lower()).strip()


def _tokenize(value: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", value.lower())


def _content_tokens(value: str) -> set[str]:
    return {tok for tok in _tokenize(value) if len(tok) > 2 and tok not in _STOPWORDS}


def _safe_average(values: list[float | None]) -> float | None:
    clean = [value for value in values if value is not None]
    if not clean:
        return None
    return sum(clean) / len(clean)


def token_f1(predicted: str, expected: str) -> float:
    pred_tokens = _tokenize(predicted)
    exp_tokens = _tokenize(expected)
    if not pred_tokens or not exp_tokens:
        return 0.0

    pred_counts: dict[str, int] = {}
    exp_counts: dict[str, int] = {}
    for token in pred_tokens:
        pred_counts[token] = pred_counts.get(token, 0) + 1
    for token in exp_tokens:
        exp_counts[token] = exp_counts.get(token, 0) + 1

    common = 0
    for token, count in pred_counts.items():
        common += min(count, exp_counts.get(token, 0))

    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(exp_tokens)
    return (2 * precision * recall) / (precision + recall)


def _context_recall(context_blob: str, must_include: list[str]) -> float | None:
    if not must_include:
        return None
    normalized_context = _normalize_text(context_blob)
    hits = sum(1 for phrase in must_include if _normalize_text(phrase) in normalized_context)
    return hits / len(must_include)


def _context_precision(source_texts: list[str], must_include: list[str]) -> float | None:
    if not source_texts or not must_include:
        return None
    normalized_phrases = [_normalize_text(phrase) for phrase in must_include]
    relevant_sources = 0
    for text in source_texts:
        normalized_text = _normalize_text(text)
        if any(phrase in normalized_text for phrase in normalized_phrases):
            relevant_sources += 1
    return relevant_sources / len(source_texts)


def _faithfulness_proxy(answer: str, contexts: str) -> float:
    answer_tokens = _content_tokens(answer)
    if not answer_tokens:
        return 0.0
    context_tokens = _content_tokens(contexts)
    supported = answer_tokens.intersection(context_tokens)
    return len(supported) / len(answer_tokens)


def score_case(case: dict, result: dict) -> dict:
    answer = str(result.get("answer", ""))
    sources = result.get("sources", []) or []
    source_texts = [str(item.get("text", "")) for item in sources if str(item.get("text", "")).strip()]
    context_blob = "\n".join(source_texts)

    ground_truth = str(case.get("ground_truth", "")).strip()
    must_include_raw = case.get("must_include", [])
    must_include = [str(value).strip() for value in must_include_raw if str(value).strip()]

    answer_relevancy = token_f1(answer, ground_truth) if ground_truth else None
    context_recall = _context_recall(context_blob, must_include)
    context_precision = _context_precision(source_texts, must_include)
    faithfulness = _faithfulness_proxy(answer, context_blob)
    overall = _safe_average([answer_relevancy, context_recall, context_precision, faithfulness])

    return {
        "answer_relevancy": answer_relevancy,
        "context_recall": context_recall,
        "context_precision": context_precision,
        "faithfulness_proxy": faithfulness,
        "overall_score": overall,
    }


def summarize_scores(scored_cases: list[dict]) -> dict:
    return {
        "answer_relevancy": _safe_average([case["metrics"]["answer_relevancy"] for case in scored_cases]),
        "context_recall": _safe_average([case["metrics"]["context_recall"] for case in scored_cases]),
        "context_precision": _safe_average([case["metrics"]["context_precision"] for case in scored_cases]),
        "faithfulness_proxy": _safe_average([case["metrics"]["faithfulness_proxy"] for case in scored_cases]),
        "overall_score": _safe_average([case["metrics"]["overall_score"] for case in scored_cases]),
    }


def load_eval_dataset(dataset_path: Path) -> list[dict]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    if dataset_path.suffix.lower() == ".jsonl":
        lines = dataset_path.read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
    elif dataset_path.suffix.lower() == ".json":
        payload = json.loads(dataset_path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError("JSON dataset must be a list of objects.")
        rows = payload
    else:
        raise ValueError("Dataset must be .jsonl or .json")

    for idx, row in enumerate(rows, start=1):
        question = str(row.get("question", "")).strip()
        if not question:
            raise ValueError(f"Dataset row {idx} is missing 'question'.")
        if "ground_truth" not in row:
            raise ValueError(f"Dataset row {idx} is missing 'ground_truth'.")
    return rows
