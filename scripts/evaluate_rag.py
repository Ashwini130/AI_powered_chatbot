from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Ensure the parent directory is in the path for imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

from app.runtime import relaunch_with_project_venv
from app import create_app
from app.services.evaluation import load_eval_dataset, score_case, summarize_scores


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RAG quality for this app.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "evals" / "sample_eval_set.jsonl",
        help="Path to JSON/JSONL evaluation dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "evals" / "latest_results.json",
        help="Path to write evaluation results JSON.",
    )
    parser.add_argument(
        "--min-answer-relevancy",
        type=float,
        default=0.75,
        help="Pass threshold for answer relevancy.",
    )
    parser.add_argument(
        "--min-faithfulness",
        type=float,
        default=0.80,
        help="Pass threshold for faithfulness proxy.",
    )
    parser.add_argument(
        "--min-context-recall",
        type=float,
        default=0.70,
        help="Pass threshold for context recall.",
    )
    return parser.parse_args()


def _safe_float(value: float | None) -> float:
    return float(value) if value is not None else 0.0


def _is_threshold_met(value: float | None, threshold: float) -> bool:
    if value is None:
        return False
    return value >= threshold


def main() -> None:
    relaunch_with_project_venv(PROJECT_ROOT)
    load_dotenv()

    args = _parse_args()
    dataset = load_eval_dataset(args.dataset)
    app = create_app()
    chain = app.config["RAG_CHAIN"]

    scored_cases: list[dict] = []
    for idx, case in enumerate(dataset, start=1):
        question = str(case["question"]).strip()
        result = chain.answer(
            question,
            use_runtime_mcp=bool(case.get("use_runtime_mcp", False)),
            runtime_paths=[str(path).strip() for path in case.get("runtime_paths", []) if str(path).strip()],
            use_web_search=bool(case.get("use_web_search", True)),
            force_web_search=bool(case.get("force_web_search", False)),
        )
        metrics = score_case(case, result)
        case_report = {
            "id": case.get("id", f"case-{idx}"),
            "question": question,
            "ground_truth": str(case.get("ground_truth", "")),
            "must_include": case.get("must_include", []),
            "answer": result.get("answer", ""),
            "retrieval_strategy": result.get("retrieval_strategy"),
            "web_search_used": result.get("web_search_used"),
            "top_faiss_score": result.get("top_faiss_score"),
            "source_count": len(result.get("sources", [])),
            "metrics": metrics,
        }
        scored_cases.append(case_report)

    summary = summarize_scores(scored_cases)
    thresholds = {
        "answer_relevancy": args.min_answer_relevancy,
        "faithfulness_proxy": args.min_faithfulness,
        "context_recall": args.min_context_recall,
    }
    pass_fail = {
        "answer_relevancy": _is_threshold_met(summary["answer_relevancy"], thresholds["answer_relevancy"]),
        "faithfulness_proxy": _is_threshold_met(summary["faithfulness_proxy"], thresholds["faithfulness_proxy"]),
        "context_recall": _is_threshold_met(summary["context_recall"], thresholds["context_recall"]),
    }
    overall_pass = all(pass_fail.values())

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(args.dataset),
        "case_count": len(scored_cases),
        "summary": summary,
        "thresholds": thresholds,
        "pass_fail": pass_fail,
        "overall_pass": overall_pass,
        "cases": scored_cases,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[EVAL] Cases: {len(scored_cases)}")
    print(
        "[EVAL] Summary: "
        f"overall={_safe_float(summary['overall_score']):.3f}, "
        f"answer_relevancy={_safe_float(summary['answer_relevancy']):.3f}, "
        f"faithfulness_proxy={_safe_float(summary['faithfulness_proxy']):.3f}, "
        f"context_recall={_safe_float(summary['context_recall']):.3f}, "
        f"context_precision={_safe_float(summary['context_precision']):.3f}"
    )
    print(f"[EVAL] PASS: {overall_pass}")
    print(f"[EVAL] Results written to: {args.output}")

    if not overall_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
