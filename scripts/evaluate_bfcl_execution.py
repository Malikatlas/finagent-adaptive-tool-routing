from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bfcl_execution import (
    function_call_prompt,
    load_possible_answers,
    parse_function_calls,
    read_jsonl,
    score_bfcl_ast,
)
from src.config import PROJECT_ROOT, require_openai_config
from src.evaluation_utils import BFCL_CATEGORIES, extract_query


def ask_openai_for_calls(client, model: str, query: str, functions: list[dict]) -> tuple[str, list[dict], str | None]:
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        max_tokens=500,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a BFCL function-calling evaluator. "
                    "Return only JSON. Do not explain. Use exact function names and parameter names."
                ),
            },
            {"role": "user", "content": function_call_prompt(query, functions)},
        ],
    )
    raw = response.choices[0].message.content or "{}"
    calls, parse_error = parse_function_calls(raw)
    return raw, calls, parse_error


def evaluate_category(client, model: str, category: str, limit: int) -> dict:
    filename = BFCL_CATEGORIES[category]
    data_path = PROJECT_ROOT / "gorilla" / "berkeley-function-call-leaderboard" / "bfcl_eval" / "data" / filename
    items = read_jsonl(data_path)[:limit]
    possible_answers = {} if "irrelevance" in category else load_possible_answers(PROJECT_ROOT, filename)

    rows = []
    correct = 0
    parse_failures = 0
    error_counts: dict[str, int] = {}

    for item in items:
        query = extract_query(item)
        functions = item.get("function", []) or []
        raw, model_calls, parse_error = ask_openai_for_calls(client, model, query, functions)
        if parse_error:
            score = {"valid": False, "error_type": parse_error, "error": parse_error}
            parse_failures += 1
        else:
            expected = [] if "irrelevance" in category else possible_answers.get(item.get("id"), [])
            score = score_bfcl_ast(functions, model_calls, expected, category)

        valid = bool(score.get("valid"))
        correct += int(valid)
        error_type = score.get("error_type") or "valid"
        error_counts[error_type] = error_counts.get(error_type, 0) + 1
        rows.append(
            {
                "id": item.get("id"),
                "query": query,
                "expected": [] if "irrelevance" in category else possible_answers.get(item.get("id"), []),
                "model_calls": model_calls,
                "valid": valid,
                "error_type": score.get("error_type"),
                "error": score.get("error"),
                "raw_response": raw,
            }
        )

    total = len(items)
    return {
        "category": category,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "correct": correct,
        "total": total,
        "parse_failures": parse_failures,
        "error_counts": error_counts,
        "examples": rows,
    }


def write_summary(result: dict, output_dir: Path) -> None:
    lines = ["# BFCL Exact Function-Call Pilot Evaluation", ""]
    lines.append("This evaluation asks OpenAI to generate exact BFCL-style function calls and scores function names plus arguments against BFCL possible-answer ground truth.")
    lines.append("")
    lines.append("Important: this is a sampled paid evaluation. It should be reported with its sample size and should not be presented as a full official BFCL leaderboard score unless the full official evaluator is run.")
    lines.append("")
    lines.append("| Category | Accuracy | Correct | Total | Parse Failures |")
    lines.append("|---|---:|---:|---:|---:|")
    for row in result["results"]:
        lines.append(
            f"| {row['category']} | {row['accuracy']:.4f} | {row['correct']} | {row['total']} | {row['parse_failures']} |"
        )
    lines.append("")
    lines.append("This is stricter than routing retrieval because a case is correct only when the selected function and argument values match the BFCL ground truth.")
    lines.append("The current result should be described as a pilot exact-call score over the sampled examples.")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "bfcl_execution_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", default="simple", choices=["all", *BFCL_CATEGORIES.keys()])
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()

    config = require_openai_config()
    from openai import OpenAI

    client = OpenAI(api_key=config.openai_api_key, timeout=40.0, max_retries=0)
    categories = list(BFCL_CATEGORIES) if args.category == "all" else [args.category]
    results = [evaluate_category(client, config.openai_model, category, args.limit) for category in categories]

    total = sum(row["total"] for row in results)
    correct = sum(row["correct"] for row in results)
    result = {
        "evaluation_type": "bfcl_exact_function_call_ast",
        "model": config.openai_model,
        "limit_per_category": args.limit,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "correct": correct,
        "total": total,
        "note": "OpenAI generates exact function calls; scorer checks function name and argument values against BFCL possible_answer files. This is a sampled paid pilot, not a full official BFCL leaderboard run.",
        "results": results,
    }

    output_dir = PROJECT_ROOT / "artifacts" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "bfcl_execution_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_summary(result, output_dir)
    print(json.dumps({k: v for k, v in result.items() if k != "results"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
