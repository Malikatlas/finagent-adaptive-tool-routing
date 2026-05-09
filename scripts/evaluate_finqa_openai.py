from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROJECT_ROOT, require_openai_config
from src.evaluation_utils import numeric_equal, parse_number
from src.schema_reconciler import table_to_flat_reconciled


def compact_text(value: Any, limit: int = 6000) -> str:
    text = json.dumps(value, ensure_ascii=True)
    if len(text) <= limit:
        return text
    return text[:limit] + "...[truncated]"


def answer_from_json(text: str) -> Any:
    text = text.strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            return parse_number(text) if parse_number(text) is not None else text
        data = json.loads(match.group(0))
    if isinstance(data, dict):
        return data.get("answer")
    return data


def finqa_answer_equal(predicted: Any, expected: Any) -> bool:
    if numeric_equal(predicted, expected):
        return True
    predicted_number = parse_number(str(predicted))
    expected_number = parse_number(str(expected))
    if predicted_number is None or expected_number is None:
        return str(predicted).strip().lower() == str(expected).strip().lower()
    if numeric_equal(predicted_number, expected_number):
        return True
    if numeric_equal(predicted_number / 100.0, expected_number):
        return True
    if numeric_equal(predicted_number, expected_number * 100.0):
        return True
    return False


def ask_model(client, model: str, prompt: str) -> tuple[Any, str]:
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        max_tokens=120,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "You answer financial table questions. Return only JSON with keys "
                    "'answer' and 'reasoning'. Keep reasoning under one sentence."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    )
    content = response.choices[0].message.content or "{}"
    return answer_from_json(content), content


def build_prompt(item: dict, use_schema: bool) -> str:
    qa = item.get("qa", {})
    question = qa.get("question", "")
    context = {
        "pre_text": item.get("pre_text", []),
        "post_text": item.get("post_text", []),
    }
    data_block = {
        "raw_table": item.get("table", []),
        "context": context,
    }
    if use_schema:
        data_block["normalized_table_fields"] = table_to_flat_reconciled(item.get("table", []))
        label = "raw table plus normalized schema fields"
    else:
        label = "raw table without normalized schema fields"
    return (
        f"Question: {question}\n"
        f"Use the following {label} and context. Compute the answer, including arithmetic if needed. "
        "If the answer is a percentage, return it as a decimal ratio when the expected financial convention is a ratio.\n"
        f"{compact_text(data_block)}\n"
        "Return JSON only: {\"answer\": number_or_string, \"reasoning\": \"short\"}."
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--split", default="test", choices=["train", "dev", "test", "private_test"])
    args = parser.parse_args()

    config = require_openai_config()
    from openai import OpenAI

    client = OpenAI(api_key=config.openai_api_key, timeout=30.0, max_retries=0)
    path = PROJECT_ROOT / "FinQA" / "dataset" / f"{args.split}.json"
    data = json.loads(path.read_text(encoding="utf-8"))[: args.limit]

    rows = []
    schema_correct = 0
    raw_correct = 0

    for item in data:
        qa = item.get("qa", {})
        expected = qa.get("exe_ans", qa.get("answer"))
        schema_answer, schema_raw = ask_model(client, config.openai_model, build_prompt(item, use_schema=True))
        raw_answer, raw_raw = ask_model(client, config.openai_model, build_prompt(item, use_schema=False))
        schema_ok = finqa_answer_equal(schema_answer, expected)
        raw_ok = finqa_answer_equal(raw_answer, expected)
        schema_correct += int(schema_ok)
        raw_correct += int(raw_ok)
        rows.append(
            {
                "id": item.get("id"),
                "question": qa.get("question", ""),
                "expected": expected,
                "schema_answer": schema_answer,
                "raw_table_answer": raw_answer,
                "schema_correct": schema_ok,
                "raw_table_correct": raw_ok,
                "schema_response": schema_raw,
                "raw_table_response": raw_raw,
            }
        )

    total = len(data)
    result = {
        "evaluation_type": "openai_answer_level_finqa_ablation",
        "model": config.openai_model,
        "schema_accuracy": round(schema_correct / total, 4) if total else 0.0,
        "raw_table_accuracy": round(raw_correct / total, 4) if total else 0.0,
        "schema_delta": round((schema_correct - raw_correct) / total, 4) if total else 0.0,
        "correct_schema": schema_correct,
        "correct_raw_table": raw_correct,
        "total": total,
        "note": "This is a paid OpenAI answer-level ablation comparing raw table prompting with raw table plus normalized-schema prompting.",
        "examples": rows,
    }
    output_dir = PROJECT_ROOT / "artifacts" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "finqa_openai_ablation_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "examples"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
