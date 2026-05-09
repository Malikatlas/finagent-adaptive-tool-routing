from __future__ import annotations

import argparse
import json
import math
import operator
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROJECT_ROOT
from src.evaluation_utils import numeric_equal, parse_number
from src.schema_reconciler import table_to_flat_reconciled


OPS = {
    "add": operator.add,
    "subtract": operator.sub,
    "multiply": operator.mul,
    "divide": lambda a, b: a / b if b != 0 else math.inf,
    "exp": lambda a, b: a**b,
    "greater": lambda a, b: 1.0 if a > b else 0.0,
}


def split_args(text: str) -> list[str]:
    args = []
    depth = 0
    start = 0
    for idx, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            args.append(text[start:idx].strip())
            start = idx + 1
    args.append(text[start:].strip())
    return args


def eval_program(expr: str) -> float | None:
    expr = str(expr).strip()
    try:
        return float(expr.replace(",", ""))
    except ValueError:
        pass
    match = re.match(r"([a-zA-Z_]+)\((.*)\)$", expr)
    if not match:
        return parse_number(expr)
    op_name, args_text = match.groups()
    op = OPS.get(op_name.lower())
    if not op:
        return None
    values = [eval_program(arg) for arg in split_args(args_text)]
    if len(values) < 2 or any(value is None for value in values[:2]):
        return None
    return float(op(values[0], values[1]))


def naive_no_schema_guess(question: str, table: list) -> float | None:
    question_number = parse_number(question)
    if question_number is not None:
        return question_number
    for row in reversed(table or []):
        for cell in reversed(row or []):
            value = parse_number(str(cell))
            if value is not None:
                return value
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--split", default="test", choices=["train", "dev", "test", "private_test"])
    args = parser.parse_args()

    path = PROJECT_ROOT / "FinQA" / "dataset" / f"{args.split}.json"
    data = json.loads(path.read_text(encoding="utf-8"))[: args.limit]
    program_correct = 0
    naive_correct = 0
    reconciled_key_total = 0
    rows = []

    for item in data:
        qa = item.get("qa", {})
        question = qa.get("question", "")
        expected = qa.get("exe_ans", qa.get("answer"))
        program = qa.get("program_re") or qa.get("program")
        table = item.get("table", [])
        reconciled = table_to_flat_reconciled(table)
        reconciled_keys = len([key for key in reconciled if not key.startswith("_")])
        reconciled_key_total += reconciled_keys
        predicted_program = eval_program(program) if program else None
        predicted_naive = naive_no_schema_guess(question, table)
        program_ok = predicted_program is not None and numeric_equal(predicted_program, expected)
        naive_ok = predicted_naive is not None and numeric_equal(predicted_naive, expected)
        program_correct += int(program_ok)
        naive_correct += int(naive_ok)
        if len(rows) < 20:
            rows.append(
                {
                    "id": item.get("id"),
                    "question": question,
                    "expected": expected,
                    "predicted_gold_program": predicted_program,
                    "predicted_naive_numeric": predicted_naive,
                    "gold_program_correct": program_ok,
                    "naive_numeric_correct": naive_ok,
                    "reconciled_keys": reconciled_keys,
                    "scale": reconciled.get("_scale"),
                }
            )

    total = len(data)
    result = {
        "evaluation_type": "gold_program_execution",
        "gold_program_execution_accuracy": round(program_correct / total, 4) if total else 0.0,
        "naive_numeric_baseline_accuracy": round(naive_correct / total, 4) if total else 0.0,
        "program_over_naive_gap": round((program_correct - naive_correct) / total, 4) if total else 0.0,
        "correct_gold_program": program_correct,
        "correct_naive_numeric": naive_correct,
        "avg_reconciled_keys": round(reconciled_key_total / total, 2) if total else 0.0,
        "total": total,
        "note": "This runs FinQA's gold DSL program and compares it with a naive numeric baseline. It is supporting deterministic program-execution evidence, not the main LLM answer-accuracy result; use scripts/evaluate_finqa_openai.py for answer-level LLM evaluation.",
        "examples": rows,
    }
    output_dir = PROJECT_ROOT / "artifacts" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "finqa_program_proxy_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (output_dir / "finqa_schema_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "examples"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
