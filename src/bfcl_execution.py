from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def load_possible_answers(root: Path, filename: str) -> dict[str, list[dict]]:
    path = root / "gorilla" / "berkeley-function-call-leaderboard" / "bfcl_eval" / "data" / "possible_answer" / filename
    return {row["id"]: row.get("ground_truth", []) for row in read_jsonl(path)}


def standardize_string(value: str) -> str:
    return re.sub(r"[ \,\.\/\-\_\*\^]", "", value).lower().replace("'", '"')


def parse_function_calls(text: str) -> tuple[list[dict], str | None]:
    text = (text or "").strip()
    if not text:
        return [], "empty_response"
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            return [], "json_parse_failed"
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return [], "json_parse_failed"

    if isinstance(data, dict):
        calls = data.get("calls", data.get("function_calls", data.get("tool_calls", [])))
    elif isinstance(data, list):
        calls = data
    else:
        return [], "wrong_top_level_type"

    if calls is None:
        return [], None
    if not isinstance(calls, list):
        return [], "calls_not_list"

    normalized = []
    for call in calls:
        if not isinstance(call, dict):
            return [], "call_not_object"
        if "name" in call:
            name = call.get("name")
            arguments = call.get("arguments", {})
        elif len(call) == 1:
            name = next(iter(call.keys()))
            arguments = next(iter(call.values()))
        else:
            return [], "call_missing_name"
        if not isinstance(name, str) or not name:
            return [], "invalid_function_name"
        if arguments is None:
            arguments = {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                return [], "arguments_not_json"
        if not isinstance(arguments, dict):
            return [], "arguments_not_object"
        normalized.append({name: arguments})
    return normalized, None


def compact_functions(functions: list[dict]) -> list[dict]:
    return [
        {
            "name": function.get("name", ""),
            "description": function.get("description", ""),
            "parameters": function.get("parameters", {}),
        }
        for function in functions
        if isinstance(function, dict)
    ]


def function_call_prompt(query: str, functions: list[dict]) -> str:
    return (
        "Select the exact function call or calls needed for the user request. "
        "Use only the provided function names and parameter names. "
        "If no provided function is relevant, return an empty calls list. "
        "Return strict JSON only in this format: "
        "{\"calls\": [{\"name\": \"function_name\", \"arguments\": {\"param\": \"value\"}}]}.\n\n"
        f"User request:\n{query}\n\n"
        f"Available functions:\n{json.dumps(compact_functions(functions), ensure_ascii=True)}"
    )


def find_function(functions: list[dict], name: str) -> dict | None:
    for function in functions:
        if function.get("name") == name:
            return function
    return None


def values_equal(predicted: Any, allowed_values: list[Any]) -> bool:
    for allowed in allowed_values:
        if allowed == "":
            continue
        if _single_value_equal(predicted, allowed):
            return True
    return False


def _single_value_equal(predicted: Any, expected: Any) -> bool:
    if isinstance(expected, bool) or isinstance(predicted, bool):
        return predicted is expected
    if isinstance(expected, (int, float)) and isinstance(predicted, (int, float)):
        return math.isclose(float(predicted), float(expected), rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(expected, str) and isinstance(predicted, str):
        return standardize_string(predicted) == standardize_string(expected)
    if isinstance(expected, list) and isinstance(predicted, list):
        if len(predicted) != len(expected):
            return False
        return all(_single_value_equal(p_item, e_item) for p_item, e_item in zip(predicted, expected))
    if isinstance(expected, dict) and isinstance(predicted, dict):
        if set(predicted) != set(expected):
            return False
        return all(_single_value_equal(predicted[key], expected[key]) for key in expected)
    return predicted == expected


def check_single_call(functions: list[dict], model_call: dict, possible_answer: dict) -> dict:
    expected_name = next(iter(possible_answer.keys()))
    expected_params = possible_answer[expected_name]
    function = find_function(functions, expected_name)
    if function is None:
        return {"valid": False, "error_type": "function_description_missing", "error": f"Missing function description for {expected_name}."}
    if expected_name not in model_call:
        return {"valid": False, "error_type": "wrong_function_name", "error": f"Expected function {expected_name}."}

    model_params = model_call[expected_name]
    param_details = function.get("parameters", {}).get("properties", {})
    required_params = function.get("parameters", {}).get("required", [])

    for param in required_params:
        if param not in model_params:
            return {"valid": False, "error_type": "missing_required_param", "error": f"Missing required parameter {param}."}

    for param, value in model_params.items():
        if param not in param_details or param not in expected_params:
            return {"valid": False, "error_type": "unexpected_param", "error": f"Unexpected parameter {param}."}
        if not values_equal(value, expected_params[param]):
            return {
                "valid": False,
                "error_type": "wrong_param_value",
                "error": f"Parameter {param}={value!r} not in expected values {expected_params[param]!r}.",
            }

    for param, allowed_values in expected_params.items():
        if param not in model_params and "" not in allowed_values:
            return {"valid": False, "error_type": "missing_expected_param", "error": f"Missing expected parameter {param}."}

    return {"valid": True, "error_type": None, "error": None}


def score_bfcl_ast(functions: list[dict], model_calls: list[dict], possible_answers: list[dict], category: str) -> dict:
    if "irrelevance" in category:
        return {
            "valid": len(model_calls) == 0,
            "error_type": None if len(model_calls) == 0 else "irrelevance_should_abstain",
            "error": None if len(model_calls) == 0 else "Expected no function call for irrelevance case.",
        }

    if len(model_calls) != len(possible_answers):
        return {
            "valid": False,
            "error_type": "wrong_function_count",
            "error": f"Expected {len(possible_answers)} calls, got {len(model_calls)}.",
        }

    if "parallel" not in category:
        for model_call, possible_answer in zip(model_calls, possible_answers):
            result = check_single_call(functions, model_call, possible_answer)
            if not result["valid"]:
                return result
        return {"valid": True, "error_type": None, "error": None}

    matched = set()
    all_errors = []
    for possible_answer in possible_answers:
        matched_this_answer = False
        for idx, model_call in enumerate(model_calls):
            if idx in matched:
                continue
            result = check_single_call(functions, model_call, possible_answer)
            if result["valid"]:
                matched.add(idx)
                matched_this_answer = True
                break
            all_errors.append(result)
        if not matched_this_answer:
            return {
                "valid": False,
                "error_type": "parallel_no_matching_call",
                "error": all_errors[-1]["error"] if all_errors else "No matching parallel call found.",
            }
    return {"valid": True, "error_type": None, "error": None}
