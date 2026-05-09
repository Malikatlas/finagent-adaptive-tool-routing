from __future__ import annotations

import json
import random
import re
from pathlib import Path


BFCL_CATEGORIES = {
    "simple": "BFCL_v4_simple_python.json",
    "multiple": "BFCL_v4_multiple.json",
    "parallel": "BFCL_v4_parallel.json",
    "parallel_multiple": "BFCL_v4_parallel_multiple.json",
    "irrelevance": "BFCL_v4_irrelevance.json",
    "live_simple": "BFCL_v4_live_simple.json",
}


def read_jsonl(path: Path) -> list[dict]:
    items = []
    if not path.exists():
        return items
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            items.append(json.loads(line))
    return items


def extract_query(item: dict) -> str:
    question = item.get("question", "")
    if isinstance(question, str):
        return question
    if isinstance(question, list):
        for turn in question:
            if isinstance(turn, dict) and turn.get("role") == "user":
                return str(turn.get("content", ""))
            if isinstance(turn, list):
                for msg in turn:
                    if isinstance(msg, dict) and msg.get("role") == "user":
                        return str(msg.get("content", ""))
    return str(question)


def normalize_bfcl_tool(function: dict) -> dict:
    return {
        "name": function.get("name", ""),
        "description": function.get("description", function.get("name", "")),
        "parameters": function.get("parameters", {}),
    }


def extract_gt_tools(item: dict) -> list[dict]:
    functions = item.get("function", []) or []
    return [normalize_bfcl_tool(function) for function in functions if isinstance(function, dict)]


def load_bfcl_data(root: Path) -> dict[str, list[dict]]:
    data_dir = root / "gorilla" / "berkeley-function-call-leaderboard" / "bfcl_eval" / "data"
    return {category: read_jsonl(data_dir / filename) for category, filename in BFCL_CATEGORIES.items()}


def build_distractor_pool(data: dict[str, list[dict]]) -> list[dict]:
    seen = set()
    pool = []
    for items in data.values():
        for item in items:
            for tool in extract_gt_tools(item):
                name = tool.get("name")
                if name and name not in seen:
                    seen.add(name)
                    pool.append(tool)
    return pool


def sample_candidates(gt_tools: list[dict], distractor_pool: list[dict], n_distractors: int, rng: random.Random) -> list[dict]:
    gt_names = {tool.get("name") for tool in gt_tools}
    distractors = [tool for tool in distractor_pool if tool.get("name") not in gt_names]
    sampled = rng.sample(distractors, min(n_distractors, len(distractors)))
    candidates = gt_tools + sampled
    rng.shuffle(candidates)
    return candidates


def numeric_equal(predicted, expected, tolerance: float = 0.05) -> bool:
    try:
        pred = float(predicted)
        exp = float(expected)
        if abs(pred - exp) <= tolerance:
            return True
        if exp != 0 and abs(pred - exp) / abs(exp) <= 0.05:
            return True
        return False
    except Exception:
        return str(predicted).strip().lower() == str(expected).strip().lower()


def parse_number(value: str) -> float | None:
    match = re.search(r"-?\d+(?:,\d{3})*(?:\.\d+)?", str(value))
    if not match:
        return None
    return float(match.group(0).replace(",", ""))
