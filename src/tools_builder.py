from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


FINANCE_KEYWORDS = {
    "finance",
    "financial",
    "stock",
    "market",
    "trading",
    "investment",
    "currency",
    "forex",
    "crypto",
    "cryptocurrency",
    "bitcoin",
    "price",
    "revenue",
    "earnings",
    "dividend",
    "portfolio",
    "exchange",
    "nasdaq",
    "nyse",
    "equity",
    "bond",
    "fund",
    "bank",
    "economic",
    "gdp",
    "inflation",
}


SOURCE_FILES = [
    "StableToolBench/solvable_queries/test_instruction/G1_category.json",
    "StableToolBench/solvable_queries/test_instruction/G1_instruction.json",
    "StableToolBench/solvable_queries/test_instruction/G1_tool.json",
    "StableToolBench/solvable_queries/test_instruction/G2_category.json",
    "StableToolBench/solvable_queries/test_instruction/G2_instruction.json",
    "StableToolBench/solvable_queries/test_instruction/G3_instruction.json",
]


def normalized_tool_name(tool_name: str, api_name: str) -> str:
    return f"{tool_name}_{api_name}".strip().replace(" ", "_")


def is_finance_tool(api: dict) -> bool:
    text = " ".join(
        str(api.get(key, ""))
        for key in ("category_name", "tool_name", "api_name", "api_description")
    ).lower()
    return any(keyword in text for keyword in FINANCE_KEYWORDS)


def iter_apis(path: Path) -> Iterable[dict]:
    if not path.exists():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        return
    for item in data:
        if not isinstance(item, dict):
            continue
        for api in item.get("api_list", []) or []:
            if isinstance(api, dict):
                yield api


def normalize_tool(api: dict) -> dict:
    required = api.get("required_parameters", []) or []
    optional = api.get("optional_parameters", []) or []
    properties = {}
    required_names = []

    for param in required + optional:
        if not isinstance(param, dict) or "name" not in param:
            continue
        name = str(param["name"])
        if param in required:
            required_names.append(name)
        properties[name] = {
            "type": param.get("type", "string"),
            "description": param.get("description", ""),
            "default": param.get("default"),
        }

    tool_name = str(api.get("tool_name", ""))
    api_name = str(api.get("api_name", ""))
    description = str(api.get("api_description", "No description available."))

    return {
        "name": normalized_tool_name(tool_name, api_name),
        "description": f"{tool_name} - {api_name}: {description}",
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required_names,
        },
        "category": api.get("category_name", ""),
        "tool_name": tool_name,
        "api_name": api_name,
        "template_response": api.get("template_response", {}),
    }


def build_tool_registry(root: Path, finance_only: bool = True) -> list[dict]:
    tools = []
    seen = set()
    for relative in SOURCE_FILES:
        for api in iter_apis(root / relative):
            key = (api.get("tool_name"), api.get("api_name"))
            if key in seen:
                continue
            seen.add(key)
            if finance_only and not is_finance_tool(api):
                continue
            tools.append(normalize_tool(api))
    return tools


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
