from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROJECT_ROOT, require_openai_config
from src.evaluation_utils import BFCL_CATEGORIES, build_distractor_pool, extract_gt_tools, extract_query, load_bfcl_data, sample_candidates
from src.router import SemanticRouter


def compact_json(value: Any, limit: int = 1200) -> str:
    text = json.dumps(value, ensure_ascii=True)
    if len(text) <= limit:
        return text
    return text[:limit] + "...[truncated]"


def parse_selected_tools(text: str) -> list[str]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            return []
        data = json.loads(match.group(0))
    selected = data.get("selected_tools", []) if isinstance(data, dict) else []
    if isinstance(selected, str):
        selected = [selected]
    return [str(name) for name in selected]


def build_prompt(query: str, tools: list[dict]) -> str:
    candidates = [
        {
            "name": tool.get("name", ""),
            "description": tool.get("description", ""),
            "parameters": tool.get("parameters", {}),
        }
        for tool in tools
    ]
    return (
        "Select the function or functions needed to answer the user request. "
        "If no candidate tool is relevant, return an empty list.\n"
        f"User request: {query}\n"
        f"Candidate tools: {compact_json(candidates)}\n"
        "Return JSON only: {\"selected_tools\": [\"tool_name\"], \"reasoning\": \"short\"}."
    )


def ask_model(client, model: str, query: str, tools: list[dict]) -> tuple[list[str], str]:
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        max_tokens=160,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": "You are a function-selection evaluator. Return only JSON with selected_tools and reasoning.",
            },
            {"role": "user", "content": build_prompt(query, tools)},
        ],
    )
    content = response.choices[0].message.content or "{}"
    return parse_selected_tools(content), content


def evaluate_items(
    client,
    model: str,
    router: SemanticRouter,
    category: str,
    items: list[dict],
    distractors: list[dict],
    limit: int,
    n_distractors: int,
    router_top_n: int,
    abstain_threshold: float | None,
) -> dict:
    rng = random.Random(42)
    rows = []
    total = 0
    router_hit = 0
    exact_selection = 0
    all_required = 0
    abstentions = 0

    for item in items[:limit]:
        query = extract_query(item)
        gt_tools = extract_gt_tools(item)
        gt_names = {tool["name"] for tool in gt_tools}
        candidates = sample_candidates(gt_tools, distractors, n_distractors, rng)
        routed = router.route(
            query,
            top_n=router_top_n,
            variant="no_reranker",
            candidate_tools=candidates,
            abstain_threshold=abstain_threshold,
        )
        routed_names = [tool.get("name") for tool in routed]
        abstained = not routed
        if abstained:
            selected_names = []
            raw_response = "{\"selected_tools\": [], \"reasoning\": \"router abstained\"}"
        else:
            selected_names, raw_response = ask_model(client, model, query, routed)

        routed_set = set(routed_names)
        selected_set = set(selected_names)
        if category == "irrelevance":
            router_ok = abstained
            all_required_ok = selected_set == set()
            exact_ok = selected_set == set()
        else:
            router_ok = bool(gt_names & routed_set)
            all_required_ok = gt_names.issubset(selected_set)
            exact_ok = selected_set == gt_names

        total += 1
        router_hit += int(router_ok)
        all_required += int(all_required_ok)
        exact_selection += int(exact_ok)
        abstentions += int(abstained)
        rows.append(
            {
                "id": item.get("id"),
                "category": category,
                "query": query,
                "gt": sorted(gt_names),
                "routed": routed_names,
                "selected": selected_names,
                "abstained": abstained,
                "router_correct": router_ok,
                "all_required_correct": all_required_ok,
                "exact_selection_correct": exact_ok,
                "response": raw_response,
            }
        )

    return {
        "category": category,
        "router_hit_at_k": round(router_hit / total, 4) if total else 0.0,
        "llm_all_required_rate": round(all_required / total, 4) if total else 0.0,
        "llm_exact_selection_rate": round(exact_selection / total, 4) if total else 0.0,
        "abstention_rate": round(abstentions / total, 4) if total else 0.0,
        "total": total,
        "examples": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--category", default="simple", choices=["all", *BFCL_CATEGORIES.keys()])
    parser.add_argument("--distractors", type=int, default=20)
    parser.add_argument("--router-top-n", type=int, default=5)
    parser.add_argument("--abstain-threshold", type=float, default=0.25)
    parser.add_argument("--no-abstention", action="store_true")
    args = parser.parse_args()

    config = require_openai_config()
    from openai import OpenAI

    client = OpenAI(api_key=config.openai_api_key, timeout=30.0, max_retries=0)
    data = load_bfcl_data(PROJECT_ROOT)
    distractors = build_distractor_pool(data)
    router = SemanticRouter(prefer_embeddings=True)
    threshold = None if args.no_abstention else args.abstain_threshold
    categories = list(BFCL_CATEGORIES) if args.category == "all" else [args.category]

    results = []
    for category in categories:
        items = data.get(category, [])
        if items:
            results.append(
                evaluate_items(
                    client,
                    config.openai_model,
                    router,
                    category,
                    items,
                    distractors,
                    args.limit,
                    args.distractors,
                    args.router_top_n,
                    threshold,
                )
            )

    total = sum(row["total"] for row in results)
    result = {
        "evaluation_type": "openai_bfcl_function_selection",
        "model": config.openai_model,
        "router_top_n": args.router_top_n,
        "abstain_threshold": threshold,
        "total": total,
        "note": "This is a paid OpenAI function-selection evaluation over router candidates. It is closer than routing-only retrieval, but still not the official BFCL execution evaluator.",
        "results": results,
    }
    output_dir = PROJECT_ROOT / "artifacts" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "bfcl_openai_selection_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "results"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
