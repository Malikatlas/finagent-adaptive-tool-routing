from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROJECT_ROOT
from src.router import SemanticRouter
from src.tools_builder import SOURCE_FILES, is_finance_tool, normalize_tool


def load_items() -> list[dict]:
    items = []
    for relative in SOURCE_FILES:
        path = PROJECT_ROOT / relative
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            items.extend(item for item in data if isinstance(item, dict))
    return items


def relevant_names(item: dict) -> set[str]:
    names = set()
    for pair in item.get("relevant APIs", []) or []:
        if isinstance(pair, list) and len(pair) >= 2:
            names.add(f"{pair[0]}_{pair[1]}".replace(" ", "_"))
    return names


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument("--variant", default="full", choices=["full", "no_reranker", "no_router"])
    args = parser.parse_args()

    router = SemanticRouter(prefer_embeddings=True)
    rows = []
    total = 0
    hit_correct = 0
    all_required_correct = 0
    coverage_sum = 0.0
    finance_cases = 0
    impossible_all_required = 0
    required_count_distribution: dict[str, int] = {}

    for item in load_items():
        apis = [api for api in item.get("api_list", []) or [] if isinstance(api, dict)]
        finance_apis = [api for api in apis if is_finance_tool(api)]
        gt_names = relevant_names(item)
        if not finance_apis or not gt_names:
            continue
        tools = [normalize_tool(api) for api in apis]
        if not (gt_names & {tool["name"] for tool in tools}):
            continue
        finance_cases += 1
        required_count_distribution[str(len(gt_names))] = required_count_distribution.get(str(len(gt_names)), 0) + 1
        if len(gt_names) > args.top_n:
            impossible_all_required += 1
        query = str(item.get("query", ""))
        routed = router.route(query, top_n=args.top_n, variant=args.variant, candidate_tools=tools)
        routed_names = [tool.get("name") for tool in routed]
        routed_set = set(routed_names)
        matched = gt_names & routed_set
        hit = bool(matched)
        all_required = gt_names.issubset(routed_set)
        coverage = len(matched) / len(gt_names) if gt_names else 0.0
        hit_correct += int(hit)
        all_required_correct += int(all_required)
        coverage_sum += coverage
        total += 1
        if len(rows) < args.limit:
            rows.append(
                {
                    "query_id": item.get("query_id"),
                    "query": query,
                    "relevant": sorted(gt_names),
                    "routed": routed_names,
                    "correct": hit,
                    "all_required_correct": all_required,
                    "relevant_coverage": round(coverage, 4),
                }
            )
        if total >= args.limit:
            break

    result = {
        "metric": "routing_retrieval",
        "variant": args.variant,
        "top_n": args.top_n,
        "hit_at_k": round(hit_correct / total, 4) if total else 0.0,
        "all_required_rate_at_k": round(all_required_correct / total, 4) if total else 0.0,
        "avg_relevant_coverage_at_k": round(coverage_sum / total, 4) if total else 0.0,
        "hit_correct": hit_correct,
        "all_required_correct": all_required_correct,
        "impossible_all_required_at_k": impossible_all_required,
        "required_count_distribution": required_count_distribution,
        "total": total,
        "finance_cases_seen": finance_cases,
        "note": "Hit@k means at least one relevant API was routed. all_required_rate_at_k requires every relevant API to appear in the top-k; cases with more required APIs than k are impossible under that metric.",
        "examples": rows,
    }
    output_dir = PROJECT_ROOT / "artifacts" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stabletoolbench_finance_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "examples"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
