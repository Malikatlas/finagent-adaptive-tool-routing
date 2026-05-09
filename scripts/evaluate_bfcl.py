from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROJECT_ROOT
from src.evaluation_utils import build_distractor_pool, extract_gt_tools, extract_query, load_bfcl_data, sample_candidates
from src.router import SemanticRouter


VARIANTS = ["full", "no_reranker", "no_router"]


def evaluate_category(
    router: SemanticRouter,
    category: str,
    items: list[dict],
    distractors: list[dict],
    limit: int,
    n_distractors: int,
    variant: str,
    top_n: int,
    abstain_threshold: float | None,
) -> dict:
    rng = random.Random(42)
    total = 0
    hit_correct = 0
    all_required_correct = 0
    abstentions = 0
    coverage_sum = 0.0
    rows = []
    for item in items[:limit]:
        query = extract_query(item)
        gt_tools = extract_gt_tools(item)
        gt_names = {tool["name"] for tool in gt_tools}
        candidates = sample_candidates(gt_tools, distractors, n_distractors, rng)
        threshold = None if variant == "no_router" else abstain_threshold
        routed = router.route(query, top_n=top_n, variant=variant, candidate_tools=candidates, abstain_threshold=threshold)
        routed_names = [tool.get("name") for tool in routed]
        routed_set = set(routed_names)
        abstained = not routed
        if category == "irrelevance":
            hit = abstained
            all_required = hit
            coverage = 1.0 if hit else 0.0
        else:
            matched = gt_names & routed_set
            hit = bool(matched)
            all_required = gt_names.issubset(routed_set)
            coverage = len(matched) / len(gt_names) if gt_names else 0.0
        total += 1
        hit_correct += int(hit)
        all_required_correct += int(all_required)
        abstentions += int(abstained)
        coverage_sum += coverage
        if len(rows) < 10:
            top_score = None
            if routed:
                top_score = routed[0].get("_max_retrieval_score", routed[0].get("_retrieval_score", routed[0].get("_score")))
            rows.append(
                {
                    "id": item.get("id"),
                    "query": query,
                    "gt": sorted(gt_names),
                    "routed": routed_names,
                    "abstained": abstained,
                    "top_score": top_score,
                    "correct": hit,
                    "all_required_correct": all_required,
                    "relevant_coverage": round(coverage, 4),
                }
            )
    hit_rate = round(hit_correct / total, 4) if total else 0.0
    all_required_rate = round(all_required_correct / total, 4) if total else 0.0
    avg_coverage = round(coverage_sum / total, 4) if total else 0.0
    return {
        "category": category,
        "variant": variant,
        "hit_at_k": hit_rate,
        "all_required_rate_at_k": all_required_rate,
        "avg_relevant_coverage_at_k": avg_coverage,
        "hit_at_3": hit_rate,
        "all_required_rate_at_3": all_required_rate,
        "avg_relevant_coverage_at_3": avg_coverage,
        "correct": hit_correct,
        "all_required_correct": all_required_correct,
        "abstentions": abstentions,
        "abstention_rate": round(abstentions / total, 4) if total else 0.0,
        "total": total,
        "top_n": top_n,
        "abstain_threshold": abstain_threshold,
        "examples": rows,
    }


def write_summary(results: list[dict], output_dir: Path) -> None:
    top_n = results[0].get("top_n", 3) if results else 3
    lines = ["# BFCL Routing Evaluation", ""]
    lines.append(f"| Category | Variant | Hit@{top_n} | All Required@{top_n} | Avg Coverage@{top_n} | Abstention Rate | Hit Correct | Total |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in results:
        lines.append(
            f"| {row['category']} | {row['variant']} | {row['hit_at_k']:.4f} | "
            f"{row['all_required_rate_at_k']:.4f} | {row['avg_relevant_coverage_at_k']:.4f} | "
            f"{row['abstention_rate']:.4f} | "
            f"{row['correct']} | {row['total']} |"
        )
    lines.append("")
    lines.append("This is a deterministic routing evaluation, not the official BFCL execution evaluator.")
    lines.append("For the irrelevance category, a case is correct only when the router abstains and returns no tool.")
    lines.append("Schema reconciliation is evaluated separately on FinQA/API-output examples; BFCL does not use a no-schema routing ablation.")
    (output_dir / "bfcl_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--distractors", type=int, default=20)
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument("--abstain-threshold", type=float, default=0.25)
    parser.add_argument("--no-abstention", action="store_true")
    args = parser.parse_args()

    data = load_bfcl_data(PROJECT_ROOT)
    distractors = build_distractor_pool(data)
    router = SemanticRouter(prefer_embeddings=True)
    results = []
    abstain_threshold = None if args.no_abstention else args.abstain_threshold
    for variant in VARIANTS:
        for category, items in data.items():
            if not items:
                continue
            results.append(
                evaluate_category(
                    router,
                    category,
                    items,
                    distractors,
                    args.limit,
                    args.distractors,
                    variant,
                    args.top_n,
                    abstain_threshold,
                )
            )

    output_dir = PROJECT_ROOT / "artifacts" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "bfcl_routing_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_summary(results, output_dir)
    print((output_dir / "bfcl_routing_results.json").as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
