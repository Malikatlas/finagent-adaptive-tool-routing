from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROJECT_ROOT


def load_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    if value is None:
        return "n/a"
    return str(value)


def main() -> int:
    output_dir = PROJECT_ROOT / "artifacts" / "results"
    tools = load_json(output_dir / "tool_inventory_summary.json") or {}
    index = load_json(output_dir / "index_summary.json") or {}
    bfcl = load_json(output_dir / "bfcl_routing_results.json") or []
    bfcl_execution = load_json(output_dir / "bfcl_execution_results.json")
    stable = load_json(output_dir / "stabletoolbench_finance_results.json") or {}
    finqa = load_json(output_dir / "finqa_program_proxy_results.json") or load_json(output_dir / "finqa_schema_results.json") or {}
    finqa_openai = load_json(output_dir / "finqa_openai_ablation_results.json")
    bfcl_openai = load_json(output_dir / "bfcl_openai_selection_results.json")

    lines = ["# Results Summary", ""]
    lines.append("## Tool Inventory")
    lines.append("")
    lines.append(f"- Finance tools: {tools.get('finance_tools', 'n/a')}")
    lines.append(f"- All tools in local StableToolBench files: {tools.get('all_tools', 'n/a')}")
    lines.append(f"- FAISS index tools: {index.get('tools', 'n/a')}")
    lines.append(f"- Embedding dimensions: {index.get('dimensions', 'n/a')}")
    lines.append("")

    lines.append("## BFCL Routing Retrieval")
    lines.append("")
    lines.append("This is not the official BFCL execution score. It measures whether relevant functions are retrieved in the top-k candidate set. Irrelevance is correct only when the router abstains.")
    lines.append("")
    lines.append("| Category | Variant | Hit@k | All Required@k | Avg Coverage@k | Abstention | Total |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for row in bfcl:
        lines.append(
            f"| {row.get('category')} | {row.get('variant')} | {fmt(row.get('hit_at_k', row.get('hit_at_3')))} | "
            f"{fmt(row.get('all_required_rate_at_k', row.get('all_required_rate_at_3')))} | "
            f"{fmt(row.get('avg_relevant_coverage_at_k', row.get('avg_relevant_coverage_at_3')))} | "
            f"{fmt(row.get('abstention_rate'))} | {row.get('total')} |"
        )
    lines.append("")

    if bfcl_execution:
        lines.append("## BFCL Exact Function-Call Pilot")
        lines.append("")
        lines.append("OpenAI generates exact function calls and the scorer checks function names plus argument values against BFCL possible-answer ground truth.")
        lines.append("This is a sampled paid pilot, not a full official BFCL leaderboard run. Report it with the sample size.")
        lines.append("")
        lines.append(f"- Model: {bfcl_execution.get('model')}")
        lines.append(f"- Sampled exact-call accuracy: {fmt(bfcl_execution.get('accuracy'))}")
        lines.append(f"- Correct: {bfcl_execution.get('correct')}")
        lines.append(f"- Total examples: {bfcl_execution.get('total')}")
        lines.append("")
        lines.append("| Category | Accuracy | Correct | Total |")
        lines.append("|---|---:|---:|---:|")
        for row in bfcl_execution.get("results", []):
            lines.append(f"| {row.get('category')} | {fmt(row.get('accuracy'))} | {row.get('correct')} | {row.get('total')} |")
        lines.append("")

    lines.append("## StableToolBench Finance Routing")
    lines.append("")
    lines.append(f"- Metric: {stable.get('metric', 'n/a')}")
    lines.append(f"- Variant: {stable.get('variant', 'n/a')}")
    lines.append(f"- Top-k: {stable.get('top_n', 'n/a')}")
    lines.append(f"- Hit@k: {fmt(stable.get('hit_at_k', stable.get('hit_at_3')))}")
    lines.append(f"- All-required@k: {fmt(stable.get('all_required_rate_at_k', stable.get('all_required_rate_at_3')))}")
    lines.append(f"- Avg relevant coverage@k: {fmt(stable.get('avg_relevant_coverage_at_k', stable.get('avg_relevant_coverage_at_3')))}")
    lines.append(f"- Impossible all-required cases at k: {stable.get('impossible_all_required_at_k', 'n/a')}")
    lines.append(f"- Total evaluated cases: {stable.get('total', 'n/a')}")
    lines.append("")

    if finqa_openai:
        lines.append("## FinQA OpenAI Answer-Level Evaluation")
        lines.append("")
        lines.append("This is the real LLM answer-level FinQA ablation: the model answers from the raw table condition and from the raw table plus normalized-schema condition.")
        lines.append("")
        lines.append(f"- Model: {finqa_openai.get('model')}")
        lines.append(f"- Schema-augmented accuracy: {fmt(finqa_openai.get('schema_accuracy'))}")
        lines.append(f"- Raw-table accuracy: {fmt(finqa_openai.get('raw_table_accuracy'))}")
        lines.append(f"- Schema delta: {fmt(finqa_openai.get('schema_delta'))}")
        lines.append(f"- Correct schema: {finqa_openai.get('correct_schema')}")
        lines.append(f"- Correct raw table: {finqa_openai.get('correct_raw_table')}")
        lines.append(f"- Total examples: {finqa_openai.get('total')}")
        lines.append("")

    lines.append("## FinQA Deterministic Program Execution")
    lines.append("")
    lines.append("This executes FinQA's gold DSL program and compares it with a naive numeric baseline. It is supporting structured-computation evidence, not the main LLM accuracy result.")
    lines.append("")
    lines.append(f"- Gold-program execution accuracy: {fmt(finqa.get('gold_program_execution_accuracy'))}")
    lines.append(f"- Naive numeric baseline accuracy: {fmt(finqa.get('naive_numeric_baseline_accuracy'))}")
    lines.append(f"- Program over naive gap: {fmt(finqa.get('program_over_naive_gap'))}")
    lines.append(f"- Average reconciled table keys: {fmt(finqa.get('avg_reconciled_keys'))}")
    lines.append(f"- Total examples: {finqa.get('total', 'n/a')}")
    lines.append("")

    if bfcl_openai and not bfcl_execution:
        lines.append("## Optional BFCL OpenAI Function Selection")
        lines.append("")
        lines.append(f"- Model: {bfcl_openai.get('model')}")
        lines.append(f"- Total examples: {bfcl_openai.get('total')}")
        lines.append("- Note: closer than routing retrieval, but still not the official BFCL execution evaluator.")
        lines.append("")

    lines.append("## Safe Claims")
    lines.append("")
    lines.append("- The implementation runs as a lightweight prototype for adaptive financial tool routing and schema normalization.")
    lines.append("- Semantic routing retrieves relevant tools strongly on the sampled BFCL and StableToolBench routing tasks.")
    lines.append("- Multi-tool all-required retrieval and irrelevant-query abstention remain the main routing weaknesses.")
    lines.append("- Reranking is a mixed ablation in the current sample and should not be claimed as a consistent improvement.")
    if bfcl_execution:
        lines.append(
            f"- BFCL exact-call result is a sampled run over {bfcl_execution.get('total')} examples "
            f"with accuracy {fmt(bfcl_execution.get('accuracy'))}, not a full official leaderboard result."
        )
    else:
        lines.append("- BFCL exact-call accuracy should be reported only after running `scripts/evaluate_bfcl_execution.py`.")
    lines.append("- FinQA LLM answer-level claims should use the OpenAI answer-level evaluation, not deterministic program execution.")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((output_dir / "results_summary.md").as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
