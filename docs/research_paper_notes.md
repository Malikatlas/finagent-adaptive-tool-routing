# Research Paper Notes

## Recommended Title

A Lightweight Agentic Framework for Financial Tool Routing and Schema Normalization

## Core Research Question

Can a lightweight middleware layer improve a financial LLM agent by routing user queries to relevant tools and normalizing heterogeneous financial schemas before reasoning?

## Methodology

The implemented system has two main modules.

1. Adaptive Tool Routing

The router represents tool descriptions with sentence embeddings and retrieves candidate tools using FAISS. A cross-encoder reranker is available as the `full` variant, while `no_reranker` uses embedding retrieval only. `no_router` is a deterministic baseline that returns tools without semantic scoring. The router now supports abstention through a similarity threshold, so irrelevant queries can return no tool.

2. Schema Reconciliation

The schema reconciler normalizes common financial fields such as revenue, market capitalization, year-over-year change, fiscal year metadata, and table scale markers. FinQA-style tables are flattened into normalized key-value fields so downstream reasoning can consume consistent numeric representations.

## Evaluation Design

BFCL is used in two ways. First, routing retrieval is evaluated with Hit@k, All-required@k, average relevant coverage@k, and abstention rate. For irrelevance examples, a routing prediction is counted as correct only when the router abstains.

Second, `scripts/evaluate_bfcl_execution.py` performs exact BFCL-style function-call scoring. In this evaluation, OpenAI generates JSON function calls and the scorer compares function names plus argument values against BFCL `possible_answer` ground truth. This is stricter than routing retrieval because selecting the right tool is not enough; arguments must also match. Current exact-call numbers should be reported as a sampled paid pilot unless the full official BFCL leaderboard run is executed.

StableToolBench is used to construct a local financial API registry and evaluate routing on finance-related tool-use queries. The local snapshot contains 291 finance-keyword tools and 2479 total tools.

FinQA has two evaluation modes. The OpenAI answer-level script is the main LLM evaluation: it compares a raw-table condition against a raw-table plus normalized-schema condition. The deterministic script executes FinQA's gold DSL program and compares it with a naive numeric baseline; this is supporting structured-computation evidence, not the primary LLM accuracy result.

## Safe Result Claims

- The implementation runs end to end as a lightweight agentic prototype.
- Semantic routing performs strongly for relevant-tool retrieval on sampled BFCL and StableToolBench tasks.
- Multi-tool all-required retrieval remains harder than finding at least one relevant tool.
- Irrelevance handling is now evaluated through abstention, which is the correct behavior for no-tool cases.
- The reranker is a mixed ablation in current samples and should not be claimed as a consistent improvement.
- BFCL exact function-call results should be reported separately from routing retrieval results and must include sample size.
- FinQA LLM claims should come from the OpenAI answer-level evaluation; deterministic gold-program execution should be reported only as supporting computation evidence.

## Limitations

- BFCL routing metrics are not execution scores; exact function-call scoring is evaluated separately.
- The current exact-call result is a small sampled evaluation, so a 1.00 score should not be framed as a full benchmark result.
- StableToolBench coverage is limited to the restored local snapshot.
- FinQA deterministic evaluation uses gold programs, so answer-level claims must rely on the OpenAI FinQA evaluation.
- Abstention threshold selection is simple and should be tuned on a validation split for production use.
- The current exact BFCL evaluation checks function-call AST correctness, not live external API execution.

## Future Work

- Expand the exact BFCL function-call evaluation to larger categories and, if required, run the official BFCL leaderboard CLI for final submission-style scores.
- Tune abstention thresholds using validation data.
- Evaluate larger OpenAI answer-level FinQA samples with cost tracking.
- Add real API execution adapters for selected finance APIs.
- Expand the tool registry beyond the local StableToolBench snapshot.
- Calibrate or replace the reranker if it does not consistently improve retrieval.
