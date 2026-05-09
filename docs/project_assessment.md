# Project Assessment

The proposal describes a financial LLM agent with two middleware layers:

- Adaptive tool routing: embed tool descriptions, retrieve candidates with FAISS, rerank with a cross-encoder.
- Schema reconciliation: normalize financial API fields, fiscal-year assumptions, and tabular scale/date metadata.

Implemented pieces now include:

- StableToolBench tool extraction and registry generation.
- Router interface with vector backend support and deterministic lexical fallback.
- Schema reconciliation for API responses and FinQA-style tables.
- Deterministic BFCL and StableToolBench routing evaluation scripts.
- Exact BFCL-style OpenAI function-call evaluation with argument scoring.
- Deterministic FinQA gold-program proxy plus optional OpenAI answer-level ablation.
- OpenAI configuration through `.env`.

Known constraints:

- StableToolBench local finance count is 291 tools from the restored repository snapshot.
- `scripts/evaluate_bfcl.py` reports routing retrieval, not the official BFCL execution score. Irrelevance now requires abstention/no tool.
- `scripts/evaluate_bfcl_execution.py` asks OpenAI to generate exact function calls and scores names plus arguments against BFCL possible-answer files.
- `scripts/evaluate_finqa.py` reports gold-program execution, not schema-only accuracy and not LLM answer accuracy.
- `scripts/evaluate_bfcl_openai.py` and `scripts/evaluate_finqa_openai.py` provide optional paid OpenAI checks for stronger, answer/function-selection evidence.
