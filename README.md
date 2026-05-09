# FinAgent: Adaptive Tool Selection and Schema Reconciliation for Financial Agent Systems

A lightweight financial agent framework that addresses two core problems in LLM-based financial agents: ambiguous tool selection when multiple APIs have overlapping descriptions, and inconsistent schema across financial data sources.

## System Architecture

The framework has two main components:

**Adaptive Tool Router (ATR)** — runs before any tool call. Encodes tool descriptions into dense vectors using SentenceTransformers, indexes them with FAISS, and retrieves the top-k semantically similar tools for a given query. An optional cross-encoder reranker refines the shortlist. A deterministic lexical fallback runs when ML dependencies are unavailable.

**Schema Reconciliation Engine (SRE)** — runs after every API response. Normalizes field names (e.g. `last_price`, `closing_price` → `close_price`), detects fiscal year offsets, identifies YoY/QoQ change types, and standardizes numerical scale across sources.

## Key Results

| Benchmark | Metric | Score |
|---|---|---|
| BFCL simple / parallel | Hit@3 (routing retrieval) | 1.00 |
| BFCL multiple | Hit@3 (routing retrieval) | 0.99 |
| BFCL exact function-call pilot | Accuracy (120 examples, gpt-4o-mini) | 0.9083 |
| StableToolBench finance | Hit@3 (routing retrieval) | 0.99 |
| FinQA schema-augmented | Answer-level accuracy (50 examples) | 0.66 |
| FinQA raw-table | Answer-level accuracy (50 examples) | 0.58 |
| FinQA gold-program execution | Deterministic accuracy (50 examples) | 0.92 |

BFCL and StableToolBench numbers are routing retrieval metrics, not official execution scores. The BFCL exact-call result is a sampled paid pilot over 120 examples, not a full official leaderboard run.

Main weaknesses: multi-tool all-required retrieval (0.77–0.78 on multiple/parallel_multiple) and irrelevant-query abstention (0.36).

## Project Structure

```
finagent-adaptive-tool-routing/
├── src/                        # Core implementation
│   ├── router.py               # FAISS + cross-encoder + lexical fallback
│   ├── schema_reconciler.py    # Financial schema normalization
│   ├── agent.py                # ReAct-style agent loop
│   ├── bfcl_execution.py       # BFCL AST scoring logic
│   ├── tools_builder.py        # StableToolBench tool registry builder
│   ├── real_tool_caller.py     # Live / fallback tool caller (yfinance)
│   ├── evaluation_utils.py     # Shared evaluation helpers
│   └── config.py               # .env loading and app config
├── scripts/                    # Evaluation and build scripts
├── tests/                      # Unit tests
├── docs/                       # Research notes and project docs
├── artifacts/results/          # Final evaluation result JSONs and summaries
├── tools.json                  # Finance tool registry (291 tools)
├── tools_all.json              # Full tool registry (2479 tools)
├── requirements.txt
├── pytest.ini
├── .env.example
└── .gitignore
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Create `.env` from `.env.example` and add your OpenAI key:

```powershell
Copy-Item .env.example .env
```

## Main Commands

```powershell
python scripts/build_tools.py
python scripts/build_index.py
python scripts/evaluate_bfcl.py --limit 100
python scripts/evaluate_stabletoolbench.py --limit 100
python scripts/evaluate_finqa.py --limit 50
python scripts/smoke_openai.py
```

`build_index.py` needs `sentence-transformers`, `faiss-cpu`, and model downloads. The evaluation scripts still run with the lexical fallback if those packages are not available.

## Optional Paid LLM Evaluations

These commands use the OpenAI API key in `.env`, so run small limits first:

```powershell
python scripts/evaluate_bfcl_execution.py --category simple --limit 5
python scripts/evaluate_bfcl_openai.py --category simple --limit 5
python scripts/evaluate_finqa_openai.py --limit 5
```

`evaluate_bfcl_execution.py` is the strict BFCL-style check: OpenAI must generate exact function calls, and the scorer compares function names plus argument values with BFCL `possible_answer` files. Report this as a sampled paid pilot unless you run the full official BFCL evaluator. The older `evaluate_bfcl_openai.py` remains a lighter function-selection sanity check over router candidates. The FinQA OpenAI script measures answer-level performance with normalized schema fields versus raw tables.

## Datasets

Benchmark datasets are **not included** in this repository. Download each one locally before running evaluations:

| Dataset | Download |
|---|---|
| BFCL (Berkeley Function-Calling Leaderboard) | https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard |
| StableToolBench | https://github.com/OpenBMB/ToolBench |
| FinQA | https://github.com/czyssrs/FinQA |

Place them at these paths relative to the project root:

```
gorilla/berkeley-function-call-leaderboard/bfcl_eval/data/
StableToolBench/solvable_queries/test_instruction/
FinQA/dataset/
```

Generated index files (`tools.faiss`, `tool_embeddings.npy`) are also excluded. Run `build_tools.py` then `build_index.py` to regenerate them.

## Reporting Notes

- BFCL and StableToolBench results are routing retrieval metrics, not official execution scores.
- BFCL exact function-call claims should come from `evaluate_bfcl_execution.py`, not from routing retrieval.
- Small exact-call runs such as `--limit 5` are pilot checks, not final benchmark scores.
- FinQA LLM accuracy should come from `evaluate_finqa_openai.py`; `evaluate_finqa.py` is supporting gold-program execution only.
- FinQA answer-level LLM claims should come only from `evaluate_finqa_openai.py`.
- Irrelevance is counted as correct only when the router abstains.
- The local StableToolBench snapshot yields 291 finance-keyword tools from the available files.