# Proposal And Roadmap Summary

The course proposal is titled "A Lightweight Agentic Framework for Multi-Source Financial Data Orchestration Using Adaptive Tool Selection."

Core objective:

- Improve tool selection for financial LLM agents when API descriptions overlap.
- Normalize heterogeneous financial outputs before the LLM reasons over them.

Main modules:

- Adaptive Tool Routing Layer: SentenceTransformer embeddings, FAISS retrieval, optional cross-encoder reranking.
- Schema Reconciliation Layer: normalize YoY/QoQ fields, revenue/price/market-cap names, fiscal-year metadata, and FinQA table scale/date metadata.

Datasets and evaluations:

- BFCL for function/tool selection.
- StableToolBench financial subset for real-world API-style tool routing.
- FinQA for secondary validation of structured financial reasoning and schema normalization.

Current implementation status:

- Implemented runnable routing, reconciliation, and evaluation scripts.
- Rebuilt tool registry and FAISS index from the restored local datasets.
- OpenAI smoke test is ready but needs `.env` restored with `OPENAI_API_KEY`.
