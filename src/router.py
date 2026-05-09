from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Iterable

from src.config import PROJECT_ROOT


TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text.replace("_", " "))]


def _tool_text(tool: dict) -> tuple[str, str]:
    return str(tool.get("name", "")), str(tool.get("description", ""))


class SemanticRouter:
    def __init__(
        self,
        tools_path: str | Path = "tools.json",
        index_path: str | Path | None = "tools.faiss",
        embeddings_path: str | Path | None = "tool_embeddings.npy",
        prefer_embeddings: bool = True,
    ) -> None:
        self.root = PROJECT_ROOT
        self.tools_path = self._resolve(tools_path)
        self.index_path = self._resolve(index_path) if index_path else None
        self.embeddings_path = self._resolve(embeddings_path) if embeddings_path else None
        self.prefer_embeddings = prefer_embeddings
        self.tools = self._load_tools(self.tools_path)
        self.backend_error: str | None = None
        self._embedder = None
        self._reranker = None
        self._faiss = None
        self._np = None
        self._index = None

    def _resolve(self, path: str | Path) -> Path:
        path = Path(path)
        return path if path.is_absolute() else self.root / path

    def _load_tools(self, path: Path) -> list[dict]:
        if not path.exists():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"Tool registry must be a list: {path}")
        return data

    def _load_vector_backend(self) -> bool:
        if self._embedder is not None and self._faiss is not None and self._np is not None:
            return True
        try:
            import faiss
            import numpy as np
            from sentence_transformers import CrossEncoder, SentenceTransformer

            self._faiss = faiss
            self._np = np
            self._embedder = SentenceTransformer("all-MiniLM-L6-v2")
            try:
                self._reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            except Exception as exc:
                self.backend_error = f"Cross-encoder unavailable: {exc}"
                self._reranker = None
            return True
        except Exception as exc:
            self.backend_error = str(exc)
            return False

    def build_index(self, index_path: str | Path | None = None, embeddings_path: str | Path | None = None) -> dict:
        if not self.tools:
            raise ValueError("No tools loaded. Run scripts/build_tools.py first.")
        if not self._load_vector_backend():
            raise RuntimeError(f"Vector backend unavailable: {self.backend_error}")

        descriptions = [str(tool.get("description", tool.get("name", ""))) for tool in self.tools]
        embeddings = self._embedder.encode(descriptions, show_progress_bar=True).astype("float32")
        self._faiss.normalize_L2(embeddings)
        index = self._faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)

        index_path = self._resolve(index_path or self.index_path or "tools.faiss")
        embeddings_path = self._resolve(embeddings_path or self.embeddings_path or "tool_embeddings.npy")
        self._faiss.write_index(index, str(index_path))
        self._np.save(str(embeddings_path), embeddings)
        self._index = index
        return {"tools": len(self.tools), "dimensions": int(embeddings.shape[1])}

    def route(
        self,
        query: str,
        k: int = 5,
        top_n: int = 3,
        variant: str = "full",
        candidate_tools: list[dict] | None = None,
        abstain_threshold: float | None = None,
    ) -> list[dict]:
        candidates = candidate_tools if candidate_tools is not None else self.tools
        if not candidates:
            return []
        if variant == "no_router":
            return self._apply_abstention(
                self._format_matches(candidates[:top_n], [0.0] * min(top_n, len(candidates)), variant),
                abstain_threshold,
            )

        if candidate_tools is not None and self.prefer_embeddings and variant in {"full", "no_reranker", "no_schema"}:
            vector_matches = self._route_candidates_with_vectors(query, candidates, k=k, top_n=top_n, variant=variant)
            if vector_matches:
                return self._apply_abstention(vector_matches, abstain_threshold)

        if candidate_tools is None and self.prefer_embeddings and variant in {"full", "no_reranker", "no_schema"}:
            vector_matches = self._route_registry_with_vectors(query, k=k, top_n=top_n, variant=variant)
            if vector_matches:
                return self._apply_abstention(vector_matches, abstain_threshold)

        return self._apply_abstention(self._route_lexical(query, candidates, top_n=top_n, variant=variant), abstain_threshold)

    def _route_candidates_with_vectors(self, query: str, candidates: list[dict], k: int, top_n: int, variant: str) -> list[dict]:
        if not self._load_vector_backend():
            return []
        descriptions = [str(tool.get("description", tool.get("name", ""))) for tool in candidates]
        if not descriptions:
            return []
        try:
            tool_vecs = self._embedder.encode(descriptions).astype("float32")
            self._faiss.normalize_L2(tool_vecs)
            query_vec = self._embedder.encode([query]).astype("float32")
            self._faiss.normalize_L2(query_vec)
            index = self._faiss.IndexFlatIP(tool_vecs.shape[1])
            index.add(tool_vecs)
            scores, indices = index.search(query_vec, min(k, len(candidates)))
            retrieved = [candidates[int(i)] for i in indices[0] if int(i) >= 0]
            retrieval_scores = [float(score) for score in scores[0][: len(retrieved)]]
            if variant == "no_reranker" or self._reranker is None:
                matches = self._format_matches(retrieved[:top_n], retrieval_scores[:top_n], variant)
                return self._attach_max_retrieval(matches, retrieval_scores)
            pairs = [(query, str(tool.get("description", ""))) for tool in retrieved]
            rerank_scores = [float(score) for score in self._reranker.predict(pairs)]
            ranked = sorted(zip(retrieved, rerank_scores, retrieval_scores), key=lambda item: item[1], reverse=True)
            matches = []
            max_retrieval = max(retrieval_scores) if retrieval_scores else 0.0
            for rank, (tool, score, retrieval_score) in enumerate(ranked[:top_n], start=1):
                item = dict(tool)
                item["_rank"] = rank
                item["_score"] = score
                item["_retrieval_score"] = retrieval_score
                item["_max_retrieval_score"] = max_retrieval
                item["_router_variant"] = variant
                matches.append(item)
            return matches
        except Exception as exc:
            self.backend_error = str(exc)
            return []

    def _route_registry_with_vectors(self, query: str, k: int, top_n: int, variant: str) -> list[dict]:
        if not self._load_vector_backend():
            return []
        if self._index is None:
            if not (self.index_path and self.index_path.exists()):
                return []
            self._index = self._faiss.read_index(str(self.index_path))

        query_vec = self._embedder.encode([query]).astype("float32")
        self._faiss.normalize_L2(query_vec)
        scores, indices = self._index.search(query_vec, min(k, len(self.tools)))
        candidates = [self.tools[int(i)] for i in indices[0] if int(i) >= 0]
        retrieval_scores = [float(s) for s in scores[0][: len(candidates)]]

        if variant == "no_reranker" or self._reranker is None:
            matches = self._format_matches(candidates[:top_n], retrieval_scores[:top_n], variant)
            return self._attach_max_retrieval(matches, retrieval_scores)

        pairs = [(query, str(tool.get("description", ""))) for tool in candidates]
        rerank_scores = [float(s) for s in self._reranker.predict(pairs)]
        ranked = sorted(zip(candidates, rerank_scores, retrieval_scores), key=lambda x: x[1], reverse=True)
        matches = []
        max_retrieval = max(retrieval_scores) if retrieval_scores else 0.0
        for rank, (tool, score, retrieval_score) in enumerate(ranked[:top_n], start=1):
            item = dict(tool)
            item["_rank"] = rank
            item["_score"] = score
            item["_retrieval_score"] = retrieval_score
            item["_max_retrieval_score"] = max_retrieval
            item["_router_variant"] = variant
            matches.append(item)
        return matches

    def _route_lexical(self, query: str, candidates: list[dict], top_n: int, variant: str) -> list[dict]:
        scored = [(self._lexical_score(query, tool), tool) for tool in candidates]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        positive = [(score, tool) for score, tool in scored if score > 0]
        selected = positive[:top_n] if positive else scored[:top_n]
        return self._format_matches([tool for score, tool in selected], [score for score, tool in selected], variant)

    def _lexical_score(self, query: str, tool: dict) -> float:
        query_tokens = set(_tokens(query))
        name, description = _tool_text(tool)
        name_tokens = set(_tokens(name))
        desc_tokens = set(_tokens(description))
        if not query_tokens:
            return 0.0
        name_overlap = len(query_tokens & name_tokens) * 2.0
        desc_overlap = len(query_tokens & desc_tokens)
        substring_bonus = 0.0
        lowered = (name + " " + description).lower()
        for token in query_tokens:
            if len(token) >= 4 and token in lowered:
                substring_bonus += 0.25
        denom = math.sqrt(len(query_tokens) + 1) * math.sqrt(len(name_tokens | desc_tokens) + 1)
        return round((name_overlap + desc_overlap + substring_bonus) / max(denom, 1.0), 6)

    def _format_matches(self, tools: Iterable[dict], scores: Iterable[float], variant: str) -> list[dict]:
        matches = []
        for rank, (tool, score) in enumerate(zip(tools, scores), start=1):
            item = dict(tool)
            item["_rank"] = rank
            item["_score"] = float(score)
            item["_router_variant"] = variant
            matches.append(item)
        return matches

    def _apply_abstention(self, matches: list[dict], abstain_threshold: float | None) -> list[dict]:
        if abstain_threshold is None or not matches:
            return matches
        top_score = matches[0].get("_max_retrieval_score", matches[0].get("_retrieval_score", matches[0].get("_score", 0.0)))
        try:
            should_abstain = float(top_score) < abstain_threshold
        except (TypeError, ValueError):
            should_abstain = False
        if should_abstain:
            return []
        for item in matches:
            item["_abstain_threshold"] = abstain_threshold
        return matches

    def _attach_max_retrieval(self, matches: list[dict], retrieval_scores: list[float]) -> list[dict]:
        max_retrieval = max(retrieval_scores) if retrieval_scores else 0.0
        for item in matches:
            item["_max_retrieval_score"] = max_retrieval
        return matches
