from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROJECT_ROOT
from src.router import SemanticRouter


def main() -> int:
    router = SemanticRouter(PROJECT_ROOT / "tools.json")
    try:
        summary = router.build_index(PROJECT_ROOT / "tools.faiss", PROJECT_ROOT / "tool_embeddings.npy")
    except Exception as exc:
        print(f"Index build failed: {exc}")
        print("Install ML dependencies or use router lexical fallback for deterministic checks.")
        return 1
    path = PROJECT_ROOT / "artifacts" / "results" / "index_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
