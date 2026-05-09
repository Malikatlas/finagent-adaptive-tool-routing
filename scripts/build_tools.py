from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROJECT_ROOT
from src.tools_builder import build_tool_registry, write_json


def main() -> int:
    finance_tools = build_tool_registry(PROJECT_ROOT, finance_only=True)
    all_tools = build_tool_registry(PROJECT_ROOT, finance_only=False)
    write_json(PROJECT_ROOT / "tools.json", finance_tools)
    write_json(PROJECT_ROOT / "tools_all.json", all_tools)
    summary = {
        "finance_tools": len(finance_tools),
        "all_tools": len(all_tools),
        "note": "Finance count is keyword-based from local StableToolBench files.",
    }
    write_json(PROJECT_ROOT / "artifacts" / "results" / "tool_inventory_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
