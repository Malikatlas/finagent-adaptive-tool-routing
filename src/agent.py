from __future__ import annotations

import re

from src.config import get_config
from src.real_tool_caller import call_real_tool
from src.schema_reconciler import reconcile_tool_response


SYSTEM_PROMPT = """You are a financial data assistant.
Choose exactly one tool from the list and answer in this format:

Action: <exact_tool_name>
Action Input: <short input>

Available tools:
{tool_list}
"""


def _parse_action(text: str) -> tuple[str | None, str | None]:
    action = re.search(r"Action:\s*(.+)", text, re.IGNORECASE)
    action_input = re.search(r"Action Input:\s*(.+)", text, re.IGNORECASE)
    return (
        action.group(1).strip() if action else None,
        action_input.group(1).strip() if action_input else None,
    )


def _select_tool_by_name(name: str | None, tools: list[dict]) -> dict | None:
    if not tools:
        return None
    if not name:
        return tools[0]
    for tool in tools:
        if str(tool.get("name", "")).strip() == name.strip():
            return tool
    return tools[0]


def run_agent(query: str, tools: list[dict], backend: str = "openai", model: str | None = None, dry_run: bool = False) -> dict:
    if not tools:
        return {"query": query, "success": False, "error": "No tools provided", "selected_tool": None, "output": ""}

    config = get_config()
    backend = (backend or config.llm_backend or "openai").lower()
    model = model or config.openai_model
    tool_list = "\n".join(
        f"{idx + 1}. {tool.get('name')}: {str(tool.get('description', ''))[:240]}"
        for idx, tool in enumerate(tools)
    )

    if dry_run or backend in {"lexical", "offline"}:
        selected_tool = tools[0]
        raw = call_real_tool(selected_tool, query)
        reconciled = reconcile_tool_response(str(selected_tool.get("name", "")), raw)
        return {
            "query": query,
            "success": True,
            "backend": "offline",
            "model": None,
            "selected_tool": selected_tool.get("name"),
            "output": "Offline dry run selected the top routed tool.",
            "raw_response": raw,
            "reconciled_response": reconciled,
        }

    if backend != "openai":
        return {"query": query, "success": False, "error": f"Unsupported backend: {backend}", "selected_tool": None, "output": ""}
    if not config.has_openai_key:
        return {
            "query": query,
            "success": False,
            "backend": "openai",
            "model": model,
            "error": "OPENAI_API_KEY is not set. Create .env from .env.example.",
            "selected_tool": None,
            "output": "",
        }

    try:
        from openai import OpenAI

        client = OpenAI(api_key=config.openai_api_key)
        response = client.chat.completions.create(
            model=model,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT.format(tool_list=tool_list)},
                {"role": "user", "content": query},
            ],
        )
        content = response.choices[0].message.content or ""
        action, action_input = _parse_action(content)
        selected_tool = _select_tool_by_name(action, tools)
        raw = call_real_tool(selected_tool, action_input or query)
        reconciled = reconcile_tool_response(str(selected_tool.get("name", "")), raw)
        return {
            "query": query,
            "success": bool(selected_tool),
            "backend": "openai",
            "model": model,
            "selected_tool": selected_tool.get("name") if selected_tool else None,
            "output": content,
            "raw_response": raw,
            "reconciled_response": reconciled,
        }
    except Exception as exc:
        return {
            "query": query,
            "success": False,
            "backend": "openai",
            "model": model,
            "error": str(exc),
            "selected_tool": None,
            "output": "",
        }
