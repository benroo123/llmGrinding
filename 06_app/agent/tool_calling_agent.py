"""Simple tool-calling agent skeleton.

No external LLM dependency: the planner is rule-based for clarity.
Replace `plan_step` with model function-calling in production.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ToolResult:
    tool: str
    output: str


def tool_list_files(path: str) -> str:
    p = Path(path)
    if not p.exists():
        return f"Path not found: {path}"
    entries = sorted([x.name for x in p.iterdir()])
    return "\n".join(entries[:200])


def tool_read_file(path: str, max_chars: int = 1000) -> str:
    p = Path(path)
    if not p.exists() or not p.is_file():
        return f"File not found: {path}"
    return p.read_text(encoding="utf-8", errors="ignore")[:max_chars]


def plan_step(question: str) -> dict:
    q = question.lower()
    if "files" in q and "docs" in q:
        return {"tool": "list_files", "args": {"path": "./docs"}}
    if "read" in q and ".md" in q:
        token = next((part for part in question.split() if part.endswith(".md")), "README.md")
        return {"tool": "read_file", "args": {"path": token}}
    return {"tool": "none", "args": {}}


def execute(plan: dict) -> ToolResult:
    tool = plan["tool"]
    args = plan["args"]

    if tool == "list_files":
        return ToolResult(tool=tool, output=tool_list_files(**args))
    if tool == "read_file":
        return ToolResult(tool=tool, output=tool_read_file(**args))
    return ToolResult(tool="none", output="No tool needed; answer directly with known context.")


def answer(question: str, result: ToolResult) -> str:
    if result.tool == "none":
        return "No specific tool execution was selected. Expand planner rules or integrate an LLM tool caller."
    return f"Question: {question}\n\nTool: {result.tool}\n\nResult:\n{result.output}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", type=str, required=True)
    args = parser.parse_args()

    plan = plan_step(args.question)
    result = execute(plan)
    out = {
        "plan": plan,
        "answer": answer(args.question, result),
    }
    print(json.dumps(out, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
