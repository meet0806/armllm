"""Minimal tool-using agent.

Demonstrates the 'agentic workload' angle for Track 2: the local CPU LLM
decides whether to call a tool, the tool runs, and the result is fed back.
Kept intentionally small and dependency-free. Works best with a real model;
in mock mode it still exercises the tool-routing loop.
"""
from __future__ import annotations

import ast
import datetime as _dt
import operator as _op
import re
from typing import Callable

from .llm import get_backend

# --- Safe calculator (no eval) ------------------------------------------------

_OPS = {
    ast.Add: _op.add, ast.Sub: _op.sub, ast.Mult: _op.mul,
    ast.Div: _op.truediv, ast.Pow: _op.pow, ast.USub: _op.neg,
    ast.Mod: _op.mod,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("unsupported expression")


def tool_calc(expr: str) -> str:
    try:
        return str(_safe_eval(ast.parse(expr, mode="eval").body))
    except Exception as exc:
        return f"calc error: {exc}"


def tool_time(_: str) -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


TOOLS: dict[str, Callable[[str], str]] = {
    "calc": tool_calc,
    "time": tool_time,
}


def run_agent(query: str, max_tokens: int = 200) -> dict:
    """Single-step tool routing then an LLM answer."""
    steps: list[dict] = []

    # Heuristic routing: math-looking queries go to the calculator.
    math_match = re.search(r"[-+*/(). 0-9]{3,}", query)
    if any(w in query.lower() for w in ("calculate", "compute", "what is")) and math_match:
        expr = math_match.group(0).strip()
        result = tool_calc(expr)
        steps.append({"tool": "calc", "input": expr, "output": result})
    elif any(w in query.lower() for w in ("time", "date", "now")):
        result = tool_time("")
        steps.append({"tool": "time", "input": "", "output": result})

    tool_context = "\n".join(
        f"[tool:{s['tool']}] {s['input']} -> {s['output']}" for s in steps
    )
    tool_block = f"Tool results:\n{tool_context}\n" if tool_context else ""
    prompt = (
        "You are a helpful assistant running on an Arm CPU.\n"
        f"{tool_block}"
        f"User: {query}\nAssistant:"
    )
    gen = get_backend().generate(prompt, max_tokens=max_tokens)
    return {
        "answer": gen.text.strip(),
        "tool_steps": steps,
        "backend": gen.backend,
        "tokens_per_sec": round(gen.tokens_per_sec, 2),
    }
