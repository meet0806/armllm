"""ArmLLM FastAPI server: OpenAI-compatible chat + agent + benchmark dashboard."""
from __future__ import annotations

import time
import uuid
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent import run_agent
from .benchmark import DEFAULT_PROMPT, run_benchmark
from .config import settings
from .llm import get_backend, is_mock

app = FastAPI(title="ArmLLM", version="0.1.0")

DASHBOARD_DIR = Path(__file__).resolve().parent.parent / "dashboard"


# --- Schemas -----------------------------------------------------------------

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    max_tokens: int = 256
    temperature: float = 0.7
    model: str = "armllm"


class AgentRequest(BaseModel):
    query: str
    max_tokens: int = 200


class BenchmarkRequest(BaseModel):
    prompt: str = Field(default=DEFAULT_PROMPT)
    max_tokens: int = 64
    runs: int = 3


# --- Helpers -----------------------------------------------------------------

def _messages_to_prompt(messages: list[ChatMessage]) -> str:
    parts = []
    for m in messages:
        parts.append(f"{m.role.capitalize()}: {m.content}")
    parts.append("Assistant:")
    return "\n".join(parts)


# --- Routes ------------------------------------------------------------------

@app.get("/api/info")
def info() -> dict:
    return {
        "name": "ArmLLM",
        "hardware": settings.hardware_label,
        "threads": settings.threads,
        "ctx": settings.ctx,
        "usd_per_hour": settings.usd_per_hour,
        "mock_mode": is_mock(),
        "model_path": settings.model_path,
        "model_loaded": settings.model_exists,
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest) -> JSONResponse:
    """OpenAI-compatible endpoint so existing clients/SDKs work unchanged."""
    prompt = _messages_to_prompt(req.messages)
    gen = get_backend().generate(
        prompt, max_tokens=req.max_tokens, temperature=req.temperature
    )
    return JSONResponse(
        {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": gen.text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": gen.prompt_tokens,
                "completion_tokens": gen.completion_tokens,
                "total_tokens": gen.prompt_tokens + gen.completion_tokens,
            },
            "armllm_metrics": {
                "backend": gen.backend,
                "tokens_per_sec": round(gen.tokens_per_sec, 2),
                "ttft_ms": round(gen.ttft_s * 1000, 2),
                "total_ms": round(gen.total_s * 1000, 2),
            },
        }
    )


@app.post("/api/agent")
def agent(req: AgentRequest) -> dict:
    return run_agent(req.query, max_tokens=req.max_tokens)


@app.post("/api/benchmark")
def benchmark(req: BenchmarkRequest) -> dict:
    return run_benchmark(prompt=req.prompt, max_tokens=req.max_tokens, runs=req.runs)


@app.get("/")
def root() -> FileResponse:
    return FileResponse(DASHBOARD_DIR / "index.html")


# Serve dashboard static assets (css/js) if present.
if DASHBOARD_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=DASHBOARD_DIR), name="static")
