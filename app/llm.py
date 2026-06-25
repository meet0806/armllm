"""Inference backend.

Wraps llama-cpp-python when a GGUF model is available. Falls back to a
deterministic MOCK backend when no model is present, so the API and dashboard
are fully usable before you have a model or an Arm VM provisioned.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterator

from .config import settings


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    ttft_s: float            # time to first token
    total_s: float           # total wall-clock generation time
    backend: str             # "llama.cpp" or "mock"
    extra: dict = field(default_factory=dict)

    @property
    def tokens_per_sec(self) -> float:
        gen_time = max(self.total_s - self.ttft_s, 1e-9)
        return self.completion_tokens / gen_time


class MockBackend:
    """Tiny stand-in that imitates streaming latency without a real model."""

    name = "mock"

    def __init__(self, label: str = "mock") -> None:
        self.label = label

    def generate(self, prompt: str, max_tokens: int = 128, **_: object) -> GenerationResult:
        start = time.perf_counter()
        # Simulate a small per-token cost so benchmarks produce sane numbers.
        words = (
            "ArmLLM is running in mock mode. Provide a real GGUF model via "
            "ARMLLM_MODEL_PATH to serve actual completions on Arm CPUs."
        ).split()
        out_tokens = min(max_tokens, len(words))
        ttft = None
        for i in range(out_tokens):
            time.sleep(0.004)  # ~250 tok/s simulated
            if i == 0:
                ttft = time.perf_counter() - start
        total = time.perf_counter() - start
        return GenerationResult(
            text=" ".join(words[:out_tokens]),
            prompt_tokens=max(len(prompt.split()), 1),
            completion_tokens=out_tokens,
            ttft_s=ttft or total,
            total_s=total,
            backend=self.name,
            extra={"label": self.label},
        )


class LlamaBackend:
    """Real inference via llama-cpp-python (built with KleidiAI on Arm)."""

    name = "llama.cpp"

    def __init__(self, model_path: str, n_threads: int, n_ctx: int) -> None:
        from llama_cpp import Llama  # imported lazily so mock mode needs no dep

        self.model_path = model_path
        self._llm = Llama(
            model_path=model_path,
            n_threads=n_threads,
            n_ctx=n_ctx,
            verbose=False,
        )

    def generate(self, prompt: str, max_tokens: int = 128, **kwargs: object) -> GenerationResult:
        start = time.perf_counter()
        ttft: float | None = None
        pieces: list[str] = []
        completion_tokens = 0

        stream: Iterator[dict] = self._llm.create_completion(
            prompt=prompt,
            max_tokens=max_tokens,
            stream=True,
            temperature=float(kwargs.get("temperature", 0.7)),
        )
        for chunk in stream:
            token_text = chunk["choices"][0]["text"]
            if token_text:
                if ttft is None:
                    ttft = time.perf_counter() - start
                pieces.append(token_text)
                completion_tokens += 1

        total = time.perf_counter() - start
        text = "".join(pieces)
        prompt_tokens = len(self._llm.tokenize(prompt.encode("utf-8")))
        return GenerationResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            ttft_s=ttft or total,
            total_s=total,
            backend=self.name,
            extra={"model_path": self.model_path},
        )


_backend: MockBackend | LlamaBackend | None = None


def get_backend() -> MockBackend | LlamaBackend:
    """Lazily construct and cache the active backend."""
    global _backend
    if _backend is not None:
        return _backend

    if settings.model_exists:
        try:
            _backend = LlamaBackend(
                model_path=settings.model_path,
                n_threads=settings.threads,
                n_ctx=settings.ctx,
            )
        except Exception as exc:  # pragma: no cover - depends on runtime env
            print(f"[armllm] Falling back to mock backend: {exc}")
            _backend = MockBackend(label="mock-fallback")
    else:
        print(
            f"[armllm] No model at '{settings.model_path}'. Running in MOCK mode. "
            "Set ARMLLM_MODEL_PATH to a .gguf file for real inference."
        )
        _backend = MockBackend()
    return _backend


def is_mock() -> bool:
    return isinstance(get_backend(), MockBackend)
