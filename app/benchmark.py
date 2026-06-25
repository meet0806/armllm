"""Benchmark engine: compares model variants on tokens/sec, latency, memory, cost.

Each "variant" is typically the same base model at a different quantization
level (e.g. F16 vs INT8 vs INT4). The engine loads one variant at a time,
runs the prompt a few times, records metrics, then releases it before moving on.

In MOCK mode (no real model) it synthesizes plausible numbers for three
variants so the dashboard is fully demoable without downloading anything.
"""
from __future__ import annotations

import gc
import os
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import psutil

from .config import settings

PROC = psutil.Process(os.getpid())

DEFAULT_PROMPT = (
    "Explain why running large language models on Arm CPUs with quantization "
    "is cost-effective, in three sentences."
)


@dataclass
class VariantSpec:
    name: str          # e.g. "INT4 (Q4_K_M)"
    model_path: str    # path to the .gguf file (ignored in mock mode)
    note: str = ""


@dataclass
class VariantResult:
    name: str
    backend: str
    tokens_per_sec: float
    ttft_ms: float
    latency_ms: float          # total wall-clock per run
    memory_mb: float           # resident memory attributable to the model
    cost_per_1m_tokens: float  # USD to generate 1M output tokens
    model_size_mb: float
    completion_tokens: int
    runs: int
    note: str = ""
    raw: dict = field(default_factory=dict)


def _rss_mb() -> float:
    return PROC.memory_info().rss / (1024 * 1024)


def _file_size_mb(path: str) -> float:
    p = Path(path)
    return p.stat().st_size / (1024 * 1024) if p.is_file() else 0.0


def _cost_per_1m(tokens_per_sec: float) -> float:
    """USD to generate 1,000,000 output tokens at this throughput."""
    if tokens_per_sec <= 0:
        return float("inf")
    usd_per_sec = settings.usd_per_hour / 3600.0
    seconds_for_1m = 1_000_000 / tokens_per_sec
    return round(usd_per_sec * seconds_for_1m, 4)


def _benchmark_real(spec: VariantSpec, prompt: str, max_tokens: int, runs: int) -> VariantResult:
    from llama_cpp import Llama

    mem_before = _rss_mb()
    llm = Llama(
        model_path=spec.model_path,
        n_threads=settings.threads,
        n_ctx=settings.ctx,
        verbose=False,
    )
    mem_after_load = _rss_mb()

    tps_samples: list[float] = []
    ttft_samples: list[float] = []
    latency_samples: list[float] = []
    last_completion_tokens = 0

    for _ in range(runs):
        start = time.perf_counter()
        ttft: Optional[float] = None
        completion_tokens = 0
        for chunk in llm.create_completion(prompt=prompt, max_tokens=max_tokens, stream=True):
            if chunk["choices"][0]["text"]:
                if ttft is None:
                    ttft = time.perf_counter() - start
                completion_tokens += 1
        total = time.perf_counter() - start
        gen_time = max(total - (ttft or 0), 1e-9)
        tps_samples.append(completion_tokens / gen_time)
        ttft_samples.append((ttft or total) * 1000)
        latency_samples.append(total * 1000)
        last_completion_tokens = completion_tokens

    # Release the model before the next variant.
    del llm
    gc.collect()

    tps = statistics.mean(tps_samples)
    return VariantResult(
        name=spec.name,
        backend="llama.cpp",
        tokens_per_sec=round(tps, 2),
        ttft_ms=round(statistics.mean(ttft_samples), 2),
        latency_ms=round(statistics.mean(latency_samples), 2),
        memory_mb=round(max(mem_after_load - mem_before, 0), 1),
        cost_per_1m_tokens=_cost_per_1m(tps),
        model_size_mb=round(_file_size_mb(spec.model_path), 1),
        completion_tokens=last_completion_tokens,
        runs=runs,
        note=spec.note,
        raw={"tps_samples": [round(x, 2) for x in tps_samples]},
    )


# Synthetic profiles used when no real model is present. Numbers are illustrative
# and clearly labelled as simulated in the dashboard.
_MOCK_PROFILES = {
    "F16 (baseline)": dict(tps=11.0, ttft=480, mem=6200, size=6300, note="Unquantized baseline"),
    "INT8 (Q8_0)": dict(tps=19.5, ttft=300, mem=3400, size=3500, note="2x smaller, ~higher quality"),
    "INT4 (Q4_K_M)": dict(tps=34.0, ttft=180, mem=1900, size=2000, note="Best speed/size trade-off"),
}


def _benchmark_mock(spec: VariantSpec, max_tokens: int, runs: int) -> VariantResult:
    profile = _MOCK_PROFILES.get(spec.name, dict(tps=20.0, ttft=300, mem=3000, size=3000, note=""))
    tps = float(profile["tps"])
    # Simulate the actual generation so latency reflects throughput.
    per_token = 1.0 / tps
    completion_tokens = min(max_tokens, 64)
    latency_ms = (float(profile["ttft"]) / 1000 + completion_tokens * per_token) * 1000
    return VariantResult(
        name=spec.name,
        backend="mock",
        tokens_per_sec=round(tps, 2),
        ttft_ms=float(profile["ttft"]),
        latency_ms=round(latency_ms, 2),
        memory_mb=float(profile["mem"]),
        cost_per_1m_tokens=_cost_per_1m(tps),
        model_size_mb=float(profile["size"]),
        completion_tokens=completion_tokens,
        runs=runs,
        note=str(profile["note"]) + " (simulated)",
        raw={"simulated": True},
    )


def default_variants() -> list[VariantSpec]:
    """Three standard quantization variants for the comparison."""
    return [
        VariantSpec("F16 (baseline)", "models/model-f16.gguf", "Unquantized"),
        VariantSpec("INT8 (Q8_0)", "models/model-q8_0.gguf", "8-bit"),
        VariantSpec("INT4 (Q4_K_M)", "models/model-q4_k_m.gguf", "4-bit"),
    ]


def run_benchmark(
    variants: Optional[list[VariantSpec]] = None,
    prompt: str = DEFAULT_PROMPT,
    max_tokens: int = 64,
    runs: int = 3,
) -> dict:
    variants = variants or default_variants()
    results: list[VariantResult] = []

    for spec in variants:
        if Path(spec.model_path).is_file():
            results.append(_benchmark_real(spec, prompt, max_tokens, runs))
        else:
            results.append(_benchmark_mock(spec, max_tokens, runs))

    simulated = any(r.backend == "mock" for r in results)
    baseline = results[0] if results else None
    summary = {}
    if baseline and len(results) > 1:
        best = max(results, key=lambda r: r.tokens_per_sec)
        summary = {
            "baseline_name": baseline.name,
            "best_name": best.name,
            "speedup_x": round(best.tokens_per_sec / baseline.tokens_per_sec, 2)
            if baseline.tokens_per_sec else None,
            "memory_reduction_pct": round(
                (1 - best.memory_mb / baseline.memory_mb) * 100, 1
            ) if baseline.memory_mb else None,
            "cost_reduction_pct": round(
                (1 - best.cost_per_1m_tokens / baseline.cost_per_1m_tokens) * 100, 1
            ) if baseline.cost_per_1m_tokens not in (0, float("inf")) else None,
        }

    return {
        "hardware": settings.hardware_label,
        "usd_per_hour": settings.usd_per_hour,
        "threads": settings.threads,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "runs": runs,
        "simulated": simulated,
        "summary": summary,
        "results": [asdict(r) for r in results],
        "timestamp": time.time(),
    }
