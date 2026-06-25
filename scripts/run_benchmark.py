#!/usr/bin/env python3
"""Run the quantization benchmark from the CLI and save results to JSON.

Usage:
    python scripts/run_benchmark.py --runs 3 --max-tokens 64
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Allow running from repo root without installation.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.benchmark import run_benchmark  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="ArmLLM quantization benchmark")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    kwargs = {"max_tokens": args.max_tokens, "runs": args.runs}
    if args.prompt:
        kwargs["prompt"] = args.prompt

    data = run_benchmark(**kwargs)

    out_path = args.out or f"benchmarks/results/bench-{int(time.time())}.json"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    print(f"\nHardware: {data['hardware']}  ({'SIMULATED' if data['simulated'] else 'REAL'})")
    print(f"{'Variant':<18}{'tok/s':>8}{'TTFT ms':>10}{'Mem MB':>9}{'$/1M':>9}")
    for r in data["results"]:
        print(f"{r['name']:<18}{r['tokens_per_sec']:>8}{r['ttft_ms']:>10}{r['memory_mb']:>9}{r['cost_per_1m_tokens']:>9}")
    if data["summary"]:
        s = data["summary"]
        print(f"\nBest: {s['best_name']} — {s['speedup_x']}x faster, "
              f"{s['memory_reduction_pct']}% less memory, {s['cost_reduction_pct']}% cheaper "
              f"vs {s['baseline_name']}")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
