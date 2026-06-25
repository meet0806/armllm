"""Central configuration loaded from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv() -> None:
    """Minimal .env loader so we don't add a dependency just for this."""
    env_file = Path(__file__).resolve().parent.parent / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()


@dataclass(frozen=True)
class Settings:
    model_path: str = os.getenv("ARMLLM_MODEL_PATH", "models/model.gguf")
    threads: int = int(os.getenv("ARMLLM_THREADS", str(os.cpu_count() or 4)))
    ctx: int = int(os.getenv("ARMLLM_CTX", "4096"))
    usd_per_hour: float = float(os.getenv("ARMLLM_INSTANCE_USD_PER_HOUR", "0.34"))
    hardware_label: str = os.getenv("ARMLLM_HARDWARE_LABEL", "Local CPU")

    @property
    def model_exists(self) -> bool:
        return Path(self.model_path).is_file()


settings = Settings()
