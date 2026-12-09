"""Runtime configuration. Nothing here touches the network."""

from __future__ import annotations

import os
import random
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CV_ASSURE_", env_file=".env", extra="ignore"
    )

    workdir: Path = Field(default_factory=Path.cwd)
    cache_dir: Path = Path(".cv_assure_cache")
    audit_log_path: Path = Path("audit.jsonl")
    key_path: Path = Path("keys/ed25519.pem")
    public_key_path: Path = Path("keys/ed25519.pub")
    report_path: Path = Path("report.json")

    batch_size: int = 8
    max_workers: int = 1
    seed: int = 0

    # Resource strategy: decode once into a memory-mapped analysis cache on large datasets.
    mmap_images: bool = True
    mmap_min_images: int = 128
    # Trigger activation clustering supports PCA, ICA, or "auto" (best separation wins).
    activation_projection: str = "auto"

    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"

    # Detection thresholds live here so a run can be reproduced from its config digest.
    duplicate_hamming: int = 6
    blackbox_probe_count: int = 64
    neural_cleanse_steps: int = 120
    neural_cleanse_mad: float = 2.0
    strip_superimpose: int = 8
    strip_entropy_floor: float = 0.35


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def seed_everything(seed: int | None = None) -> int:
    """Seed every RNG the framework can reach. Returns the seed actually used."""
    s = get_settings().seed if seed is None else seed
    random.seed(s)
    os.environ["PYTHONHASHSEED"] = str(s)
    try:
        import numpy as np

        np.random.seed(s)
    except ImportError:  # pragma: no cover - numpy is a hard dependency
        pass
    try:
        import torch

        torch.manual_seed(s)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass
    return s


__all__ = ["Settings", "get_settings", "seed_everything"]
