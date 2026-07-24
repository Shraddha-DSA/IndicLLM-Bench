from __future__ import annotations

"""
Configuration loader for IndicLLM-Bench.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class BenchmarkConfig:
    """
    Main benchmark configuration.
    """

    model: str
    dataset: str
    task: str

    batch_size: int = 8
    max_new_tokens: int = 256
    temperature: float = 0.0

    output_dir: str = "outputs"

    metrics: list[str] | None = None

    device: str = "auto"


class ConfigLoader:

    @staticmethod
    def load(path: str | Path) -> BenchmarkConfig:

        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(path)

        with open(path, encoding="utf-8") as f:
            config: dict[str, Any] = yaml.safe_load(f)

        return BenchmarkConfig(**config)

    @staticmethod
    def save(
        config: BenchmarkConfig,
        path: str | Path,
    ):

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with open(path, "w") as f:
            yaml.safe_dump(
                config.__dict__,
                f,
                sort_keys=False,
            )