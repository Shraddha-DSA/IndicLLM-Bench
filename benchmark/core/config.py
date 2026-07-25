from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(slots=True)
class ModelConfig:
    runner: str
    model_id: str


@dataclass(slots=True)
class DatasetConfig:
    name: str
    params: dict = field(default_factory=dict)


@dataclass(slots=True)
class GenerationConfig:
    max_new_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    do_sample: bool = False


@dataclass(slots=True)
class BenchmarkConfig:
    models: list[ModelConfig]
    datasets: list[DatasetConfig]
    task: str
    metrics: list[str]
    generation: GenerationConfig
    output_dir: str = "outputs"
    device: str = "auto"


class ConfigLoader:

    @staticmethod
    def load(path: str | Path) -> BenchmarkConfig:

        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        return BenchmarkConfig(
            models=[
                ModelConfig(**model)
                for model in cfg["models"]
            ],
            datasets=[
                DatasetConfig(**dataset)
                for dataset in cfg["datasets"]
            ],
            task=cfg["task"],
            metrics=cfg["metrics"],
            generation=GenerationConfig(**cfg["generation"]),
            output_dir=cfg.get("output_dir", "outputs"),
            device=cfg.get("device", "auto"),
        )