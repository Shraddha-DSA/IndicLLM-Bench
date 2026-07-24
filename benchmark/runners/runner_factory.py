# ============================================================
# File: benchmark/runners/runner_factory.py
# ============================================================

from __future__ import annotations

from typing import Dict, Type

from .base_runner import BaseRunner
from .llama_runner import LlamaRunner
from .gemma_runner import GemmaRunner
from .qwen_runner import QwenRunner


class RunnerFactory:

    _registry: Dict[str, Type[BaseRunner]] = {
        "llama": LlamaRunner,
        "gemma": GemmaRunner,
        "qwen": QwenRunner,
    }

    @classmethod
    def register(
        cls,
        name: str,
        runner: Type[BaseRunner],
    ):
        cls._registry[name.lower()] = runner

    @classmethod
    def create(
        cls,
        runner_name: str,
        model_name: str,
        **kwargs,
    ) -> BaseRunner:

        runner_name = runner_name.lower()

        if runner_name not in cls._registry:
            raise ValueError(
                f"Unknown runner: {runner_name}"
            )

        return cls._registry[runner_name](
            model_name=model_name,
            **kwargs,
        )

    @classmethod
    def available_runners(cls):
        return sorted(cls._registry.keys())