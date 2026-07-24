# ============================================================
# File: benchmark/runners/base_runner.py
# ============================================================

from __future__ import annotations

"""
Base Runner

Every model (Llama, Gemma, Qwen, Sarvam, etc.)
must inherit from this class.
"""

from abc import ABC, abstractmethod
from typing import Any


class BaseRunner(ABC):
    """
    Abstract base class for all LLM runners.
    """

    def __init__(
        self,
        model_name: str,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        do_sample: bool = False,
        device: str = "auto",
    ) -> None:

        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.do_sample = do_sample
        self.device = device

    @abstractmethod
    def load_model(self) -> None:
        """
        Load tokenizer and model.
        """
        raise NotImplementedError

    @abstractmethod
    def generate(
        self,
        prompt: str,
    ) -> str:
        """
        Generate output for a single prompt.
        """
        raise NotImplementedError

    def batch_generate(
        self,
        prompts: list[str],
    ) -> list[str]:
        """
        Generate outputs for multiple prompts.

        Default implementation simply loops over
        generate(). Can be overridden for efficient
        batch inference.
        """

        outputs = []

        for prompt in prompts:
            outputs.append(self.generate(prompt))

        return outputs

    def __call__(self, prompt: str) -> str:
        """
        Allows runner(prompt)
        """

        return self.generate(prompt)

    def get_config(self) -> dict[str, Any]:
        """
        Returns generation configuration.
        """

        return {
            "model_name": self.model_name,
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "do_sample": self.do_sample,
            "device": self.device,
        }

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"model='{self.model_name}')"
        )