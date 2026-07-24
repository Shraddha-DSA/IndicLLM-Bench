# ============================================================
# File: benchmark/runners/qwen_runner.py
# ============================================================

from __future__ import annotations

from .huggingface_runner import HuggingFaceRunner
from benchmark.core import Registry

@Registry.register_model("qwen")
class QwenRunner(HuggingFaceRunner):
    """
    Runner for Qwen models.

    Examples
    --------
    Qwen/Qwen3-4B-Instruct
    Qwen/Qwen2.5-7B-Instruct
    """

    def __init__(self, model_name: str, **kwargs):
        super().__init__(
            model_name=model_name,
            **kwargs,
        )