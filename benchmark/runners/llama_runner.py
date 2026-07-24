# ============================================================
# File: benchmark/runners/llama_runner.py
# ============================================================

from __future__ import annotations

from .huggingface_runner import HuggingFaceRunner


class LlamaRunner(HuggingFaceRunner):
    """
    Runner for Meta Llama models.

    Examples
    --------
    meta-llama/Llama-3.2-3B-Instruct
    meta-llama/Llama-3.1-8B-Instruct
    """

    def __init__(self, model_name: str, **kwargs):
        super().__init__(
            model_name=model_name,
            **kwargs,
        )