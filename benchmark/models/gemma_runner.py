# ============================================================
# File: benchmark/runners/gemma_runner.py
# ============================================================

from __future__ import annotations

from svcs import Registry

from .huggingface_runner import HuggingFaceRunner
from benchmark.core import Registry

@Registry.register_model("gemma")
class GemmaRunner(HuggingFaceRunner):
    """
    Runner for Google Gemma models.

    Examples
    --------
    google/gemma-3-4b-it
    google/gemma-2-9b-it
    """

    def __init__(self, model_name: str, **kwargs):
        super().__init__(
            model_name=model_name,
            **kwargs,
        )