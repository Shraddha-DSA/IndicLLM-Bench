from __future__ import annotations

from benchmark.core import Registry
from .base_metric import BaseMetric


@Registry.register_metric("exact_match")
class ExactMatchMetric(BaseMetric):

    name = "exact_match"

    def compute(
        self,
        predictions: list[str],
        references: list[str],
    ) -> dict:

        correct = sum(
            p.strip() == r.strip()
            for p, r in zip(predictions, references)
        )

        return {
            "exact_match": round(correct / len(predictions), 4)
        }