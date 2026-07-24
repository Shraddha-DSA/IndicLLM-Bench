from __future__ import annotations

from benchmark.core import Registry

from .base_metric import BaseMetric


@Registry.register_metric("accuracy")
class AccuracyMetric(BaseMetric):

    name = "accuracy"

    def compute(
        self,
        predictions: list[str],
        references: list[str],
    ) -> dict:

        if len(predictions) != len(references):
            raise ValueError(
                "Predictions and references length mismatch."
            )

        correct = sum(
            pred.strip() == ref.strip()
            for pred, ref in zip(predictions, references)
        )

        accuracy = correct / len(predictions) if predictions else 0.0

        return {
            "accuracy": round(accuracy, 4)
        }