from __future__ import annotations

from benchmark.core import Registry

from .base_evaluator import BaseEvaluator


@Registry.register_evaluator("translation")
class TranslationEvaluator(BaseEvaluator):
    """
    Translation evaluator.

    Automatically evaluates using all metrics
    specified in the config.
    """

    def __init__(
        self,
        metrics: list[str],
    ) -> None:

        self.metrics = []

        for metric_name in metrics:

            metric_cls = Registry.get_metric(metric_name)

            self.metrics.append(metric_cls())

    def evaluate(
        self,
        predictions: list[str],
        references: list[str],
    ) -> dict:

        results = {}

        for metric in self.metrics:

            results.update(
                metric.compute(
                    predictions,
                    references,
                )
            )

        return results