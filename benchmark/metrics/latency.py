from __future__ import annotations

from benchmark.core import Registry
from .base_metric import BaseMetric


@Registry.register_metric("latency")
class LatencyMetric(BaseMetric):

    name = "latency"

    def compute(
        self,
        predictions: list[str],
        references: list[str],
    ) -> dict:

        return {}