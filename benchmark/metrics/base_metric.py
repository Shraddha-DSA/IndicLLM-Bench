from __future__ import annotations

"""
Base Metric Interface

Every evaluation metric in IndicLLM-Bench
must inherit from this class.
"""

from abc import ABC, abstractmethod


class BaseMetric(ABC):
    """
    Abstract base class for all metrics.
    """

    #: Metric name
    name: str = ""

    @abstractmethod
    def compute(
        self,
        predictions: list[str],
        references: list[str],
    ) -> dict:
        """
        Compute metric.

        Returns
        -------
        dict
            Example:
            {
                "bleu": 38.42
            }
        """
        raise NotImplementedError

    def __call__(
        self,
        predictions: list[str],
        references: list[str],
    ) -> dict:
        """
        Allows metric(predictions, references)
        """

        return self.compute(
            predictions,
            references,
        )