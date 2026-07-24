from __future__ import annotations

from abc import ABC, abstractmethod


class BaseEvaluator(ABC):
    """
    Base evaluator for benchmark tasks.
    """

    @abstractmethod
    def evaluate(
        self,
        predictions: list[str],
        references: list[str],
    ) -> dict:
        """
        Returns a dictionary containing metric results.
        """
        raise NotImplementedError