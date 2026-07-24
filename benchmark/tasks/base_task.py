from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from benchmark.datasets import UnifiedDataset


class BaseTask(ABC):
    """
    Base class for every benchmark task.
    """

    name: str = ""

    @abstractmethod
    def build_prompt(self, sample: Any) -> str:
        """
        Convert a dataset sample into a model prompt.
        """
        pass

    @abstractmethod
    def references(self, sample: Any):
        """
        Return reference answer(s).
        """
        pass

    def prepare(self, dataset: UnifiedDataset):

        prompts = []

        references = []

        for sample in dataset:

            prompts.append(
                self.build_prompt(sample)
            )

            references.append(
                self.references(sample)
            )

        return prompts, references