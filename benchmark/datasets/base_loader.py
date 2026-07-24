from __future__ import annotations

"""
Base Dataset Loader

All dataset loaders (FLORES, IndicQA, WikiLingua, etc.)
must inherit from this class.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from datasets import Dataset, DatasetDict

from .unified_dataset import UnifiedDataset


class BaseDatasetLoader(ABC):
    """
    Abstract base class for all dataset loaders.
    """

    def __init__(
        self,
        dataset_name: str,
        split: str = "test",
        cache_dir: Optional[str] = None,
    ) -> None:

        self.dataset_name = dataset_name
        self.split = split
        self.cache_dir = cache_dir

    @abstractmethod
    def load_raw(self) -> Dataset | DatasetDict:
        """
        Download/load the original dataset.

        Returns
        -------
        Dataset | DatasetDict
        """
        pass

    @abstractmethod
    def preprocess(self) -> UnifiedDataset:
        """
        Convert raw dataset into UnifiedDataset.
        """
        pass

    def validate(self, dataset: UnifiedDataset) -> None:
        """
        Basic validation.
        """

        if len(dataset) == 0:
            raise ValueError("Dataset contains zero samples.")

        for sample in dataset:

            if not sample.input:
                raise ValueError("Input text cannot be empty.")

            if not sample.reference:
                raise ValueError("Reference text cannot be empty.")

            if not sample.task:
                raise ValueError("Task cannot be empty.")

            if not sample.language:
                raise ValueError("Language cannot be empty.")

    def save(
        self,
        dataset: UnifiedDataset,
        output_path: str | Path,
    ) -> None:
        """
        Save processed dataset.
        """

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        dataset.save_json(str(output_path))

    def run(
        self,
        output_path: Optional[str] = None,
    ) -> UnifiedDataset:
        """
        Complete pipeline.

        Load
        ↓
        Preprocess
        ↓
        Validate
        ↓
        Save(optional)
        """

        dataset = self.preprocess()

        self.validate(dataset)

        if output_path is not None:
            self.save(dataset, output_path)

        return dataset