from __future__ import annotations

"""
Dataset Factory

Provides a single interface for creating dataset loaders.

Example
-------
loader = DatasetFactory.create(
    "flores",
    source_language="eng_Latn",
    target_language="hin_Deva"
)
"""

from typing import Dict, Type

from .base_loader import BaseDatasetLoader
from .flores_loader import FloresLoader


class DatasetFactory:
    """
    Factory class responsible for creating
    dataset loader instances.
    """

    _registry: Dict[str, Type[BaseDatasetLoader]] = {
        "flores": FloresLoader,
    }

    @classmethod
    def register(
        cls,
        name: str,
        loader_class: Type[BaseDatasetLoader],
    ) -> None:
        """
        Register a new dataset loader.

        Example
        -------
        DatasetFactory.register(
            "indicqa",
            IndicQALoader
        )
        """

        cls._registry[name.lower()] = loader_class

    @classmethod
    def create(
        cls,
        dataset_name: str,
        **kwargs,
    ) -> BaseDatasetLoader:
        """
        Create dataset loader.

        Parameters
        ----------
        dataset_name : str

        Returns
        -------
        BaseDatasetLoader
        """

        dataset_name = dataset_name.lower()

        if dataset_name not in cls._registry:
            available = ", ".join(cls._registry.keys())

            raise ValueError(
                f"Dataset '{dataset_name}' is not registered.\n"
                f"Available datasets: {available}"
            )

        loader_cls = cls._registry[dataset_name]

        return loader_cls(**kwargs)

    @classmethod
    def available_datasets(cls) -> list[str]:
        """
        Return all registered datasets.
        """

        return sorted(cls._registry.keys())