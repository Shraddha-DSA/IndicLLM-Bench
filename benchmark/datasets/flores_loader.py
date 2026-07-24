from __future__ import annotations

from datasets import load_dataset

from benchmark.core import Registry

from .base_loader import BaseDatasetLoader
from .unified_dataset import UnifiedDataset, UnifiedSample


@Registry.register_dataset("flores")
class FloresLoader(BaseDatasetLoader):
    """
    Loader for FLORES-200 translation benchmark.
    """

    def __init__(
        self,
        source_language: str = "eng_Latn",
        target_language: str = "hin_Deva",
        split: str = "devtest",
        cache_dir: str | None = None,
    ) -> None:

        super().__init__(
            dataset_name="facebook/flores",
            split=split,
            cache_dir=cache_dir,
        )

        self.source_language = source_language
        self.target_language = target_language

    def load_raw(self):
        """
        Download FLORES dataset.
        """

        dataset = load_dataset(
            self.dataset_name,
            split=self.split,
            cache_dir=self.cache_dir,
        )

        return dataset

    def preprocess(self) -> UnifiedDataset:
        """
        Convert FLORES dataset into UnifiedDataset.
        """

        raw_dataset = self.load_raw()

        dataset = UnifiedDataset()

        for row in raw_dataset:

            source_text = row[self.source_language]
            target_text = row[self.target_language]

            sample = UnifiedSample(
                task="translation",
                input=source_text,
                reference=target_text,
                language=self.target_language,
                source_language=self.source_language,
                target_language=self.target_language,
                metadata={
                    "dataset": "FLORES-200",
                },
            )

            dataset.add(sample)

        return dataset