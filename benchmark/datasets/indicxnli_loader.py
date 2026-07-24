from __future__ import annotations

from datasets import load_dataset

from benchmark.core import Registry

from .base_loader import BaseDatasetLoader
from .unified_dataset import UnifiedDataset, UnifiedSample


@Registry.register_dataset("indicxnli")
class IndicXNLILoader(BaseDatasetLoader):
    """
    Loader for IndicXNLI.
    """

    def __init__(
        self,
        language: str = "hi",
        split: str = "validation",
        cache_dir: str | None = None,
    ) -> None:

        super().__init__(
            dataset_name="Divyanshu/indicxnli",
            split=split,
            cache_dir=cache_dir,
        )

        self.language = language

    def load_raw(self):

        return load_dataset(
            self.dataset_name,
            self.language,
            split=self.split,
            cache_dir=self.cache_dir,
        )

    def preprocess(self) -> UnifiedDataset:

        raw_dataset = self.load_raw()

        dataset = UnifiedDataset()

        label_map = {
            0: "entailment",
            1: "neutral",
            2: "contradiction",
        }

        for row in raw_dataset:

            premise = row["premise"]
            hypothesis = row["hypothesis"]
            label = label_map[row["label"]]

            sample = UnifiedSample(
                task="qa",
                input=hypothesis,
                reference=label,
                language=self.language,
                context=premise,
                metadata={
                    "dataset": "IndicXNLI"
                },
            )

            dataset.add(sample)

        return dataset