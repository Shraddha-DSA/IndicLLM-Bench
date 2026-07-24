from __future__ import annotations

"""
FLORES-200 Dataset Loader

Downloads FLORES-200 from Hugging Face and converts it
into IndicLLM-Bench's UnifiedDataset format.
"""

from datasets import load_dataset

from .base_loader import BaseDatasetLoader
from .unified_dataset import UnifiedDataset, UnifiedSample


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
        Download FLORES-200 dataset.
        """

        dataset = load_dataset(
            self.dataset_name,
            split=self.split,
            cache_dir=self.cache_dir,
        )

        return dataset

    def preprocess(self) -> UnifiedDataset:
        """
        Convert FLORES records to UnifiedDataset.
        """

        raw_dataset = self.load_raw()

        unified_dataset = UnifiedDataset()

        for row in raw_dataset:

            source_text = row.get(self.source_language)
            target_text = row.get(self.target_language)

            if source_text is None or target_text is None:
                continue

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

            unified_dataset.add(sample)

        return unified_dataset


if __name__ == "__main__":

    loader = FloresLoader(
        source_language="eng_Latn",
        target_language="hin_Deva",
    )

    dataset = loader.run(
        output_path="data/processed/flores_en_hi.json"
    )

    print("=" * 50)
    print(f"Total Samples : {len(dataset)}")
    print(dataset.summary())
    print("=" * 50)