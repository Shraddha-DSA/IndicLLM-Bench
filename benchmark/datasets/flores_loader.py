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