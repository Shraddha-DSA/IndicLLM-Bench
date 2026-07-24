from __future__ import annotations

import json

from benchmark.core import Registry

from .base_loader import BaseDatasetLoader
from .unified_dataset import UnifiedDataset, UnifiedSample


@Registry.register_dataset("local_translation")
class LocalTranslationLoader(BaseDatasetLoader):

    def __init__(
        self,
        path: str = "data/sample_translation.json",
    ):
        super().__init__(
            dataset_name="local_translation"
        )
        self.path = path

    def load_raw(self):

        with open(self.path, encoding="utf-8") as f:
            return json.load(f)

    def preprocess(self):

        raw = self.load_raw()

        dataset = UnifiedDataset()

        for row in raw:

            dataset.add(
                UnifiedSample(
                    task=row["task"],
                    input=row["input"],
                    reference=row["reference"],
                    language="hi",
                    source_language=row["source_language"],
                    target_language=row["target_language"],
                    metadata={
                        "id": row["id"]
                    },
                )
            )

        return dataset