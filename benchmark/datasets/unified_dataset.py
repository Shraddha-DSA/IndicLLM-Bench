# ============================================================
# File: benchmark/datasets/unified_dataset.py
# ============================================================

"""
Unified dataset schema used across IndicLLM-Bench.

Every dataset (FLORES, IndicQA, WikiLingua, etc.)
will first be converted into this common format.

This ensures that every evaluator, runner and metric
can work with a single schema regardless of the
original dataset structure.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Optional
import json
import uuid


@dataclass(slots=True)
class UnifiedSample:
    """
    Represents one benchmark sample.
    """

    task: str
    input: str
    reference: str

    language: str

    source_language: Optional[str] = None
    target_language: Optional[str] = None

    context: Optional[str] = None

    metadata: Dict[str, Any] = field(default_factory=dict)

    sample_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert dataclass to dictionary.
        """
        return asdict(self)

    def to_json(self) -> str:
        """
        Convert sample to JSON string.
        """
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            indent=4
        )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UnifiedSample":
        """
        Create UnifiedSample from dictionary.
        """
        return cls(**data)

    @classmethod
    def from_json(cls, json_string: str) -> "UnifiedSample":
        """
        Create UnifiedSample from JSON string.
        """
        return cls.from_dict(json.loads(json_string))


class UnifiedDataset:
    """
    Stores a collection of UnifiedSample objects.

    Supports iteration, indexing,
    exporting and loading.
    """

    def __init__(self) -> None:
        self.samples: list[UnifiedSample] = []

    def add(self, sample: UnifiedSample) -> None:
        """
        Add sample to dataset.
        """
        self.samples.append(sample)

    def extend(self, samples: list[UnifiedSample]) -> None:
        """
        Add multiple samples.
        """
        self.samples.extend(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> UnifiedSample:
        return self.samples[index]

    def __iter__(self):
        return iter(self.samples)

    def to_list(self):
        """
        Convert all samples to list of dicts.
        """
        return [
            sample.to_dict()
            for sample in self.samples
        ]

    def save_json(self, path: str) -> None:
        """
        Save dataset to JSON.
        """

        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                self.to_list(),
                f,
                ensure_ascii=False,
                indent=4
            )

    @classmethod
    def load_json(cls, path: str) -> "UnifiedDataset":
        """
        Load dataset from JSON.
        """

        dataset = cls()

        with open(path, encoding="utf-8") as f:
            records = json.load(f)

        for record in records:
            dataset.add(
                UnifiedSample.from_dict(record)
            )

        return dataset

    def summary(self) -> dict:
        """
        Dataset statistics.
        """

        tasks = {}
        languages = {}

        for sample in self.samples:

            tasks[sample.task] = (
                tasks.get(sample.task, 0) + 1
            )

            languages[sample.language] = (
                languages.get(sample.language, 0) + 1
            )

        return {
            "total_samples": len(self),
            "tasks": tasks,
            "languages": languages,
        }


if __name__ == "__main__":

    sample = UnifiedSample(
        task="translation",
        input="भारत की राजधानी क्या है?",
        reference="What is the capital of India?",
        language="hi",
        source_language="hin",
        target_language="eng",
        metadata={
            "dataset": "FLORES-200"
        }
    )

    dataset = UnifiedDataset()

    dataset.add(sample)

    print(dataset.summary())

    dataset.save_json("sample.json")