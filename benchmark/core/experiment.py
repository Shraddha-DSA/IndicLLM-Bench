from __future__ import annotations

"""
Experiment Runner

Executes one benchmark experiment.

Pipeline
--------
Dataset
    ↓
Task
    ↓
Model
    ↓
Predictions
    ↓
Metrics
"""

from dataclasses import dataclass
from pathlib import Path
import json
from datetime import datetime

from benchmark.core import Registry
from benchmark.core.config import BenchmarkConfig
from benchmark.leaderboard import (
    Leaderboard,
    LeaderboardExporter,
)


@dataclass(slots=True)
class ExperimentResult:
    """
    Stores experiment outputs.
    """

    predictions: list[str]
    references: list[str]
    metrics: dict


class Experiment:

    def __init__(self, config: BenchmarkConfig):
        self.config = config

    def run(self) -> ExperimentResult:

        # -----------------------
        # Dataset
        # -----------------------

        dataset_cls = Registry.get_dataset(
            self.config.dataset.name
        )

        dataset_loader = dataset_cls(
            **self.config.dataset.params
        )

        dataset = dataset_loader.run()

        # -----------------------
        # Task
        # -----------------------

        task_cls = Registry.get_task(
            self.config.task
        )

        task = task_cls()

        prompts, references = task.prepare(dataset)

        # -----------------------
        # Model
        # -----------------------

        model_cls = Registry.get_model(
            self.config.model.runner
        )

        model = model_cls(
            model_name=self.config.model.model_id,
            max_new_tokens=self.config.generation.max_new_tokens,
            temperature=self.config.generation.temperature,
            top_p=self.config.generation.top_p,
            do_sample=self.config.generation.do_sample,
            device=self.config.device,
        )

        predictions = model.batch_generate(
            prompts
        )

        # -----------------------
        # Metrics
        # -----------------------

        metrics = {}

        for metric_name in self.config.metrics:

            metric_cls = Registry.get_metric(
                metric_name
            )

            metric = metric_cls()

            result = metric.compute(
                predictions,
                references,
            )

            metrics.update(result)

        return ExperimentResult(
            predictions=predictions,
            references=references,
            metrics=metrics,
        )

    def save(
        self,
        result: ExperimentResult,
    ):

        # -----------------------
        # Create output directory
        # -----------------------

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        run_dir = (
            Path(self.config.output_dir)
            / f"run_{timestamp}"
        )

        run_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # -----------------------
        # Save predictions
        # -----------------------

        with open(
            run_dir / "predictions.json",
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                result.predictions,
                f,
                indent=4,
                ensure_ascii=False,
            )

        # -----------------------
        # Save metrics
        # -----------------------

        with open(
            run_dir / "metrics.json",
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                result.metrics,
                f,
                indent=4,
            )

        # -----------------------
        # Generate leaderboard
        # -----------------------

        leaderboard = Leaderboard()

        leaderboard.add(
            model=self.config.model.model_id,
            dataset=self.config.dataset.name,
            task=self.config.task,
            metrics=result.metrics,
        )

        LeaderboardExporter.export_csv(
            leaderboard,
            run_dir,
        )

        print(
            f"Results saved to {run_dir}"
        )