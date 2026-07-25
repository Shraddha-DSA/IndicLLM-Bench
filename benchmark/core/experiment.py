from __future__ import annotations

"""
Experiment Runner

Executes one benchmark experiment.
"""

from dataclasses import dataclass
from pathlib import Path
import json
from datetime import datetime

from benchmark.core import Registry
from benchmark.core.config import (
    BenchmarkConfig,
    ModelConfig,
    DatasetConfig,
)
from benchmark.reports import ReportGenerator


@dataclass(slots=True)
class ExperimentResult:
    predictions: list[str]
    references: list[str]
    metrics: dict


class Experiment:

    def __init__(
        self,
        config: BenchmarkConfig,
        model: ModelConfig,
        dataset: DatasetConfig,
    ):
        self.config = config
        self.model = model
        self.dataset = dataset

    def run(self) -> ExperimentResult:

        # -----------------------
        # Dataset
        # -----------------------

        dataset_cls = Registry.get_dataset(
            self.dataset.name
        )

        dataset_loader = dataset_cls(
            **self.dataset.params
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
            self.model.runner
        )

        model = model_cls(
            model_name=self.model.model_id,
            max_new_tokens=self.config.generation.max_new_tokens,
            temperature=self.config.generation.temperature,
            top_p=self.config.generation.top_p,
            do_sample=self.config.generation.do_sample,
            device=self.config.device,
        )

        predictions = model.batch_generate(prompts)

        # -----------------------
        # Evaluation
        # -----------------------

        evaluator_cls = Registry.get_evaluator(
            self.config.task
        )

        evaluator = evaluator_cls(
            metrics=self.config.metrics,
        )

        metrics = evaluator.evaluate(
            predictions,
            references,
        )

        return ExperimentResult(
            predictions=predictions,
            references=references,
            metrics=metrics,
        )

    def save(
        self,
        result: ExperimentResult,
    ) -> Path:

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
        # Report
        # -----------------------

        ReportGenerator.generate(
        config=self.config,
        model=self.model,
        dataset=self.dataset,
        result=result,
        output_dir=run_dir,
    )

        print(f"Results saved to {run_dir}")

        return run_dir