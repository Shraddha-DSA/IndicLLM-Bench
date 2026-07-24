from __future__ import annotations

from pathlib import Path
import json

from benchmark.core.config import BenchmarkConfig
from benchmark.core.registry import Registry


class Benchmark:

    def __init__(self, config: BenchmarkConfig):

        self.config = config

    def run(self):

        print("=" * 60)
        print("IndicLLM-Bench")
        print("=" * 60)

        # -----------------------
        # Dataset
        # -----------------------

        dataset_cls = Registry.get_dataset(
            self.config.dataset
        )

        dataset_loader = dataset_cls()

        dataset = dataset_loader.run()

        print(f"Dataset : {len(dataset)} samples")

        # -----------------------
        # Task
        # -----------------------

        task_cls = Registry.get_task(
            self.config.task
        )

        task = task_cls()

        prompts, references = task.prepare(dataset)

        print(f"Prepared {len(prompts)} prompts")

        # -----------------------
        # Model
        # -----------------------

        model_cls = Registry.get_model(
            self.config.model
        )

        model = model_cls()

        predictions = []

        for prompt in prompts:

            output = model.generate(prompt)

            predictions.append(output)

        # -----------------------
        # Results
        # -----------------------

        results = []

        for prediction, reference in zip(
            predictions,
            references,
        ):

            results.append(
                {
                    "prediction": prediction,
                    "reference": reference,
                }
            )

        Path(
            self.config.output_dir
        ).mkdir(
            parents=True,
            exist_ok=True,
        )

        output_file = (
            Path(self.config.output_dir)
            / "predictions.json"
        )

        with open(
            output_file,
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                results,
                f,
                ensure_ascii=False,
                indent=4,
            )

        print(
            f"Saved predictions to {output_file}"
        )

        return results