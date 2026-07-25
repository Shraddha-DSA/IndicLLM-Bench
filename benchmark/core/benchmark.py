from __future__ import annotations

from benchmark.core.config import BenchmarkConfig
from benchmark.core.experiment import Experiment
from benchmark.leaderboard import (
    Leaderboard,
    LeaderboardExporter,
)


class Benchmark:

    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self.leaderboard = Leaderboard()

    def run(self):

        print("=" * 60)
        print("IndicLLM-Bench")
        print("=" * 60)

        # Run every model on every dataset
        for model in self.config.models:

            for dataset in self.config.datasets:

                print(f"\nModel   : {model.model_id}")
                print(f"Dataset : {dataset.name}")

                # Run one experiment
                experiment = Experiment(
                    config=self.config,
                    model=model,
                    dataset=dataset,
                )

                result = experiment.run()

                experiment.save(result)

                # Add to global leaderboard
                self.leaderboard.add(
                    model=model.model_id,
                    dataset=dataset.name,
                    task=self.config.task,
                    metrics=result.metrics,
                )

        # Export combined leaderboard
        LeaderboardExporter.export_csv(
            self.leaderboard,
            self.config.output_dir,
        )

        print("\nBenchmark completed successfully.")