from __future__ import annotations

import argparse

# Import modules so Registry decorators execute
import benchmark.datasets
import benchmark.models
import benchmark.tasks
import benchmark.metrics
import benchmark.evaluators

from benchmark.core import ConfigLoader
from benchmark.core.experiment import Experiment


def parse_args():

    parser = argparse.ArgumentParser(
        prog="IndicLLM-Bench"
    )

    parser.add_argument(
        "--config",
        required=True,
        help="Path to benchmark yaml",
    )

    return parser.parse_args()


def main():

    args = parse_args()

    config = ConfigLoader.load(
        args.config
    )

    experiment = Experiment(config)

    result = experiment.run()

    experiment.save(result)

    print("\n========== RESULTS ==========\n")

    for metric, value in result.metrics.items():

        print(f"{metric}: {value}")


if __name__ == "__main__":
    main()