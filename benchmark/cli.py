from __future__ import annotations

import argparse

from benchmark.core.config import ConfigLoader
from benchmark.core.benchmark import Benchmark


def main():

    parser = argparse.ArgumentParser(
        description="IndicLLM-Bench"
    )

    parser.add_argument(
        "--config",
        required=True,
        help="Path to benchmark config",
    )

    args = parser.parse_args()

    config = ConfigLoader.load(args.config)

    benchmark = Benchmark(config)

    benchmark.run()


if __name__ == "__main__":
    main()