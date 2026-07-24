from __future__ import annotations

import logging
from pathlib import Path


def get_logger(name: str, log_dir: str = "outputs/logs") -> logging.Logger:
    """
    Create and configure a logger.
    """

    Path(log_dir).mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s - %(message)s"
    )

    file_handler = logging.FileHandler(
        Path(log_dir) / "benchmark.log",
        encoding="utf-8",
    )

    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()

    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger