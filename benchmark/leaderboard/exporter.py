from __future__ import annotations

"""
Leaderboard Exporter
"""

from pathlib import Path

import pandas as pd

from .leaderboard import Leaderboard


class LeaderboardExporter:

    @staticmethod
    def export_csv(
        leaderboard: Leaderboard,
        output_dir: str,
    ):

        Path(output_dir).mkdir(
            parents=True,
            exist_ok=True,
        )

        df = pd.DataFrame(
            leaderboard.to_list()
        )

        df.to_csv(
            Path(output_dir) / "leaderboard.csv",
            index=False,
        )

        return df