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
    ) -> pd.DataFrame:

        Path(output_dir).mkdir(
            parents=True,
            exist_ok=True,
        )

        df = pd.DataFrame(
            leaderboard.to_list()
        )

        if df.empty:
            return df

        # Rank using the first available metric
        metric_cols = [
            col for col in df.columns
            if col not in {"model", "dataset", "task"}
        ]

        if metric_cols:
            primary_metric = metric_cols[0]

            df = df.sort_values(
                by=primary_metric,
                ascending=False,
            ).reset_index(drop=True)

            df.insert(
                0,
                "rank",
                range(1, len(df) + 1),
            )

        df.to_csv(
            Path(output_dir) / "leaderboard.csv",
            index=False,
        )

        return df