from __future__ import annotations

"""
Leaderboard Builder
"""

from dataclasses import dataclass, asdict


@dataclass(slots=True)
class LeaderboardEntry:
    model: str
    dataset: str
    task: str
    metrics: dict


class Leaderboard:

    def __init__(self):

        self.entries: list[LeaderboardEntry] = []

    def add(
        self,
        model: str,
        dataset: str,
        task: str,
        metrics: dict,
    ):

        self.entries.append(
            LeaderboardEntry(
                model=model,
                dataset=dataset,
                task=task,
                metrics=metrics,
            )
        )

    def to_list(self):

        rows = []

        for entry in self.entries:

            row = {
                "model": entry.model,
                "dataset": entry.dataset,
                "task": entry.task,
            }

            row.update(entry.metrics)

            rows.append(row)

        return rows