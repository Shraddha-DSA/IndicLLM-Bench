from __future__ import annotations

"""
BLEU Metric using SacreBLEU.
"""

import sacrebleu

from benchmark.core import Registry

from .base_metric import BaseMetric


@Registry.register_metric("bleu")
class BLEUMetric(BaseMetric):
    """
    Corpus BLEU Score.
    """

    name = "bleu"

    def compute(
        self,
        predictions: list[str],
        references: list[str],
    ) -> dict:

        if len(predictions) != len(references):
            raise ValueError(
                "Predictions and references must have the same length."
            )

        score = sacrebleu.corpus_bleu(
            predictions,
            [references],
        )

        return {
            "bleu": round(score.score, 4)
        }