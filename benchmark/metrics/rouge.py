from __future__ import annotations

from rouge_score import rouge_scorer

from benchmark.core import Registry
from .base_metric import BaseMetric


@Registry.register_metric("rouge")
class ROUGEMetric(BaseMetric):
    """
    ROUGE-1, ROUGE-2, ROUGE-L
    """

    name = "rouge"

    def compute(
        self,
        predictions: list[str],
        references: list[str],
    ) -> dict:

        scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"],
            use_stemmer=True,
        )

        rouge1 = 0.0
        rouge2 = 0.0
        rougeL = 0.0

        n = len(predictions)

        for prediction, reference in zip(
            predictions,
            references,
        ):

            scores = scorer.score(
                reference,
                prediction,
            )

            rouge1 += scores["rouge1"].fmeasure
            rouge2 += scores["rouge2"].fmeasure
            rougeL += scores["rougeL"].fmeasure

        return {
            "rouge1": round(rouge1 / n, 4),
            "rouge2": round(rouge2 / n, 4),
            "rougeL": round(rougeL / n, 4),
        }