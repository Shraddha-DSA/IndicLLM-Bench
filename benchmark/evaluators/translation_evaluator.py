from __future__ import annotations

import sacrebleu

from benchmark.core import Registry

from .base_evaluator import BaseEvaluator


@Registry.register_evaluator("translation")
class TranslationEvaluator(BaseEvaluator):
    """
    Translation evaluator using SacreBLEU.

    More metrics (chrF, COMET, BERTScore) will be added later.
    """

    def evaluate(
        self,
        predictions: list[str],
        references: list[str],
    ) -> dict:

        bleu = sacrebleu.corpus_bleu(
            predictions,
            [references],
        )

        return {
            "bleu": round(bleu.score, 4),
        }