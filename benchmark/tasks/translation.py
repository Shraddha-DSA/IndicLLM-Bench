from benchmark.core import Registry
from benchmark.prompts import PromptBuilder

from .base_task import BaseTask


@Registry.register_task("translation")
class TranslationTask(BaseTask):

    name = "translation"

    def build_prompt(self, sample):

        return PromptBuilder.translation(
            text=sample.input,
            source_language=sample.source_language,
            target_language=sample.target_language,
        )

    def references(self, sample):

        return sample.reference