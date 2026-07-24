from benchmark.core import Registry
from benchmark.prompts import PromptBuilder

from .base_task import BaseTask


@Registry.register_task("summarization")
class SummarizationTask(BaseTask):

    name = "summarization"

    def build_prompt(self, sample):

        return PromptBuilder.summarization(
            sample.input
        )

    def references(self, sample):

        return sample.reference