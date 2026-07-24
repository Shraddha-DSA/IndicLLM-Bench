from benchmark.core import Registry
from benchmark.prompts import PromptBuilder

from .base_task import BaseTask


@Registry.register_task("qa")
class QuestionAnsweringTask(BaseTask):

    name = "qa"

    def build_prompt(self, sample):

        return PromptBuilder.question_answer(
            question=sample.input,
            context=sample.context,
        )

    def references(self, sample):

        return sample.reference