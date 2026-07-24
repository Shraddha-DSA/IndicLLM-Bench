from __future__ import annotations

from .templates import (
    TRANSLATION_TEMPLATE,
    SUMMARIZATION_TEMPLATE,
    QA_TEMPLATE,
    REASONING_TEMPLATE,
    CHAT_TEMPLATE,
)


class PromptBuilder:

    @staticmethod
    def translation(
        text: str,
        source_language: str,
        target_language: str,
    ) -> str:

        return TRANSLATION_TEMPLATE.format(
            input=text,
            source_language=source_language,
            target_language=target_language,
        )

    @staticmethod
    def summarization(text: str) -> str:

        return SUMMARIZATION_TEMPLATE.format(
            input=text
        )

    @staticmethod
    def question_answer(
        question: str,
        context: str,
    ) -> str:

        return QA_TEMPLATE.format(
            input=question,
            context=context,
        )

    @staticmethod
    def reasoning(question: str):

        return REASONING_TEMPLATE.format(
            input=question
        )

    @staticmethod
    def chat(
        system_prompt: str,
        user_prompt: str,
    ):

        return CHAT_TEMPLATE.format(
            system=system_prompt,
            user=user_prompt,
        )