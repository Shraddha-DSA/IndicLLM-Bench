from __future__ import annotations

"""
Prompt templates for IndicLLM-Bench.
"""

from enum import Enum


class PromptType(str, Enum):
    ZERO_SHOT = "zero_shot"
    FEW_SHOT = "few_shot"
    CHAT = "chat"
    INSTRUCTION = "instruction"


TRANSLATION_TEMPLATE = """
You are a professional translator.

Translate the following text from {source_language} to {target_language}.

Text:
{input}

Translation:
""".strip()


SUMMARIZATION_TEMPLATE = """
Summarize the following passage.

Text:
{input}

Summary:
""".strip()


QA_TEMPLATE = """
Answer the question based on the context.

Context:
{context}

Question:
{input}

Answer:
""".strip()


REASONING_TEMPLATE = """
Solve the following problem.

Question:
{input}

Answer:
""".strip()


FEW_SHOT_PREFIX = """
Below are examples.

{examples}

Now solve the following.

""".strip()


CHAT_TEMPLATE = """
### System
{system}

### User
{user}

### Assistant
""".strip()