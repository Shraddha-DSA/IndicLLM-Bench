# ============================================================
# File: benchmark/runners/huggingface_runner.py
# ============================================================

from __future__ import annotations

import time
import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from .base_runner import BaseRunner


class HuggingFaceRunner(BaseRunner):
    """
    Generic Hugging Face Runner.

    Supports:
        - Llama
        - Gemma
        - Qwen
        - Mistral
        - DeepSeek
        - Any AutoModelForCausalLM model
    """

    def __init__(
        self,
        model_name: str,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        do_sample: bool = False,
        device: str = "auto",
        torch_dtype: torch.dtype = torch.float16,
    ) -> None:

        super().__init__(
            model_name=model_name,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
            device=device,
        )

        self.torch_dtype = torch_dtype

        self.tokenizer = None
        self.model = None

        self.load_model()

    def load_model(self) -> None:
        """
        Load tokenizer and model.
        """

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=self.torch_dtype,
            device_map=self.device,
            trust_remote_code=True,
        )

        self.model.eval()

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
    ) -> str:
        """
        Generate output for a single prompt.
        """

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
        )

        inputs = {
            k: v.to(self.model.device)
            for k, v in inputs.items()
        }

        output = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            do_sample=self.do_sample,
            pad_token_id=self.tokenizer.eos_token_id,
        )

        generated_tokens = output[0][inputs["input_ids"].shape[1]:]

        response = self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
        )

        return response.strip()

    @torch.no_grad()
    def batch_generate(
        self,
        prompts: list[str],
    ) -> list[str]:
        """
        Batched inference.
        """

        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )

        inputs = {
            k: v.to(self.model.device)
            for k, v in inputs.items()
        }

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            do_sample=self.do_sample,
            pad_token_id=self.tokenizer.eos_token_id,
        )

        responses = []

        for i, output in enumerate(outputs):

            generated = output[
                inputs["input_ids"][i].shape[0]:
            ]

            text = self.tokenizer.decode(
                generated,
                skip_special_tokens=True,
            )

            responses.append(text.strip())

        return responses

    def benchmark_latency(
        self,
        prompt: str,
    ) -> tuple[str, float]:
        """
        Returns
        -------
        response, latency(seconds)
        """

        start = time.perf_counter()

        response = self.generate(prompt)

        end = time.perf_counter()

        latency = end - start

        return response, latency