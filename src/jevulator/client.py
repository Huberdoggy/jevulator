"""Thin wrapper over the llama-server HTTP API."""

from __future__ import annotations

import requests


class LlamaServerClient:
    def __init__(self, base_url: str, timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def apply_template(self, messages: list[dict]) -> str:
        r = requests.post(
            f"{self.base_url}/apply-template",
            json={"messages": messages},
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()["prompt"]

    def tokenize(self, text: str) -> list[int]:
        r = requests.post(
            f"{self.base_url}/tokenize",
            json={"content": text},
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()["tokens"]

    def completion(self, prompt: str, grammar: str, n_probs: int) -> dict:
        payload = {
            "prompt": prompt,
            "n_predict": 1,
            "grammar": grammar,
            "n_probs": n_probs,
            "post_sampling_probs": True,  # report probability AFTER grammar masking
            "cache_prompt": True,  # reuse via --ctx-checkpoints (--cache-reuse appears to be ignored in this build)
            "temperature": 1.0,  # identity scaling — preserves the graded shape needed for score/confidence
            "top_p": 1.0,  # explictly override default top_p,top_k,min_p from /props; safegaurd against many options + clipping low prob labels
            "top_k": 0,
            "min_p": 0.0,
        }
        r = requests.post(f"{self.base_url}/completion", json=payload, timeout=self.timeout)
        r.raise_for_status()
        return r.json()
