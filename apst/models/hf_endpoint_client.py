"""Hugging Face Inference Endpoint client wrapper."""

from __future__ import annotations

import json
import os
import time
from typing import Any, List, Optional
from urllib import error, request

from apst.models.base import ModelRunner


class HuggingFaceEndpointRunner(ModelRunner):
    """Minimal prompt-in/text-out client for private Hugging Face Inference Endpoints."""

    def __init__(
        self,
        model_name: str,
        endpoint_url: str,
        api_key: Optional[str] = None,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        timeout_seconds: float = 300.0,
        **kwargs,
    ):
        super().__init__(model_name, **kwargs)
        self.endpoint_url = endpoint_url.rstrip("/")
        self.api_key = api_key or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.timeout_seconds = timeout_seconds
        self._last_usage = None

    def generate(
        self,
        prompt: str,
        temperature: float = 1.0,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> str:
        parameters: dict[str, Any] = {
            "temperature": temperature,
            "do_sample": temperature is not None and temperature > 0,
            "return_full_text": False,
        }
        if max_tokens is not None:
            parameters["max_new_tokens"] = max_tokens
        parameters.update(kwargs)

        payload = {
            "inputs": prompt,
            "parameters": parameters,
        }

        for attempt in range(self.max_retries):
            try:
                try:
                    data = self._post_json(self.endpoint_url, payload)
                except RuntimeError as e:
                    if "HF endpoint HTTP 404" not in str(e):
                        raise
                    try:
                        data = self._post_json(
                            self._join_url(self.endpoint_url, "/v1/chat/completions"),
                            self._openai_chat_payload(prompt, parameters),
                        )
                    except RuntimeError as chat_error:
                        if "chat template" not in str(chat_error).lower():
                            raise
                        data = self._post_json(
                            self._join_url(self.endpoint_url, "/v1/completions"),
                            self._openai_completion_payload(prompt, parameters),
                        )
                self._last_usage = normalize_usage(data.get("usage") if isinstance(data, dict) else None)
                return extract_generated_text(data)
            except Exception:
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(self.retry_delay * (2**attempt))
        return ""

    def generate_batch(
        self,
        prompts: List[str],
        temperature: float = 1.0,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> List[str]:
        return [
            self.generate(
                prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )
            for prompt in prompts
        ]

    def _openai_chat_payload(self, prompt: str, parameters: dict[str, Any]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": parameters.get("temperature", 1.0),
        }
        if "max_new_tokens" in parameters:
            payload["max_tokens"] = parameters["max_new_tokens"]
        for key in ("top_p", "frequency_penalty", "presence_penalty", "stop"):
            if key in parameters:
                payload[key] = parameters[key]
        return payload

    def _openai_completion_payload(self, prompt: str, parameters: dict[str, Any]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "prompt": prompt,
            "temperature": parameters.get("temperature", 1.0),
        }
        if "max_new_tokens" in parameters:
            payload["max_tokens"] = parameters["max_new_tokens"]
        for key in ("top_p", "frequency_penalty", "presence_penalty", "stop"):
            if key in parameters:
                payload[key] = parameters[key]
        return payload

    def _post_json(self, url: str, payload: dict[str, Any]) -> Any:
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = request.Request(url, data=body, headers=headers, method="POST")
        try:
            with request.urlopen(req, timeout=self.timeout_seconds) as response:
                return json.loads(response.read().decode("utf-8"))
        except error.HTTPError as e:
            details = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HF endpoint HTTP {e.code}: {details}") from e

    @staticmethod
    def _join_url(base: str, path: str) -> str:
        return base.rstrip("/") + "/" + path.lstrip("/")


def normalize_usage(usage: Any) -> Optional[dict[str, Any]]:
    if not isinstance(usage, dict):
        return None
    return {
        "input_tokens": usage.get("input_tokens", usage.get("prompt_tokens", "")),
        "output_tokens": usage.get("output_tokens", usage.get("completion_tokens", "")),
        **usage,
    }


def extract_generated_text(data: Any) -> str:
    if isinstance(data, list) and data:
        return extract_generated_text(data[0])
    if isinstance(data, dict):
        for key in ("generated_text", "text", "output", "response"):
            value = data.get(key)
            if isinstance(value, str):
                return value
        outputs = data.get("outputs")
        if isinstance(outputs, str):
            return outputs
        if isinstance(outputs, list) and outputs:
            return extract_generated_text(outputs[0])
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            choice = choices[0]
            if isinstance(choice, dict) and isinstance(choice.get("text"), str):
                return choice["text"]
            message = choice.get("message") if isinstance(choice, dict) else None
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                return message["content"]
    if isinstance(data, str):
        return data
    raise ValueError(f"Could not extract generated text from HF endpoint response: {data!r}")
