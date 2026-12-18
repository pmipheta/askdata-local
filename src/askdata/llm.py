"""Local OpenAI-compatible LLM client and JSON extraction helpers."""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

import httpx

_FENCE_RE = re.compile(r"\x60{3}(?:json)?\s*(.*?)\x60{3}", re.DOTALL | re.IGNORECASE)


class LLMError(RuntimeError):
    """The local model gateway could not produce a usable answer."""


class ChatClient(Protocol):
    def complete(self, messages: list[dict[str, str]], *, max_tokens: int = 800, temperature: float = 0.0) -> str: ...


class GatewayLLMClient:
    """Calls the local LLM Inference Gateway's OpenAI-compatible chat endpoint."""

    def __init__(self, base_url: str, model: str, timeout_s: float = 180.0, *, bypass_cache: bool = False):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.extra_headers = {"x-gateway-no-cache": "true"} if bypass_cache else {}

    def complete(self, messages: list[dict[str, str]], *, max_tokens: int = 800, temperature: float = 0.0) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                response = client.post(f"{self.base_url}/chat/completions", json=payload, headers=self.extra_headers)
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPError as exc:
            raise LLMError(f"Could not reach the local model gateway at {self.base_url}. Is it running? ({exc})") from exc
        except ValueError as exc:
            raise LLMError(f"The local gateway returned invalid JSON: {exc}") from exc
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("The local gateway response did not contain a chat message.") from exc
        if isinstance(content, list):
            content = "\n".join(str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in content)
        if not isinstance(content, str) or not content.strip():
            raise LLMError("The local model returned an empty message.")
        return content


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first JSON object from a model reply, tolerating fences or prose."""
    if not isinstance(text, str) or not text.strip():
        raise LLMError("The model returned an empty reply.")
    candidates = [text.strip()]
    fenced = _FENCE_RE.search(text)
    if fenced:
        candidates.insert(0, fenced.group(1).strip())
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise LLMError("The model did not return a valid JSON object.")
