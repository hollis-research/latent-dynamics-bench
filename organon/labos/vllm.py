"""vLLM chat transport with exact Qwen scratchpad accounting."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Mapping

from .lmstudio import LMStudioClient, LMStudioProtocolError, TokenUsage


class VLLMClient(LMStudioClient):
    """Recover the usage counter that vLLM 0.27.1 omits from chat responses.

    The Qwen template opens or closes the scratchpad in the final assistant
    prefix. Generated tokens through the closing delimiter belong to reasoning.
    Every generated token is charged, including tool syntax and EOS.
    """

    count_backend = "vllm"

    def count_rendered_prompt(self, payload: dict[str, Any]) -> int:
        from organon.prompt_count import rendered_token_ids_count

        raw = self._request_json(
            "POST", f"{self.base_url}/chat/completions/render", {**payload, "max_tokens": 1},
        )
        return rendered_token_ids_count(raw)

    @lru_cache(maxsize=16)
    def _reasoning_markers(self, model: str) -> tuple[int, int, int]:
        ids = []
        for marker in ("<|im_start|>", "<think>", "</think>"):
            result = super()._request_json(
                "POST",
                f"{self.server_root}/tokenize",
                {"model": model, "prompt": marker, "add_special_tokens": False},
            )
            tokens = result.get("tokens")
            if not isinstance(tokens, list) or len(tokens) != 1 or type(tokens[0]) is not int:
                raise LMStudioProtocolError(f"vLLM tokenizer has no unique token for {marker!r}")
            ids.append(tokens[0])
        if len(set(ids)) != 3:
            raise LMStudioProtocolError("vLLM reasoning delimiters are ambiguous")
        return ids[0], ids[1], ids[2]

    def _request_json(
        self, method: str, url: str, payload: Mapping[str, Any] | None = None,
        *, timeout: float | None = None, retries: int | None = None,
    ) -> Mapping[str, Any]:
        if payload is None or method != "POST" or url != f"{self.base_url}/chat/completions":
            return super()._request_json(method, url, payload, timeout=timeout, retries=retries)
        raw = dict(
            super()._request_json(
                method, url, {**payload, "return_token_ids": True}, timeout=timeout, retries=retries,
            )
        )
        prompt = raw.pop("prompt_token_ids", None)
        choices = raw.get("choices")
        usage = raw.get("usage")
        if not isinstance(usage, dict) or not isinstance(choices, list) or len(choices) != 1:
            raise LMStudioProtocolError("vLLM token accounting requires usage and one chat choice")
        choice = dict(choices[0])
        emitted = choice.pop("token_ids", None)
        raw["choices"] = [choice]
        details = usage.get("completion_tokens_details") or {}
        if not isinstance(details, dict):
            raise LMStudioProtocolError("vLLM completion token details are invalid")
        counters = TokenUsage.from_payload(usage)
        total = counters.completion_tokens
        if counters.reasoning_tokens is not None:
            return raw
        if emitted is not None and (not isinstance(emitted, list) or len(emitted) != total):
            raise LMStudioProtocolError("vLLM emitted token IDs disagree with completion count")
        if emitted is None or prompt is None:
            return raw  # Completion cost is exact, but the reasoning split is unavailable.
        if not isinstance(prompt, list):
            raise LMStudioProtocolError("vLLM prompt token IDs are invalid")
        turn_start, opening, closing = self._reasoning_markers(str(payload["model"]))
        # Earlier turns can contain scratchpad markers or quote them in data.
        # Inspect only the actual assistant-generation suffix of the template.
        boundary = next(
            (token for token in reversed(prompt) if token in (turn_start, opening, closing)),
            None,
        )
        if boundary not in (opening, closing):
            raise LMStudioProtocolError("vLLM assistant prefix has no Qwen reasoning boundary")
        hidden = 0
        if boundary == opening:
            hidden = emitted.index(closing) + 1 if closing in emitted else total
            message = choice.get("message") or {}
            if closing not in emitted and (message.get("content") or message.get("tool_calls")):
                raise LMStudioProtocolError("vLLM returned visible output inside an unclosed scratchpad")
        raw["usage"] = {
            **usage,
            "completion_tokens_details": {**details, "reasoning_tokens": hidden},
        }
        return raw
