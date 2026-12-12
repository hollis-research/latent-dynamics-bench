"""Small, dependency-free LM Studio client for the Lab OS harness."""

from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from threading import RLock
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlsplit, urlunsplit

from .credits import CreditMeter


class LMStudioError(RuntimeError):
    """Base class for LM Studio integration failures."""


class LMStudioHTTPError(LMStudioError):
    def __init__(self, status: int, url: str, body: str = "") -> None:
        self.status = status
        self.url = url
        self.body = body
        super().__init__(f"LM Studio returned HTTP {status} for {url}: {body[:300]}")


class LMStudioProtocolError(LMStudioError):
    """Raised when a successful response has an invalid shape."""


class LMStudioUnavailable(LMStudioError):
    """Raised after retryable transport failures are exhausted."""


class ModelDiscoveryError(LMStudioError):
    """Raised when native and OpenAI-compatible discovery both fail."""


@dataclass(frozen=True)
class LMStudioModel:
    id: str
    display_name: str
    kind: str
    chat_capable: bool
    context_length: int | None = None
    max_context_length: int | None = None
    loaded: bool | None = None
    max_parallel: int | None = None
    quantization: str | None = None
    parameters: str | None = None
    trained_for_tool_use: bool | None = None
    source: str = "openai"
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "kind": self.kind,
            "chat_capable": self.chat_capable,
            "context_length": self.context_length,
            "max_context_length": self.max_context_length,
            "loaded": self.loaded,
            "max_parallel": self.max_parallel,
            "quantization": self.quantization,
            "parameters": self.parameters,
            "trained_for_tool_use": self.trained_for_tool_use,
            "source": self.source,
        }


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)
    # Reasoning is a subset of completions. None means the split is unavailable.
    reasoning_tokens: int | None = None

    @property
    def billable_completion_tokens(self) -> int | None:
        return self.completion_tokens

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "TokenUsage":
        prompt = payload.get("prompt_tokens")
        completion = payload.get("completion_tokens")
        total = payload.get("total_tokens")
        details = payload.get("completion_tokens_details")
        reasoning = details.get("reasoning_tokens") if isinstance(details, Mapping) else None
        for name, value in (
            ("prompt_tokens", prompt),
            ("completion_tokens", completion),
            ("total_tokens", total),
            ("completion_tokens_details.reasoning_tokens", reasoning),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise LMStudioProtocolError(
                    f"usage.{name} must be a non-negative integer"
                )
        if total is None:
            if prompt is None or completion is None:
                raise LMStudioProtocolError(
                    "usage must contain total_tokens or both component counters"
                )
            total = prompt + completion
        elif max(prompt or 0, completion or 0) > total:
            raise LMStudioProtocolError("usage component exceeds total_tokens")
        elif prompt is not None and completion is not None and prompt + completion != total:
            raise LMStudioProtocolError("usage.total_tokens disagrees with prompt_tokens + completion_tokens")
        if completion is None and prompt is not None:
            completion = total - prompt
        elif prompt is None and completion is not None:
            prompt = total - completion
        if reasoning is not None and completion is not None and reasoning > completion:
            raise LMStudioProtocolError("usage reasoning_tokens exceeds completion_tokens")
        return cls(prompt, completion, total, dict(payload), reasoning)


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments_json: str
    arguments: Mapping[str, Any] | None
    malformed_at_index: int | None = None


@dataclass(frozen=True)
class ChatResult:
    model: str
    message: Mapping[str, Any]
    content: Any
    tool_calls: tuple[ToolCall, ...]
    finish_reason: str | None
    usage: TokenUsage | None
    raw: Mapping[str, Any] = field(repr=False, compare=False)


Transport = Callable[
    [str, str, Mapping[str, Any] | None, Mapping[str, str], float],
    Mapping[str, Any],
]


def _default_transport(
    method: str,
    url: str,
    payload: Mapping[str, Any] | None,
    headers: Mapping[str, str],
    timeout: float,
) -> Mapping[str, Any]:
    body = None
    request_headers = dict(headers)
    if payload is not None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        request_headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        url, data=body, headers=request_headers, method=method
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        try:
            error_body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            error_body = ""
        raise LMStudioHTTPError(exc.code, url, error_body) from exc
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LMStudioProtocolError(f"LM Studio returned invalid JSON for {url}") from exc
    if not isinstance(decoded, dict):
        raise LMStudioProtocolError(f"LM Studio response for {url} is not an object")
    return decoded


def _is_timeout(error: BaseException) -> bool:
    """True when the request ran out of time rather than failing to connect.

    ``socket.timeout`` is an alias of ``TimeoutError`` on 3.10+, and urllib
    raises it bare on a read timeout but wrapped in ``URLError`` on a connect
    timeout, so both shapes have to be unwrapped.
    """

    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, TimeoutError):
            return True
        reason = getattr(current, "reason", None)
        if isinstance(reason, BaseException):
            current = reason
            continue
        if isinstance(reason, str) and "timed out" in reason:
            return True
        current = current.__cause__ or current.__context__
    return False


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


class TransportCeiling:
    """Convert measured, per-transport throughput floors into a request ceiling."""

    timeout: float
    generation_tokens_per_second: float
    prefill_tokens_per_second: float

    def reachable_completion_tokens(
        self, context_tokens: int | None = None
    ) -> int | None:
        """Longest response this transport can carry, or None if unmeasured.

        A per-response token ceiling the transport cannot deliver inside
        ``timeout`` is not a ceiling - it is a campaign kill, because the
        socket closes mid-generation and the caller sees an unavailable
        backend rather than a long answer.  Callers take the minimum of this
        and their declared cap so an over-long response comes back truncated
        and the campaign survives it.

        The request's clock covers prefill *and* decode, and prefill is the
        half that bites.  The first version of this sized the ceiling against
        the decode rate alone, and seed 1702 failed a second time to prove it
        wrong: prompt processing on that backend normally runs above 1,000
        tok/s but collapses to ~99 tok/s on a cold cache, so two requests
        spent 598 s and 640 s prefilling a ~62,000-token prompt and were cut
        off having decoded 2,712 and 2,272 tokens - far short of a ceiling
        computed as if the whole window were available for decoding.  The
        worst-case prefill for a full-context prompt is therefore subtracted
        before the decode budget is counted.
        """

        if self.generation_tokens_per_second <= 0:
            return None
        prefill_seconds = 0.0
        if context_tokens and self.prefill_tokens_per_second > 0:
            prefill_seconds = float(context_tokens) / self.prefill_tokens_per_second
        decode_seconds = self.timeout - prefill_seconds
        if decode_seconds <= 0:
            return 1
        return max(1, int(decode_seconds * self.generation_tokens_per_second))

    def transport_budget(self, context_tokens: int | None = None) -> dict[str, Any]:
        """The timing model behind `reachable_completion_tokens`, for the record."""

        prefill_seconds = (
            float(context_tokens) / self.prefill_tokens_per_second
            if context_tokens and self.prefill_tokens_per_second > 0
            else 0.0
        )
        return {
            "transport_timeout_seconds": self.timeout,
            "worst_case_prefill_seconds": round(prefill_seconds, 1),
            "decode_window_seconds": round(self.timeout - prefill_seconds, 1),
            "generation_tokens_per_second": self.generation_tokens_per_second or None,
            "prefill_tokens_per_second": self.prefill_tokens_per_second or None,
        }


class LMStudioClient(TransportCeiling):
    """Discover models and call the OpenAI-compatible chat endpoint.

    Discovery prefers LM Studio's native ``/api/v1/models`` metadata, which
    identifies embeddings, configured context lengths, and server parallelism.
    It falls back through the legacy native endpoint to ``/v1/models``.
    """

    RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})

    def __init__(
        self,
        base_url: str = "http://localhost:1234/v1",
        *,
        api_key: str = "lm-studio",
        timeout: float = 120.0,
        discovery_timeout: float = 5.0,
        max_retries: int = 3,
        timeout_retries: int = 1,
        backoff_seconds: float = 0.5,
        fallback_context_length: int = 60_000,
        generation_tokens_per_second: float = 0.0,
        prefill_tokens_per_second: float = 0.0,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if timeout <= 0 or discovery_timeout <= 0:
            raise ValueError("timeouts must be positive")
        if max_retries < 0 or backoff_seconds < 0:
            raise ValueError("retry settings cannot be negative")
        if timeout_retries < 0:
            raise ValueError("timeout_retries cannot be negative")
        if generation_tokens_per_second < 0:
            raise ValueError("generation_tokens_per_second cannot be negative")
        if prefill_tokens_per_second < 0:
            raise ValueError("prefill_tokens_per_second cannot be negative")
        if fallback_context_length <= 0:
            raise ValueError("fallback_context_length must be positive")
        parsed = urlsplit(base_url.rstrip("/"))
        if not parsed.scheme or not parsed.netloc:
            raise ValueError("base_url must be an absolute HTTP URL")
        path = parsed.path.rstrip("/")
        if path.endswith("/v1"):
            root_path = path[:-3]
            openai_path = path
        else:
            root_path = path
            openai_path = path + "/v1"
        self.server_root = urlunsplit(
            (parsed.scheme, parsed.netloc, root_path.rstrip("/"), "", "")
        ).rstrip("/")
        self.base_url = urlunsplit(
            (parsed.scheme, parsed.netloc, openai_path, "", "")
        ).rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.discovery_timeout = discovery_timeout
        self.max_retries = max_retries
        self.timeout_retries = timeout_retries
        self.backoff_seconds = backoff_seconds
        self.fallback_context_length = fallback_context_length
        self.generation_tokens_per_second = generation_tokens_per_second
        self.prefill_tokens_per_second = prefill_tokens_per_second
        self._transport = transport or _default_transport
        self._sleep = sleep
        self._models: tuple[LMStudioModel, ...] | None = None
        self._lock = RLock()

    @property
    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    def _request_json(
        self,
        method: str,
        url: str,
        payload: Mapping[str, Any] | None = None,
        *,
        timeout: float | None = None,
        retries: int | None = None,
    ) -> Mapping[str, Any]:
        attempts = self.max_retries if retries is None else retries
        request_timeout = self.timeout if timeout is None else timeout
        last_error: BaseException | None = None
        # A read timeout is not a transient fault on a single-tenant local
        # server: nothing came back because the model is still generating, and
        # replaying the identical prompt mostly buys the identical runaway.
        # Seed 1702 spent four attempts x 900 s = one hour re-entering the same
        # reasoning loop before the campaign died, so timeouts get their own,
        # much shorter budget than connection faults and retryable 5xx.
        timeout_attempts = min(attempts, self.timeout_retries)
        timeouts_seen = 0
        used = 0
        for attempt in range(attempts + 1):
            try:
                return self._transport(
                    method, url, payload, self._headers, request_timeout
                )
            except LMStudioHTTPError as exc:
                if exc.status not in self.RETRYABLE_STATUS:
                    raise
                last_error = exc
            except (
                urllib.error.URLError,
                TimeoutError,
                socket.timeout,
                ConnectionError,
                OSError,
            ) as exc:
                if _is_timeout(exc):
                    timeouts_seen += 1
                    if timeouts_seen > timeout_attempts:
                        used = attempt + 1
                        last_error = exc
                        break
                last_error = exc
            used = attempt + 1
            if attempt < attempts:
                self._sleep(self.backoff_seconds * (2**attempt))
        raise LMStudioUnavailable(
            f"LM Studio request failed after {used} attempts: {last_error}"
        ) from last_error

    @staticmethod
    def _native_v1_models(payload: Mapping[str, Any]) -> tuple[LMStudioModel, ...]:
        raw_models = payload.get("models")
        if not isinstance(raw_models, list):
            raise LMStudioProtocolError("native model response has no models array")
        models: list[LMStudioModel] = []
        for raw in raw_models:
            if not isinstance(raw, dict):
                continue
            model_id = raw.get("key") or raw.get("id")
            if not isinstance(model_id, str) or not model_id:
                continue
            raw_kind = str(raw.get("type") or "unknown").lower()
            chat_capable = raw_kind in {"llm", "vlm", "chat"}
            kind = "embedding" if raw_kind in {"embedding", "embeddings"} else (
                "chat" if chat_capable else "unknown"
            )
            instances = raw.get("loaded_instances")
            instances = instances if isinstance(instances, list) else []
            contexts: list[int] = []
            parallels: list[int] = []
            for instance in instances:
                if not isinstance(instance, dict):
                    continue
                config = instance.get("config")
                if not isinstance(config, dict):
                    continue
                context = _positive_int(config.get("context_length"))
                parallel = _positive_int(config.get("parallel"))
                if context is not None:
                    contexts.append(context)
                if parallel is not None:
                    parallels.append(parallel)
            quantization = raw.get("quantization")
            if isinstance(quantization, dict):
                quantization_name = quantization.get("name")
            else:
                quantization_name = quantization
            capabilities = raw.get("capabilities")
            trained_for_tool_use = None
            if isinstance(capabilities, dict) and isinstance(
                capabilities.get("trained_for_tool_use"), bool
            ):
                trained_for_tool_use = capabilities["trained_for_tool_use"]
            models.append(
                LMStudioModel(
                    id=model_id,
                    display_name=str(raw.get("display_name") or model_id),
                    kind=kind,
                    chat_capable=chat_capable,
                    context_length=max(contexts, default=None),
                    max_context_length=_positive_int(raw.get("max_context_length")),
                    loaded=bool(instances),
                    max_parallel=max(parallels, default=None),
                    quantization=(
                        str(quantization_name) if quantization_name is not None else None
                    ),
                    parameters=(
                        str(raw["params_string"])
                        if raw.get("params_string") is not None
                        else None
                    ),
                    trained_for_tool_use=trained_for_tool_use,
                    source="native-v1",
                    raw=dict(raw),
                )
            )
        return tuple(models)

    @staticmethod
    def _native_v0_models(payload: Mapping[str, Any]) -> tuple[LMStudioModel, ...]:
        raw_models = payload.get("data")
        if not isinstance(raw_models, list):
            raise LMStudioProtocolError("native v0 response has no data array")
        models: list[LMStudioModel] = []
        for raw in raw_models:
            if not isinstance(raw, dict) or not isinstance(raw.get("id"), str):
                continue
            raw_kind = str(raw.get("type") or "unknown").lower()
            embedding = raw_kind in {"embedding", "embeddings"}
            chat_capable = not embedding and raw_kind in {"llm", "vlm", "chat"}
            models.append(
                LMStudioModel(
                    id=raw["id"],
                    display_name=str(raw.get("display_name") or raw["id"]),
                    kind="embedding" if embedding else ("chat" if chat_capable else "unknown"),
                    chat_capable=chat_capable,
                    context_length=_positive_int(raw.get("context_length")),
                    max_context_length=_positive_int(raw.get("max_context_length")),
                    loaded=(str(raw.get("state", "")).lower() == "loaded"),
                    max_parallel=_positive_int(raw.get("parallel")),
                    quantization=(
                        str(raw["quantization"])
                        if raw.get("quantization") is not None
                        else None
                    ),
                    source="native-v0",
                    raw=dict(raw),
                )
            )
        return tuple(models)

    @staticmethod
    def _openai_models(payload: Mapping[str, Any]) -> tuple[LMStudioModel, ...]:
        raw_models = payload.get("data")
        if not isinstance(raw_models, list):
            raise LMStudioProtocolError("OpenAI model response has no data array")
        models: list[LMStudioModel] = []
        for raw in raw_models:
            if not isinstance(raw, dict) or not isinstance(raw.get("id"), str):
                continue
            declared = str(raw.get("type") or raw.get("kind") or "").lower()
            embedding = declared in {"embedding", "embeddings"}
            # The OpenAI list schema has no capability field. In LM Studio this
            # endpoint primarily enumerates loaded inference models, so unknown
            # entries are optimistically classified as chat-capable. Native
            # metadata, when available, always takes precedence.
            chat_capable = not embedding
            models.append(
                LMStudioModel(
                    id=raw["id"],
                    display_name=str(raw.get("display_name") or raw["id"]),
                    kind="embedding" if embedding else "chat",
                    chat_capable=chat_capable,
                    context_length=(
                        _positive_int(raw.get("context_length"))
                        or _positive_int(raw.get("max_model_len"))
                    ),
                    max_context_length=_positive_int(raw.get("max_context_length")),
                    loaded=True,
                    max_parallel=_positive_int(raw.get("parallel")),
                    source="openai-fallback",
                    raw=dict(raw),
                )
            )
        return tuple(models)

    def discover_models(self, *, refresh: bool = False) -> tuple[LMStudioModel, ...]:
        with self._lock:
            if self._models is not None and not refresh:
                return self._models
            errors: list[str] = []
            endpoints = (
                (
                    f"{self.server_root}/api/v1/models",
                    self._native_v1_models,
                    "native-v1",
                ),
                (
                    f"{self.server_root}/api/v0/models",
                    self._native_v0_models,
                    "native-v0",
                ),
                (f"{self.base_url}/models", self._openai_models, "openai"),
            )
            for url, parser, label in endpoints:
                try:
                    response = self._request_json(
                        "GET",
                        url,
                        timeout=self.discovery_timeout,
                        retries=0,
                    )
                    models = parser(response)
                except LMStudioError as exc:
                    errors.append(f"{label}: {exc}")
                    continue
                self._models = models
                return models
            raise ModelDiscoveryError("; ".join(errors))

    def first_chat_model(
        self, models: Sequence[LMStudioModel] | None = None
    ) -> LMStudioModel:
        candidates = models if models is not None else self.discover_models()
        for model in candidates:
            if model.chat_capable:
                return model
        raise ModelDiscoveryError("LM Studio reported no chat-capable models")

    def context_length(self, model_id: str) -> int:
        for model in self.discover_models():
            if model.id == model_id:
                return (
                    model.context_length
                    or model.max_context_length
                    or self.fallback_context_length
                )
            # Native inventory uses the library key at the top level, while
            # chat calls may address a custom loaded-instance identifier.
            instances = model.raw.get("loaded_instances")
            if isinstance(instances, list):
                for instance in instances:
                    if not isinstance(instance, dict) or instance.get("id") != model_id:
                        continue
                    instance_config = instance.get("config")
                    if isinstance(instance_config, dict):
                        context = _positive_int(instance_config.get("context_length"))
                        if context is not None:
                            return context
                    return model.context_length or self.fallback_context_length
        return self.fallback_context_length

    get_context_length = context_length

    @staticmethod
    def _parse_tool_calls(message: Mapping[str, Any]) -> tuple[ToolCall, ...]:
        raw_calls = message.get("tool_calls")
        if not isinstance(raw_calls, list):
            return ()
        calls: list[ToolCall] = []
        for index, raw in enumerate(raw_calls):
            if not isinstance(raw, dict):
                continue
            function = raw.get("function")
            if not isinstance(function, dict) or not isinstance(function.get("name"), str):
                continue
            raw_arguments = function.get("arguments", "{}")
            if isinstance(raw_arguments, str):
                arguments_json = raw_arguments
            else:
                arguments_json = json.dumps(raw_arguments, separators=(",", ":"))
            parsed_arguments: Mapping[str, Any] | None = None
            malformed_at_index = None
            try:
                decoded = json.loads(arguments_json)
                if isinstance(decoded, dict):
                    parsed_arguments = decoded
            except json.JSONDecodeError:
                malformed_at_index = index
            calls.append(
                ToolCall(
                    id=str(raw.get("id") or ""),
                    name=function["name"],
                    arguments_json=arguments_json,
                    arguments=parsed_arguments,
                    malformed_at_index=malformed_at_index,
                )
            )
        return tuple(calls)

    count_backend = "lmstudio"

    def count_rendered_prompt(self, payload: dict[str, Any]) -> int:
        from organon.prompt_count import count_rendered_prompt
        return count_rendered_prompt(payload, backend=self.count_backend, base_url=self.base_url)

    def chat(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        extra: Mapping[str, Any] | None = None,
        timeout: float | None = None,
        require_usage: bool = True,
        credit_meter: CreditMeter | None = None,
        agent_id: str | None = None,
    ) -> ChatResult:
        if not model or not messages:
            raise ValueError("model and at least one message are required")
        # Validate metering prerequisites before inference. A malformed caller
        # must not consume local-model tokens that can never reach the ledger.
        if credit_meter is not None and (
            not isinstance(agent_id, str) or not agent_id
        ):
            raise ValueError("agent_id is required when metering chat usage")
        if credit_meter is not None and credit_meter.exhausted:
            raise ValueError("cannot request metered inference with zero credits")
        payload: dict[str, Any] = {
            "model": model,
            "messages": [dict(message) for message in messages],
        }
        if tools is not None:
            payload["tools"] = [dict(tool) for tool in tools]
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if temperature is not None:
            payload["temperature"] = temperature
        if seed is not None:
            payload["seed"] = seed
        if extra:
            overlap = set(payload).intersection(extra)
            if overlap:
                raise ValueError(f"extra cannot override fields: {sorted(overlap)}")
            payload.update(extra)

        response = self._request_json(
            "POST",
            f"{self.base_url}/chat/completions",
            payload,
            timeout=timeout,
        )
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise LMStudioProtocolError("chat response has no first choice")
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict):
            raise LMStudioProtocolError("chat response choice has no message")
        raw_usage = response.get("usage")
        usage = TokenUsage.from_payload(raw_usage) if isinstance(raw_usage, dict) else None
        if (require_usage or credit_meter is not None) and (
            usage is None or usage.completion_tokens is None
        ):
            raise LMStudioProtocolError("chat response omitted required completion usage counters")
        if credit_meter is not None:
            assert usage is not None
            assert agent_id is not None
            credit_meter.charge_tokens(
                agent_id=agent_id,
                total_tokens=usage.total_tokens,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                reasoning_tokens=usage.reasoning_tokens,
            )
        response_model = response.get("model")
        return ChatResult(
            model=str(response_model or model),
            message=dict(message),
            content=message.get("content"),
            tool_calls=self._parse_tool_calls(message),
            finish_reason=(
                str(choice["finish_reason"])
                if choice.get("finish_reason") is not None
                else None
            ),
            usage=usage,
            raw=dict(response),
        )
