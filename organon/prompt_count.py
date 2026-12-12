"""Count model input from the same wire messages, tool schema and serving template.

LM Studio exposes applyPromptTemplate and countTokens on its SDK websocket. An
ordinary OpenAI-compatible URL alone does not imply this protocol is supported.
Hosted reference encodings must be qualified against the pinned provider.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from .qwen_next_prompt_count import MODEL as QWEN_NEXT


class PromptCountUnavailable(RuntimeError):
    """The specified backend cannot supply a qualified rendered prompt count."""


INKLING = "thinkingmachines/inkling-2-mini"
FLASH41 = "deepseek/deepseek-v4.1-flash"
QWEN_HOSTED = "qwen/qwen3.8-27b"
NEON = "google/gemini-4-neon"
SOL = "openai/gpt-6.2-sol"
SOL_PIN = "openai"
SOL_RECEIPT_METHOD = "openai-receipt-anchored-v1"
SOL_BYTES_PER_TOKEN = 4
SONNET = "anthropic/claude-sonnet-5.5"
SONNET_RECEIPT_METHOD = "anthropic-receipt-anchored-v1"
QWEN_PRIORITY_RECEIPT_METHOD = "qwen-priority-receipt-anchored-v1"
QWEN_PRIORITY_RECEIPT_MARGIN = 64
NEON_PIN = "google-ai-studio/flex"
NEON_PHYSICAL_WINDOW = 1_048_576
NEON_BYTES_PER_TEN_TOKENS = 29
NEON_COUNT_METHOD = "ceil(rendered_prompt_utf8_bytes * 10 / 29)"


def neon_prompt_bytes(payload: Mapping) -> int:
    """Count the canonical wire prompt, including signed assistant and tool replies."""
    fields = {key: payload[key] for key in ("messages", "tools", "tool_choice") if key in payload}
    return len(json.dumps(fields, sort_keys=True, ensure_ascii=False, allow_nan=False,
                          separators=(",", ":")).encode("utf-8"))


def neon_prompt_estimate(payload: Mapping) -> int:
    return (neon_prompt_bytes(payload) * 10 + NEON_BYTES_PER_TEN_TOKENS - 1) // NEON_BYTES_PER_TEN_TOKENS


def _strip_sol_encrypted_reasoning(messages: list[Mapping]) -> list[dict]:
    """Strip opaque encrypted reasoning ciphertexts already counted via settled receipts."""
    cleaned: list[dict] = []
    for msg in messages:
        entry = dict(msg)
        details = entry.get("reasoning_details")
        if isinstance(details, list):
            kept = [
                detail for detail in details
                if not (isinstance(detail, Mapping) and detail.get("type") == "reasoning.encrypted")
            ]
            if kept:
                entry["reasoning_details"] = kept
            else:
                entry.pop("reasoning_details", None)
        cleaned.append(entry)
    return cleaned


def sol_prompt_bytes(payload: Mapping) -> int:
    """Count canonical wire prompt bytes excluding opaque encrypted reasoning blobs."""
    fields = {key: payload[key] for key in ("messages", "tools", "tool_choice") if key in payload}
    if "messages" in fields and isinstance(fields["messages"], list):
        fields["messages"] = _strip_sol_encrypted_reasoning(fields["messages"])
    return len(json.dumps(fields, sort_keys=True, ensure_ascii=False, allow_nan=False,
                          separators=(",", ":")).encode("utf-8"))


def sol_prompt_estimate(payload: Mapping) -> int:
    """Conservative baseline estimate paired with ReceiptAnchoredCounter for GPT-6.2 Sol."""
    return max(1, (sol_prompt_bytes(payload) + SOL_BYTES_PER_TOKEN - 1) // SOL_BYTES_PER_TOKEN)


def neon_output_cap(requested: int, headroom: int, *, handoff: bool) -> int:
    # An estimate triggers compaction. It cannot establish a physical overflow.
    if headroom <= 0 or handoff:
        return requested
    return min(requested, headroom)


def neon_native_window(estimate, prompt, completion, working_window) -> dict:
    valid = type(prompt) is int and prompt >= 0 and type(completion) is int and completion >= 0
    return {
        "prompt_count_method": NEON_COUNT_METHOD,
        "estimated_prompt_tokens": estimate,
        "estimate_minus_native_prompt_tokens": estimate - prompt if valid and estimate is not None else None,
        "native_working_output_headroom": working_window - prompt if valid else None,
        "native_physical_output_headroom": NEON_PHYSICAL_WINDOW - prompt if valid else None,
        "native_window_status": ("missing_usage" if not valid else
                                 "exceeded" if prompt + completion > NEON_PHYSICAL_WINDOW else "within"),
    }


_FLASH41_PIN = "deepinfra/fp8"
_FLASH41_TOKENIZER_SHA256 = (
    "81f64d1248a68ce3663e07ab3ee48b851e5df0e32d27cb98e4c9a268151e8d99"
)


def rendered_token_ids_count(raw: Mapping) -> int:
    """Read the native IDs from vLLM's chat/completions/render response."""
    ids = raw.get("token_ids")
    if (
        not isinstance(ids, list)
        or not ids
        or any(type(token) is not int or token < 0 for token in ids)
    ):
        raise PromptCountUnavailable("vLLM did not return rendered prompt token IDs")
    return len(ids)


def _inkling_history(messages: list[dict]) -> dict:
    """Map text-only OpenAI messages into the loaded model's SDK history."""
    history = []
    for message in messages:
        role = message["role"]
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise PromptCountUnavailable(
                "The Inkling benchmark counter requires text messages"
            )
        parts = []
        if role == "tool":
            parts.append(
                {
                    "type": "toolCallResult",
                    "toolCallId": message["tool_call_id"],
                    "content": content,
                    "name": message.get("name"),
                }
            )
            if parts[0]["name"] is None:
                del parts[0]["name"]
        elif role in {"user", "system", "assistant"}:
            # The OpenAI adapter synthesizes the configured reasoning delimiters
            # before handing history to the native template. For a final
            # assistant prefill its renderer appends this text directly.
            reasoning = message.get("reasoning_content") or message.get("reasoning")
            if role == "assistant" and reasoning:
                parts.append(
                    {
                        "type": "text",
                        "text": f"<|content_thinking|>{reasoning}<|end_message|>",
                    }
                )
            if content or role != "assistant":
                parts.append({"type": "text", "text": content or ""})
            for call in message.get("tool_calls") or ():
                fn = call["function"]
                args = fn["arguments"]
                if isinstance(args, str):
                    args = json.loads(args)
                if not isinstance(args, dict):
                    raise PromptCountUnavailable(
                        "A replayed tool call requires an argument object"
                    )
                parts.append(
                    {
                        "type": "toolCallRequest",
                        "toolCallRequest": {
                            "type": "function",
                            "id": call["id"],
                            "name": fn["name"],
                            "arguments": args,
                        },
                    }
                )
        else:
            raise PromptCountUnavailable(f"Unsupported Inkling message role {role!r}")
        history.append({"role": role, "content": parts})
    return {"messages": history}


def _rpc(socket, call_id: int, endpoint: str, parameter: dict) -> dict:
    socket.send(
        json.dumps(
            {
                "type": "rpcCall",
                "callId": call_id,
                "endpoint": endpoint,
                "parameter": parameter,
            },
            allow_nan=False,
        )
    )
    reply = json.loads(socket.recv(timeout=30))
    if reply.get("type") != "rpcResult" or reply.get("callId") != call_id:
        raise PromptCountUnavailable(
            f"LM Studio did not return a result for {endpoint}"
        )
    return reply["result"]


def _inkling_count(payload: dict, base_url: str) -> int:
    from websockets.sync.client import connect

    url = urlsplit(base_url)
    if url.scheme not in {"http", "https"} or url.path.rstrip("/") not in {"", "/v1"}:
        raise PromptCountUnavailable(
            "Expected the LM Studio HTTP origin or its /v1 endpoint"
        )
    if payload.get("tool_choice") not in (None, "auto", "none"):
        raise PromptCountUnavailable("Unverified Inkling tool choice")
    if payload.get("reasoning_effort") not in (None, "none", "high"):
        raise PromptCountUnavailable("Unverified Inkling reasoning setting")
    specifier = {"type": "query", "query": {"identifier": payload["model"]}}
    definitions = (
        [] if payload.get("tool_choice") == "none" else payload.get("tools", [])
    )
    scheme = "wss" if url.scheme == "https" else "ws"
    # The high-level Python SDK's 64 KiB inbound websocket limit disconnects
    # during full-context template rendering. The two RPCs use its wire format.
    with connect(
        f"{scheme}://{url.netloc}/llm",
        open_timeout=10,
        close_timeout=2,
        max_size=None,
        proxy=None,
    ) as socket:
        socket.send(
            json.dumps(
                {
                    "authVersion": 1,
                    "clientIdentifier": str(uuid4()),
                    "clientPasskey": str(uuid4()),
                }
            )
        )
        if json.loads(socket.recv(timeout=10)).get("success") is not True:
            raise PromptCountUnavailable("LM Studio rejected the SDK session")
        rendered = _rpc(
            socket,
            1,
            "applyPromptTemplate",
            {
                "specifier": specifier,
                "history": _inkling_history(payload["messages"]),
                "predictionConfigStack": {"layers": []},
                "opts": {"toolDefinitions": definitions},
            },
        )
        result = _rpc(
            socket,
            2,
            "countTokens",
            {
                "specifier": specifier,
                "inputString": rendered["formatted"],
            },
        )
        count = result["tokenCount"]
        if type(count) is not int or count < 0:
            raise PromptCountUnavailable("LM Studio returned an invalid token count")
        return count


@lru_cache(maxsize=2)
def _flash41_tokenizer_json(tokenizer_path: str) -> str:
    # Official MIT-licensed tokenizer from deepseek-ai/deepseek-recipe,
    # revision 935817c66f5d6e64838f419692545f06787e485f, static/tokenizers/v41.
    data = Path(tokenizer_path).read_bytes()
    if hashlib.sha256(data).hexdigest() != _FLASH41_TOKENIZER_SHA256:
        raise PromptCountUnavailable("DeepSeek V4.1 tokenizer checksum does not match")
    return data.decode()


@lru_cache(maxsize=2)
def _flash41_encoding(tokenizer_path: str):
    import deepseek_recipe as ds

    return ds.DeepseekV41Encoding().with_tokenizer(
        ds.Tokenizer.from_str(_flash41_tokenizer_json(tokenizer_path))
    )


@lru_cache(maxsize=2)
def _flash41_plain_tokenizer(tokenizer_path: str):
    import deepseek_recipe as ds

    data = json.loads(_flash41_tokenizer_json(tokenizer_path))
    data["added_tokens"] = []
    return ds.Tokenizer.from_str(json.dumps(data, ensure_ascii=False))


_FLASH41_BOS = "<｜begin▁of▁sentence｜>"


def _assistant_bos_delta(rendered, tokenizer_path: str) -> int:
    # The pinned route recognizes a literal BOS in assistant reasoning and
    # compute expressions. The creator treats it as ordinary text. Its
    # structural ranges distinguish actual field delimiters from quoted text.
    delta = 0
    in_compute = False
    ranges = rendered.special_ranges
    for (start, end), (next_start, next_end) in zip(ranges, ranges[1:]):
        delimiter = rendered.prompt[start:end]
        span = rendered.prompt[end:next_start]
        if delimiter == "｜DSML｜":
            if span.startswith(' invoke name="'):
                in_compute = span.startswith(' invoke name="compute">')
            eligible = in_compute and span.startswith(' parameter name="expression" string="true">')
        else:
            in_compute = False
            eligible = delimiter == "<think>" and rendered.prompt[next_start:next_end] == "</think>"
        if eligible and _FLASH41_BOS in span:
            plain = _flash41_plain_tokenizer(tokenizer_path)
            parts = span.split(_FLASH41_BOS)
            # Boundaries matter: whitespace and punctuation can otherwise merge
            # with the marker, producing different deltas in different contexts.
            provider_count = sum(len(plain.encode(part)) for part in parts) + len(parts) - 1
            delta += provider_count - len(plain.encode(span))
    return delta


def _router_schema_numbers(value):
    # OpenRouter parses and reserializes JSON before forwarding it. Integral
    # numbers in schemas reach the upstream model as 1, even for input 1.0.
    # Historical function arguments have a separate, upstream parse below.
    if isinstance(value, dict):
        return {k: _router_schema_numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_router_schema_numbers(v) for v in value]
    if type(value) is int and value == 2**63 - 1:
        # V1 configure_experiment.episode_seed.maximum is 2**63 - 1; Node.js
        # JSON.parse -> JSON.stringify rounds it to 9223372036854776000 (same
        # DeepSeek V4.1 Flash token length as 2**63 - 1).
        return 9223372036854776000
    if type(value) in {int, float} and abs(value) > 2**53 - 1:
        raise PromptCountUnavailable("Unverified out-of-range number in tool schema")
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _deepinfra_number(text: str) -> int | float:
    """Parse a JSON numeric lexeme as serde_json 1.0.154 without float_roundtrip."""
    negative = text.startswith("-")
    mantissa, _, exponent_text = text.removeprefix("-").lower().partition("e")
    integer, point, fraction = mantissa.partition(".")
    if not point and not exponent_text and len(integer) <= 20:
        value = int(text)
        if -(2**63) <= value < 2**64:
            return -0.0 if text == "-0" else value

    # serde_json accumulates a u64 before converting to binary64. Dropped
    # integer digits shift the decimal point; dropped fractional digits do not.
    significand = 0
    exponent = 0
    for index, digit in enumerate(integer):
        extended = significand * 10 + int(digit)
        if extended >= 2**64:
            exponent = len(integer) - index
            break
        significand = extended
    for digit in fraction:
        extended = significand * 10 + int(digit)
        if extended >= 2**64:
            break
        significand = extended
        exponent -= 1

    if exponent_text:
        magnitude = exponent_text.lstrip("+-").lstrip("0") or "0"
        if len(magnitude) > 10 or int(magnitude) > 2**31 - 1:
            if significand and not exponent_text.startswith("-"):
                raise PromptCountUnavailable("Out-of-range hosted tool argument")
            return -0.0 if negative else 0.0
        exponent += (-1 if exponent_text.startswith("-") else 1) * int(magnitude)

    value = float(significand)
    while value and exponent < -308:
        value /= 1e308
        exponent += 308
    if value:
        if exponent > 308:
            raise PromptCountUnavailable("Out-of-range hosted tool argument")
        # Rust's POW10 is a table of correctly rounded binary64 literals.
        power = float(f"1e{abs(exponent)}")
        value = value * power if exponent >= 0 else value / power
        if not math.isfinite(value):
            raise PromptCountUnavailable("Out-of-range hosted tool argument")
    return -value if negative else value


def _deepinfra_arguments(arguments: str) -> str:
    """Normalize the numeric values of parsed argument objects for counting only."""
    # Other JSON roots and malformed objects are rendered as literal text.
    if not arguments.lstrip().startswith("{"):
        return arguments
    changed = False
    duplicates = False

    def object_values(pairs):
        nonlocal duplicates
        result = dict(pairs)
        duplicates |= len(result) != len(pairs)
        return result

    def number(text):
        nonlocal changed
        value = _deepinfra_number(text)
        if isinstance(value, float) and value != float(text):
            changed = True
        return value

    def reject_constant(text):
        raise ValueError(text)

    try:
        parsed = json.loads(
            arguments,
            parse_float=number,
            parse_int=number,
            parse_constant=reject_constant,
            object_pairs_hook=object_values,
        )
    except ValueError:
        return arguments
    except RecursionError as exc:
        raise PromptCountUnavailable(
            "Unverified nesting in hosted tool arguments"
        ) from exc
    if not changed:
        return arguments
    if duplicates:
        raise PromptCountUnavailable(
            "Unverified duplicate keys in hosted tool arguments"
        )

    # Above serde_json's default nesting limit the renderer may use the raw
    # argument string, so reserializing it would count different literal text.
    pending = [(parsed, 1)]
    while pending:
        container, depth = pending.pop()
        if depth >= 128:
            raise PromptCountUnavailable(
                "Unverified nesting depth in hosted tool arguments"
            )
        children = container.values() if isinstance(container, dict) else container
        pending.extend(
            (item, depth + 1) for item in children if isinstance(item, (dict, list))
        )
    rendered = json.dumps(parsed, ensure_ascii=False, allow_nan=False)
    try:
        rendered.encode("utf-8")
    except UnicodeEncodeError:
        return arguments  # Unpaired surrogates also select the literal fallback.
    return rendered


def _deepinfra_tool_call(call: dict) -> dict:
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict) or not isinstance(function.get("arguments"), str):
        raise PromptCountUnavailable("Unverified hosted historical function call")
    arguments = _deepinfra_arguments(function["arguments"])
    return {**call, "function": {**function, "arguments": arguments}}


def flash41_reference_count(payload: dict) -> int:
    """Count the creator-format candidate for offline provider qualification."""
    if payload.get("model") != FLASH41:
        raise PromptCountUnavailable(
            "The reference encoder is specific to DeepSeek V4.1 Flash"
        )
    try:
        import deepseek_recipe as ds
    except ImportError as exc:
        raise PromptCountUnavailable(
            "Install the hosted-count extra on standard CPython"
        ) from exc
    location = os.getenv("ORGANON_FLASH41_TOKENIZER")
    if not location:
        location = str(Path.home() / ".cache/organon/prompt-count/v41/tokenizer.json")
    try:
        encoding = _flash41_encoding(location)
    except OSError as exc:
        raise PromptCountUnavailable(
            f"DeepSeek tokenizer is unavailable at {location}"
        ) from exc

    if payload.get("tool_choice") not in (None, "auto", "none"):
        raise PromptCountUnavailable("Unverified hosted tool choice")
    allowed_fields = {
        "model",
        "messages",
        "tools",
        "tool_choice",
        "provider",
        "reasoning",
        "reasoning_effort",
        "temperature",
        "max_tokens",
        "max_completion_tokens",
        "top_p",
        "seed",
    }
    if set(payload) - allowed_fields:
        raise PromptCountUnavailable(
            "Unverified request fields for the hosted prompt renderer"
        )
    reasoning = payload.get("reasoning", {})
    if not isinstance(reasoning, dict) or set(reasoning) - {"effort"}:
        raise PromptCountUnavailable("Unverified hosted reasoning settings")
    effort = reasoning.get("effort", payload.get("reasoning_effort"))
    if effort not in (None, "low"):
        raise PromptCountUnavailable("Unverified hosted reasoning effort")
    request = {k: payload[k] for k in ("model", "tools", "tool_choice") if k in payload}
    if "tools" in request:
        request["tools"] = _router_schema_numbers(request["tools"])
    if effort is not None:
        request["reasoning_effort"] = effort
    provider = payload.get("provider") or {}
    deepinfra = (
        provider.get("only") == [_FLASH41_PIN]
        and provider.get("allow_fallbacks") is False
    )
    messages = []
    may_have_assistant_bos = False
    for msg in payload["messages"]:
        if msg.get("content") is not None and not isinstance(msg["content"], str):
            raise PromptCountUnavailable(
                "The hosted benchmark counter requires text messages"
            )
        message = dict(msg)
        if message.get("role") == "assistant":
            if message.get("reasoning"):
                message.setdefault("reasoning_content", message["reasoning"])
            if deepinfra and _FLASH41_BOS in (message.get("reasoning_content") or ""):
                may_have_assistant_bos = True
            if deepinfra and message.get("tool_calls"):
                message["tool_calls"] = [
                    _deepinfra_tool_call(call) for call in message["tool_calls"]
                ]
                for call in message["tool_calls"]:
                    fn = call["function"]
                    if fn.get("name") == "compute" and (
                        _FLASH41_BOS in fn["arguments"] or "\\u" in fn["arguments"]
                    ):
                        may_have_assistant_bos = True
        messages.append(message)
    request["messages"] = messages
    options = ds.ConversionOptions().with_model_alias(
        FLASH41, ds.ModelVersion.DeepseekV41Flash
    )
    conversation = ds.ChatCompletionRequest(request).convert(options).conversation
    count = len(encoding.encode(conversation))
    if may_have_assistant_bos:
        count += _assistant_bos_delta(encoding.render_conversation(conversation), location)
    return count


def _check_flash41_pin(payload: dict) -> None:
    provider = payload.get("provider") or {}
    if (
        payload.get("model") != FLASH41
        or provider.get("only") != [_FLASH41_PIN]
        or provider.get("allow_fallbacks") is not False
    ):
        raise PromptCountUnavailable(
            "Flash 4.1 count requires the qualified DeepInfra FP8 pin"
        )


@lru_cache(maxsize=4)
def _qualify_flash41(
    path: str, modified_ns: int, size: int, tokenizer_path: str | None
) -> None:
    """Replay full requests against their completions and provider generation records."""
    rows = json.loads(Path(path).read_bytes())
    covered = set()
    for row in rows:
        payload, raw = row["request"], row["response"]
        _check_flash41_pin(payload)
        if (
            raw.get("model") not in (FLASH41, FLASH41 + "-20260910")
            or raw.get("provider") != "DeepInfra"
            or not raw.get("id")
        ):
            raise PromptCountUnavailable(
                "The archived completion does not identify the Flash 4.1 pin"
            )
        generation = row["generation"]
        if (
            generation.get("model") != FLASH41 + "-20260910"
            or generation.get("id") != raw["id"]
            or generation.get("provider_name") != "DeepInfra"
            or generation.get("response_cache_source_id")
        ):
            raise PromptCountUnavailable(
                "The generation record does not identify an upstream Sep-10 completion"
            )
        observed = raw.get("usage", {}).get("prompt_tokens")
        if generation.get("native_tokens_prompt") != observed:
            raise PromptCountUnavailable(
                "Generation and completion disagree on the native count"
            )
        measured = flash41_reference_count(payload)
        if type(observed) is not int or measured != observed:
            raise PromptCountUnavailable(
                f"Flash 4.1 count disagrees with upstream: {measured} vs {observed}"
            )
        if payload.get("tools") and payload.get("tool_choice") == "auto":
            if any(msg["role"] == "tool" for msg in payload["messages"]):
                covered.add("tool-result")
            else:
                covered.add("work")
        if (
            payload.get("tools")
            and payload.get("tool_choice") == "none"
            and payload.get("reasoning", {}).get("effort") == "low"
        ):
            covered.add("handoff")
        if not payload.get("tools"):
            covered.add("no-tools")
    if covered != {"work", "tool-result", "handoff", "no-tools"}:
        raise PromptCountUnavailable(
            "Flash 4.1 receipts must cover work, tool results, handoff and no-tools requests"
        )


def _qualified_flash41_count(payload: dict) -> int:
    _check_flash41_pin(payload)
    receipt = os.getenv("ORGANON_FLASH41_COUNT_RECEIPTS")
    if not receipt:
        raise PromptCountUnavailable(
            "Set ORGANON_FLASH41_COUNT_RECEIPTS to the pinned qualification receipts"
        )
    try:
        path = Path(receipt).resolve()
        stat = path.stat()
        _qualify_flash41(
            str(path),
            stat.st_mtime_ns,
            stat.st_size,
            os.getenv("ORGANON_FLASH41_TOKENIZER"),
        )
        return flash41_reference_count(payload)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise PromptCountUnavailable(
            f"Flash 4.1 count qualification failed: {exc}"
        ) from exc


def count_rendered_prompt(payload: dict, *, backend: str, base_url: str = "") -> int:
    """Return a route-qualified prompt count or declared Neon estimate."""
    if backend == "lmstudio" and payload["model"] == INKLING:
        from websockets.exceptions import WebSocketException

        try:
            return _inkling_count(payload, base_url)
        except (OSError, ValueError, KeyError, WebSocketException) as exc:
            raise PromptCountUnavailable(f"LM Studio count failed: {exc}") from exc
    if backend == "openrouter" and payload["model"] == NEON:
        provider = payload.get("provider") or {}
        if (base_url.rstrip("/") != "https://openrouter.ai/api/v1"
                or provider.get("only") != [NEON_PIN]
                or provider.get("allow_fallbacks") is not False
                or provider.get("require_parameters") is not True
                or payload.get("reasoning") != {"effort": "high"}
                or payload.get("service_tier", "flex") != "flex"
                or any(key in payload for key in ("temperature", "top_p", "top_k", "seed"))):
            raise PromptCountUnavailable("Neon prompt estimate requires the qualified Flex/high native-sampler route")
        return neon_prompt_estimate(payload)
    if backend == "openrouter" and payload["model"] == SOL:
        provider = payload.get("provider") or {}
        if (base_url.rstrip("/") != "https://openrouter.ai/api/v1"
                or provider.get("only") != [SOL_PIN]
                or provider.get("allow_fallbacks") is not False
                or provider.get("require_parameters") is not True
                or payload.get("reasoning") != {"effort": "medium"}
                or payload.get("service_tier") is not None
                or any(key in payload for key in ("temperature", "top_p", "top_k", "seed"))):
            raise PromptCountUnavailable("Sol prompt estimate requires the qualified OpenAI standard/medium route")
        return sol_prompt_estimate(payload)
    if backend == "openrouter" and payload["model"] == FLASH41:
        if base_url and base_url.rstrip("/") != "https://openrouter.ai/api/v1":
            raise PromptCountUnavailable(
                "The Flash 4.1 count is qualified for the OpenRouter production route"
            )
        return _qualified_flash41_count(payload)
    if backend == "openrouter" and payload["model"] in (QWEN_HOSTED, QWEN_NEXT):
        if payload["model"] == QWEN_NEXT:
            from .qwen_next_prompt_count import PIN, count_prompt
        else:
            from .qwen_prompt_count import PIN, count_prompt

        provider = payload.get("provider") or {}
        priority = (payload["model"] == QWEN_NEXT
                    and provider.get("only") == ["deepinfra/fp8/priority"]
                    and payload.get("service_tier", "priority") == "priority")
        if (base_url.rstrip("/") != "https://openrouter.ai/api/v1"
                or (provider.get("only") != [PIN] and not priority)
                or provider.get("allow_fallbacks") is not False or provider.get("require_parameters") is not True):
            raise PromptCountUnavailable("Qwen counter requires the qualified hosted route")
        return count_prompt(payload)
    raise PromptCountUnavailable(
        f"No qualified prompt count for {backend} {payload['model']}"
    )
