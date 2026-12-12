"""Native Gemini text/function counting; unsupported wire shapes fail closed."""
from __future__ import annotations

import base64
import binascii
from collections.abc import Collection
import json
import os
from pathlib import Path
import urllib.request

MODEL = "gemini-4-neon"
DEFAULT_ENDPOINT_SLUG = "google/gemini-4-neon-20261118|google-ai-studio"


def _allowed_slugs(allowed_endpoint_slugs: Collection[str] | None) -> set[str]:
    if allowed_endpoint_slugs is None:
        return {DEFAULT_ENDPOINT_SLUG}
    if isinstance(allowed_endpoint_slugs, str):
        slug = allowed_endpoint_slugs.strip()
        return {slug} if slug else set()
    return {str(slug) for slug in allowed_endpoint_slugs if isinstance(slug, str) and slug.strip()}


def _normalize_model(model: str) -> str:
    if not isinstance(model, str):
        raise ValueError("model must be a non-empty string")
    bare = model.strip().removeprefix("models/").strip()
    if not bare:
        raise ValueError("model must be a non-empty string")
    return bare


def native_signature(
    detail,
    *,
    allowed_endpoint_slugs: Collection[str] | None = None,
):
    """Unwrap only the observed routing envelope for the native count API.

    The inference payload retains the complete opaque OpenRouter value. The
    signed bytes are neither decoded as text nor modified. Unknown envelopes
    fail closed instead of guessing how to translate them.
    """
    data = detail["data"]
    if "." not in data:
        return data
    allowed = _allowed_slugs(allowed_endpoint_slugs)
    try:
        signature, metadata = data.split(".")
        routing = json.loads(base64.b64decode(metadata, validate=True))
        if (detail.get("format") not in (None, "google-gemini-v1")
                or set(routing) != {"endpoint_slug"}
                or not allowed
                or routing["endpoint_slug"] not in allowed
                or not base64.b64decode(signature, validate=True)):
            raise ValueError("unknown routing envelope")
    except (ValueError, TypeError, binascii.Error) as exc:
        raise ValueError("unqualified Neon signature routing envelope") from exc
    return signature


def native_payload(
    wire,
    *,
    model: str = MODEL,
    allowed_endpoint_slugs: Collection[str] | None = None,
):
    bare_model = _normalize_model(model)
    request = {"model": f"models/{bare_model}", "contents": []}
    systems = []
    names = {}
    for message in wire["messages"]:
        role = message["role"]
        content = message.get("content")
        if content is None:
            parts = []
        elif isinstance(content, str):
            parts = [{"text": content}] if content else []
        elif isinstance(content, list) and all(b.get("type") == "text" for b in content):
            parts = [{"text": b["text"]} for b in content]
        else:
            raise ValueError("native Neon counter supports text and function tools only")
        if role == "system":
            systems.extend(parts)
            continue
        if role not in {"assistant", "user", "tool"}:
            raise ValueError("unsupported Neon message role")
        calls = message.get("tool_calls", [])
        signatures = {}
        for detail in message.get("reasoning_details", []):
            if detail.get("type") == "reasoning.text":
                # Gemini's visible thought text is a thought part, not user-visible content.
                part = {"text": detail.get("text", ""), "thought": True}
                if detail.get("signature"):
                    part["thoughtSignature"] = detail["signature"]
                parts.insert(0, part)
            elif detail.get("type") == "reasoning.encrypted" and detail.get("data") and detail.get("id"):
                signatures[detail["id"]] = native_signature(
                    detail, allowed_endpoint_slugs=allowed_endpoint_slugs
                )
            else:
                raise ValueError("unqualified Neon reasoning replay shape")
        for call in calls:
            function = call["function"]
            names[call["id"]] = function["name"]
            part = {"functionCall": {"id": call["id"], "name": function["name"],
                                     "args": json.loads(function["arguments"])}}
            if call["id"] in signatures:
                part["thoughtSignature"] = signatures.pop(call["id"])
            parts.append(part)
        if signatures:
            raise ValueError("Neon thought signature lacks a matching function call")
        if role == "tool":
            name = names.get(message.get("tool_call_id")) or message.get("name")
            if not name:
                raise ValueError("Neon function response lacks a matching function name")
            try:
                response = json.loads(content)
            except (TypeError, ValueError):
                response = {"output": content}
            if not isinstance(response, dict):
                response = {"output": response}
            function_response = {"name": name, "response": response}
            if message.get("tool_call_id"):
                function_response["id"] = message["tool_call_id"]
            parts = [{"functionResponse": function_response}]
        native_role = "model" if role == "assistant" else "user"
        if request["contents"] and request["contents"][-1]["role"] == native_role:
            request["contents"][-1]["parts"].extend(parts)
        else:
            request["contents"].append({"role": native_role, "parts": parts})
    if systems:
        request["systemInstruction"] = {"parts": systems}
    if wire.get("tools"):
        declarations = []
        for tool in wire["tools"]:
            if tool.get("type") != "function":
                raise ValueError("native Neon counter admits client function tools only")
            function = tool["function"]
            declarations.append({"name": function["name"], "description": function.get("description", ""),
                                 "parametersJsonSchema": function["parameters"]})
        request["tools"] = [{"functionDeclarations": declarations}]
    return {"generateContentRequest": request}


def count_rendered_prompt(
    wire,
    *,
    api_key=None,
    request=None,
    model: str = MODEL,
    allowed_endpoint_slugs: Collection[str] | None = None,
):
    bare_model = _normalize_model(model)
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        path = Path(__file__).resolve().parents[1] / ".env"
        if path.exists() and not path.stat().st_mode & 0o077:
            key = next((line.partition("=")[2].strip().strip("\"'") for line in path.read_text().splitlines()
                        if line.startswith("GEMINI_API_KEY=")), None)
    if not key:
        raise RuntimeError("Neon native token counting requires GEMINI_API_KEY")
    payload = native_payload(
        wire,
        model=bare_model,
        allowed_endpoint_slugs=allowed_endpoint_slugs,
    )
    if request is None:
        def request(body):
            query = urllib.request.Request(
                f"https://generativelanguage.googleapis.com/v1beta/models/{bare_model}:countTokens",
                data=json.dumps(body).encode(), method="POST",
                headers={"x-goog-api-key": key, "Content-Type": "application/json"})
            with urllib.request.urlopen(query, timeout=90) as response:
                return json.load(response)
    result = request(payload).get("totalTokens")
    if type(result) is not int or result <= 0:
        raise RuntimeError("native Neon count endpoint omitted totalTokens")
    return result
