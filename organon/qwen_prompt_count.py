"""Creator-rendered prompt count for the pinned hosted Qwen3.8 profile."""

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path


MODEL = "qwen/qwen3.8-27b"
PIN = "wafer/fp8"
# Creator files at Qwen/Qwen3.8-27B revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0.
ASSET_HASHES = {
    "tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",  # gitleaks:allow public SHA-256
    "chat_template.jinja": "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375",
}
# Native counts for these sealed-v0.2 schemas include Wafer's server prefix.
# Each overhead was verified on an initial request and a replayed tool response.
TOOL_OVERHEAD = {
    "4d88ab46da2c9aac3ccd9ee8030f1ba02087f9d4b4455433c21ac1dd14521ede": 4936,
    "f086ade9f15a861383b1e372c9acdfd6d380868034cf38edd394b113d92aa654": 4934,
    "4122139aa21400ec8fd9c446cc7b75bd4bedb421728b966992dba639930e9577": 4860,
}


@lru_cache(maxsize=1)
def _assets():
    from deepseek_recipe import Tokenizer
    from jinja2 import Environment, nodes
    from jinja2.ext import Extension

    class GenerationBlock(Extension):
        tags = {"generation"}

        def parse(self, parser):
            start = next(parser.stream)
            body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(start.lineno)

        def _body(self, caller):
            return caller()

    def invalid(message):
        raise ValueError(message)

    directory = Path.home() / ".cache/organon/prompt-count/qwen38-27b"
    assets = {}
    for filename, expected in ASSET_HASHES.items():
        data = (directory / filename).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"creator Qwen artifact does not match its pinned revision: {filename}")
        assets[filename] = data.decode()
    environment = Environment(extensions=[GenerationBlock], trim_blocks=True, lstrip_blocks=True)
    environment.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)
    environment.globals["raise_exception"] = invalid
    return Tokenizer.from_str(assets["tokenizer.json"]), environment.from_string(assets["chat_template.jinja"])


def count_prompt(payload):
    messages = []
    for message in payload["messages"]:
        rendered = dict(message)
        if isinstance(rendered.get("reasoning"), str):
            rendered["reasoning_content"] = rendered["reasoning"]
        if rendered.get("tool_calls"):
            rendered["tool_calls"] = []
            for call in message["tool_calls"]:
                function = dict(call["function"])
                if isinstance(function.get("arguments"), str):
                    function["arguments"] = json.loads(function["arguments"])
                rendered["tool_calls"].append({**call, "function": function})
        messages.append(rendered)
    tokenizer, template = _assets()
    # The pinned provider drops the schema when tool use is disabled.
    tools = None if payload.get("tool_choice") == "none" else payload.get("tools")
    prompt = template.render(messages=messages, tools=tools, add_generation_prompt=True)
    overhead = 0
    if tools:
        digest = sha256(json.dumps(tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
        if digest not in TOOL_OVERHEAD:
            raise ValueError("tool schema is outside Qwen's hosted prompt-count qualification")
        overhead = TOOL_OVERHEAD[digest]
    return len(tokenizer.encode(prompt)) + overhead
