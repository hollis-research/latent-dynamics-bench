"""Creator-rendered prompt counts for Qwen3-Next-80B-A3B-Instruct on Parasail."""

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path


MODEL = "qwen/qwen3-next-80b-a3b-instruct"
PIN = "parasail/fp8"
REVISION = "9c7f2fbe84465e40164a94cc16cd30b6999b0cc7"
ASSET_HASHES = {
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",  # gitleaks:allow public SHA-256
    "tokenizer_config.json": "a62ff0a2472a0fa1b8eaabcb57c59b58afa42a22831dc141400b6e0cf2b65ce3",  # gitleaks:allow public SHA-256
}


@lru_cache(maxsize=1)
def _assets():
    from deepseek_recipe import Tokenizer
    from jinja2 import Environment

    directory = Path.home() / ".cache/organon/prompt-count/qwen-next-80b"
    assets = {}
    for name, digest in ASSET_HASHES.items():
        data = (directory / name).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Qwen3-Next asset differs from creator revision {REVISION}: {name}")
        assets[name] = data.decode()
    environment = Environment()
    environment.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)
    template = json.loads(assets["tokenizer_config.json"])["chat_template"]
    return Tokenizer.from_str(assets["tokenizer.json"]), environment.from_string(template)


def count_prompt(payload):
    tokenizer, template = _assets()
    tools = None if payload.get("tool_choice") == "none" else payload.get("tools")
    prompt = template.render(messages=payload["messages"], tools=tools, add_generation_prompt=True)
    return len(tokenizer.encode(prompt))
