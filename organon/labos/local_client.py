"""Select the local OpenAI-compatible transport specified by the run profile."""

from organon.config import ModelConfig
from organon.labos.lmstudio import LMStudioClient


def local_client(model: ModelConfig, *, base_url: str | None = None) -> LMStudioClient:
    if model.transport in {"vllm", "vllm-thinking"}:
        from organon.labos.vllm import VLLMClient

        client_type = VLLMClient
    elif model.transport == "lmstudio":
        client_type = LMStudioClient
    else:
        raise ValueError(f"unknown local transport: {model.transport!r}")
    client = client_type(
        base_url=base_url or model.base_url,
        timeout=model.timeout_seconds,
        max_retries=model.retries,
        fallback_context_length=model.working_context_tokens,
        generation_tokens_per_second=model.generation_tokens_per_second,
        prefill_tokens_per_second=model.prefill_tokens_per_second,
    )
    client.full_window_output = model.transport == "vllm-thinking"
    return client
