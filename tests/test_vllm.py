import pytest

from organon.labos.lmstudio import LMStudioProtocolError
from organon.labos.credits import CreditMeter
from organon.labos.vllm import VLLMClient


@pytest.mark.parametrize(
    ("prefix", "generated", "finish", "reasoning"),
    [
        ([10, 11, 5], [21, 22, 12, 31, 32, 33], "tool_calls", 3),
        ([10, 11, 5], [21, 22], "length", 2),
        ([10, 11, 5], [12, 31, 12, 33], "stop", 1),
        ([10, 11, 12, 5], [31, 32, 33], "stop", 0),
    ],
)
def test_exact_scratchpad_accounting(prefix, generated, finish, reasoning):
    message = {"role": "assistant", "content": None if finish == "length" else "unchanged", "reasoning": "raw text"}
    if finish == "tool_calls":
        message["tool_calls"] = [
            {"id": "call", "type": "function", "function": {"name": "read", "arguments": "{}"}}
        ]

    def transport(method, url, payload, headers, timeout):
        if url.endswith("/tokenize"):
            assert payload["add_special_tokens"] is False
            return {"tokens": [{"<|im_start|>": 10, "<think>": 11, "</think>": 12}[payload["prompt"]]]}
        assert payload["return_token_ids"] is True
        return {
            "prompt_token_ids": [10, 11, 12] + prefix,
            "choices": [{"message": message, "token_ids": generated, "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": len(generated)},
        }

    meter = CreditMeter(2000)
    result = VLLMClient(transport=transport).chat(
        model="qwen", messages=[{"role": "user", "content": "x"}], credit_meter=meter, agent_id="director"
    )
    assert result.message == message
    assert result.finish_reason == finish
    assert result.usage.reasoning_tokens == reasoning
    assert result.usage.billable_completion_tokens == len(generated)
    assert meter.charges[-1].metadata["billed_tokens"] == len(generated)
    assert "prompt_token_ids" not in result.raw
    assert "token_ids" not in result.raw["choices"][0]


def test_missing_ids_leave_split_unknown_and_native_counts_take_precedence():
    usage = {"prompt_tokens": 1, "completion_tokens": 20}
    reply = {"usage": usage, "choices": [{"message": {"role": "assistant", "content": "ok"}}]}
    client = VLLMClient(transport=lambda *args: reply)
    args = {"model": "qwen", "messages": [{"role": "user", "content": "x"}]}
    missing = client.chat(**args).usage
    assert missing.billable_completion_tokens == 20
    assert missing.reasoning_tokens is None
    reply["choices"][0]["token_ids"] = [1, 2]
    with pytest.raises(LMStudioProtocolError, match="disagree"):
        client.chat(**args)
    usage["completion_tokens_details"] = {"reasoning_tokens": 16}
    assert client.chat(**args).usage.reasoning_tokens == 16


def test_discovery_reads_served_context():
    result = VLLMClient._openai_models({"data": [{"id": "qwen", "max_model_len": 128000}]})
    assert result[0].context_length == 128000
