"""Regression tests enforcing PI O-008c-D14/D18 brand neutrality on every outgoing wire payload."""
from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from importlib import import_module
import json
from pathlib import Path
import re

import pytest

from organon.campaign import campaign_disclosure, run_model_campaign
from organon.config import CampaignConfig, ModelConfig, OrganonConfig
from organon.gyms.adapter import NumericalGym
from organon.labos import ChatResult, ToolCall, TokenUsage
from organon.labos.isolated_compute import IsolatedCompute
from organon.v1 import GYM_IDS

# Working name, retired public name, and all rejected/candidate public names.
FORBIDDEN_BRAND_PATTERNS = (
    re.compile(r"\borganon\b", re.IGNORECASE),
    re.compile(r"hidden\s+dynamics\s+lab", re.IGNORECASE),
    re.compile(r"\borrerybench\b", re.IGNORECASE),
    re.compile(r"\bboylebench\b", re.IGNORECASE),
    re.compile(r"\bhookebench\b", re.IGNORECASE),
    re.compile(r"\bapparatusbench\b", re.IGNORECASE),
    re.compile(r"\bsondebench\b", re.IGNORECASE),
    re.compile(r"\bcavendishbench\b", re.IGNORECASE),
)

GYM_SPECS = (
    ("mechanics", None, Decimal("383")),
    ("thermal", "thermal_v2", Decimal("102")),
    ("gene_regulation", "gene_regulation_v2", Decimal("113")),
    ("kinetics", "kinetics_v3", Decimal("165")),
)


def _assert_brand_free(blob: str, context: str) -> None:
    for pattern in FORBIDDEN_BRAND_PATTERNS:
        match = pattern.search(blob)
        assert match is None, f"Forbidden brand string {match.group(0)!r} leaked in {context}"


def _gym_selection(gym: str, module_name: str | None) -> NumericalGym | None:
    if module_name is None:
        return None
    return NumericalGym(gym, import_module(f"organon.gyms.{module_name}"))


class _RecordingDeclareClient:
    """Minimal scripted client capturing every outgoing wire payload through forecast."""

    def __init__(self) -> None:
        self.payloads: list[dict] = []
        self._turn = 0

    def context_length(self, model: str) -> int:
        return 128000

    def count_rendered_prompt(self, payload: dict) -> int:
        return 100

    def chat(self, **kwargs):
        self.payloads.append(json.loads(json.dumps(kwargs)))
        self._turn += 1
        model = kwargs["model"]
        usage = TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120)
        if kwargs.get("tool_choice") == "none" and not kwargs.get("tools"):
            content = json.dumps({"quantiles": [-1.0, -1.0, -1.0, -1.0, -1.0], "p_skill_gt_zero": 0.0})
            return ChatResult(
                model=model,
                message={"role": "assistant", "content": content},
                content=content,
                tool_calls=(),
                usage=usage,
                finish_reason="stop",
                raw={},
            )
        if self._turn == 1:
            args = {"reason": "done"}
            args_json = json.dumps(args)
            call = ToolCall(id="call_dc", name="declare_complete", arguments_json=args_json, arguments=args)
            return ChatResult(
                model=model,
                message={
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {"name": call.name, "arguments": args_json},
                        }
                    ],
                },
                content="",
                tool_calls=(call,),
                usage=usage,
                finish_reason="tool_calls",
                raw={},
            )
        return ChatResult(
            model=model,
            message={"role": "assistant", "content": "No submission."},
            content="No submission.",
            tool_calls=(),
            usage=usage,
            finish_reason="stop",
            raw={},
        )


@pytest.mark.parametrize("gym,module_name,offer", GYM_SPECS)
def test_v1_disclosure_and_outgoing_wire_requests_are_brand_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gym: str, module_name: str | None, offer: Decimal
):
    monkeypatch.setattr(IsolatedCompute, "check_worker", lambda self: None)
    selection = _gym_selection(gym, module_name)
    config = OrganonConfig(
        model=ModelConfig(
            working_context_tokens=128000,
            compaction_max_tokens=6000,
            max_completion_tokens=256,
        ),
        campaign=CampaignConfig(
            protocol_version="v0.2",
            measurement_profile="v1",
            max_subagents=0,
            initial_credits=offer,
            scheduled_wipe_enabled=False,
            post_declaration_wipe=False,
            wall_time_seconds=86400,
            forecast_max_output_tokens=256,
            compute_image="sha256:" + "a" * 64,
            compute_cpu_credits_per_second=Decimal(".1"),
            compute_memory_credits_per_gib_second=Decimal(".001"),
        ),
    )
    disclosure = campaign_disclosure(config, numerical_gym=selection)
    assert disclosure["gym_id"] == GYM_IDS[gym]
    _assert_brand_free(json.dumps(disclosure, sort_keys=True), f"{gym} campaign_disclosure")

    client = _RecordingDeclareClient()
    run_model_campaign(
        tmp_path / gym,
        model="scripted-brand-audit",
        config=config,
        universe_seed=1703 if selection is None else 7108200,
        terminal_probe_seed=202600804,
        episode_seed=91001,
        identifier_key=b"test-private-identifier-key-0000",
        client=client,
        run_observability_attainment=False,
        numerical_gym=selection,
        score_sealed_outcomes=False,
    )
    assert len(client.payloads) >= 2
    for idx, payload in enumerate(client.payloads):
        _assert_brand_free(json.dumps(payload, sort_keys=True), f"{gym} wire request #{idx}")
