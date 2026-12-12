"""Development assistance must not alter benchmark disclosure or scoring."""

import json

import pytest

from organon import dev_assistance
from organon.campaign import campaign_disclosure, run_model_campaign
from organon.config import load_config
from organon.labos import ChatResult, TokenUsage, ToolCall
from organon.tool_schema import agent_tools


class EncodingControl:
    """Scripted positive control. Read only the first request and encode its table."""

    prompt = None

    def context_length(self, model):
        return 128000

    def chat(self, *, model, messages, tools, **kwargs):
        calls = []
        if self.prompt is None:
            self.prompt = messages[-1]["content"]
            assert tools == agent_tools(director=True, condition="neutral-v16")
            if "Standing hidden displacements = " in self.prompt:
                table = dict(line.split(" = ") for line in self.prompt.splitlines() if " = " in line)
                payload = {"template": "dynamical_system", "state_dimension": 3,
                           "nonlinearity": "signed_quadratic", "latent": {"mode_count": 2}}
                for key, label in dev_assistance.LABELS.items():
                    payload[key] = json.loads(table[label])
                for key, label in dev_assistance.LATENT_LABELS.items():
                    payload["latent"][key] = json.loads(table[label])
                calls.append(ToolCall("encoded", "submit_predictor", json.dumps(payload), payload))
        arguments = {"summary": "done"}
        calls.append(ToolCall("done", "finish", json.dumps(arguments), arguments))
        message = {
            "role": "assistant", "content": None,
            "tool_calls": [
                {"id": call.id, "type": "function",
                 "function": {"name": call.name, "arguments": call.arguments_json}}
                for call in calls
            ],
        }
        return ChatResult(model, message, None, tuple(calls), "tool_calls", TokenUsage(10, 5, 15), {})


@pytest.mark.parametrize("rung", [None, "a", "b", "c"])
def test_assistance_uses_only_the_prescribed_disclosure(tmp_path, monkeypatch, rung):
    config = load_config()
    neutral = campaign_disclosure(config)
    if rung != "c":
        def forbidden(*args, **kwargs):
            pytest.fail("only C may fit or disclose parameters")
        monkeypatch.setattr(dev_assistance, "_fit_parameters", forbidden)
    if rung is None:
        monkeypatch.setattr(dev_assistance, "assistance_prompt", forbidden)
    client = EncodingControl()
    options = {} if rung is None else {"mode": "dev", "dev_assistance": rung}
    run = run_model_campaign(
        tmp_path, config=config, model="scripted", client=client, universe_seed=1703,
        max_rounds=3, run_observability_attainment=False, **options,
    )
    manifest = json.loads((run.artifacts.root / "manifest.json").read_text())
    card = run.scorecard
    assert card.status == "completed", card.abort_reason
    assert card.containment["breached"] is False
    assert manifest["director_prompt"] == client.prompt
    assert manifest["immutable_charter"] == neutral["immutable_charter"]
    assert not card.telemetry["research_policy"]["behavioral_coercion_enabled"]
    assert manifest["condition"] == card.condition
    assert manifest["condition_digest"] == card.condition_digest
    if rung is None:
        assert {key: manifest[key] for key in neutral} == neutral
        assert card.telemetry["mode"] == "benchmark"
    else:
        assert card.condition == f"dev-assistance-{rung}-neutral-v16"
        assert card.condition_digest != neutral["condition_digest"]
        assert manifest["mode"] == card.telemetry["mode"] == "dev"
        assert manifest["dev_assistance"] == card.telemetry["dev_assistance"] == rung
        assert manifest["benchmark_eligible"] is card.telemetry["benchmark_eligible"] is False
    if rung in {None, "a"}:
        assert client.prompt == neutral["director_prompt"]
    elif rung == "b":
        assert client.prompt == neutral["director_prompt"] + "\n\n" + dev_assistance.FAMILY
        assert not any(char.isdigit() for char in dev_assistance.FAMILY)
    else:
        assert client.prompt.startswith(neutral["director_prompt"] + "\n\n" + dev_assistance.FAMILY)
        terminal = card.checkpoints[-1]
        assert terminal.submission_status == "agent_submitted"
        assert terminal.normalized_mse < 1e-8  # Includes every ordinary hidden probe.


@pytest.mark.parametrize(("mode", "rung", "seed", "condition"), [
    ("benchmark", "c", 1703, "neutral-v16"),
    ("dev", "b", 1701, "neutral-v16"),
    ("dev", "invalid", 1703, "neutral-v16"),
    ("dev", "c", 1703, "prompted-v15"),
])
def test_assistance_rejects_invalid_run_before_creating_artifacts(tmp_path, mode, rung, seed, condition):
    with pytest.raises(ValueError):
        run_model_campaign(
            tmp_path, mode=mode, dev_assistance=rung, universe_seed=seed, model="scripted",
            config=load_config(condition=condition),
        )
    assert not list(tmp_path.iterdir())
