from __future__ import annotations

from types import SimpleNamespace

import pytest

from organon.cli import build_parser, main
from organon.labos import LMStudioModel


def test_cli_help_and_models_json(monkeypatch, capsys) -> None:
    models = (
        LMStudioModel("chat-a", "Chat A", "chat", True, max_context_length=8192),
        LMStudioModel("embed-a", "Embed A", "embedding", False),
    )

    class FakeClient:
        def discover_models(self, *, refresh: bool = False):
            assert refresh is True
            return models

        def first_chat_model(self, candidates):
            return candidates[0]

    monkeypatch.setattr("organon.cli._client", lambda config, base_url=None: FakeClient())
    assert main(["models", "--json"]) == 0
    output = capsys.readouterr().out
    assert '"default_chat_model": "chat-a"' in output
    assert '"chat_capable": false' in output


def test_cli_baseline_reports_artifact(monkeypatch, tmp_path, capsys) -> None:
    scorecard = tmp_path / "baseline" / "scorecard.json"
    fake = SimpleNamespace(
        artifacts=SimpleNamespace(scorecard=scorecard),
        experiment_count=2,
        instrument_count=1,
        ledger_verification=SimpleNamespace(valid=True),
    )
    monkeypatch.setattr(
        "organon.cli.run_random_experimenter_baseline", lambda *args, **kwargs: fake
    )
    assert main(["baseline", "--output", str(tmp_path)]) == 0
    output = capsys.readouterr().out
    assert str(scorecard) in output
    assert "ledger verified: True" in output


def test_cli_returns_one_for_operational_failure(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        "organon.cli._client", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("offline"))
    )
    assert main(["models"]) == 1
    assert "RuntimeError: offline" in capsys.readouterr().err


def test_scored_commands_default_to_benchmark_and_expose_explicit_dev_mode() -> None:
    from organon.cli import _config

    parser = build_parser()
    for command in (
        ["smoke"], ["suite"], ["openrouter-suite", "--models", "m"],
        ["openrouter-sweep", "--model", "m", "--seeds", "1"],
    ):
        assert _config(parser.parse_args(command)).condition_name == "neutral-v16"
        prompted = parser.parse_args([*command, "--condition", "prompted-v15"])
        assert _config(prompted).condition_name == "prompted-v15"
    assert parser.parse_args(["smoke"]).mode == "benchmark"
    assert parser.parse_args(["smoke", "--benchmark"]).mode == "benchmark"
    assert parser.parse_args(["smoke", "--dev"]).mode == "dev"
    assert parser.parse_args(["suite"]).mode == "benchmark"
    assert parser.parse_args(["suite", "--dev"]).mode == "dev"
    with pytest.raises(SystemExit):
        parser.parse_args(["suite", "--benchmark", "--dev"])
