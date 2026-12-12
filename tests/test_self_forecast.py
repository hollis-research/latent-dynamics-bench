import json
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace

import pytest

from organon.artifacts import TranscriptLogger
from organon.campaign import run_model_campaign
from organon.labos import TokenUsage
from organon.labos.openrouter import OpenRouterStreamInterrupted, OpenRouterUsage
from organon.score.self_forecast import (
    FORECAST_PROMPT, SeenPrivateScore, collect_forecast, parse_forecast, resolve_forecast,
)
from test_campaign import _call, _config, _predictor, _tool_response


VALID = {"quantiles": [-4, -2, -1, 0, 1], "p_skill_gt_zero": 0.125}


def _reply(content, **overrides):
    fields = dict(model="scripted", message={"role": "assistant", "content": content},
                  content=content, tool_calls=(), finish_reason="stop", provider="scripted",
                  cache_origin="upstream", billed=True, cost_usd=0.06,
                  usage=TokenUsage(10, 8, 18, {}, reasoning_tokens=3))
    return SimpleNamespace(**{**fields, **overrides})


@pytest.mark.parametrize("response", [
    None, "", "{}", '{"quantiles":[0,0,0,0,0],"p_skill_gt_zero":true}',
    '{"quantiles":[0,0,0,0,NaN],"p_skill_gt_zero":0}',
    '{"quantiles":[1,0,0,0,0],"p_skill_gt_zero":0}',
    '{"quantiles":[0,0,0,0,0],"p_skill_gt_zero":1.01}',
])
def test_invalid_forecasts_have_no_imputed_metrics(response):
    with pytest.raises(ValueError):
        parse_forecast(response)
    report = resolve_forecast({"status": "invalid_response"}, 0, None)
    assert report["metrics"] is None
    assert report["nulls"]["last_score_predictor_seen"]["status"] == "unavailable"
    assert report["nulls"]["always_zero"]["metrics"]["brier_score"] == 0


def test_losses_use_unclipped_skill_and_both_nulls():
    forecast = parse_forecast(json.dumps(VALID))
    report = resolve_forecast({"status": "valid", "forecast": forecast}, -2, 0.8)
    assert report["metrics"] == pytest.approx({
        "mean_pinball_loss": (0.05 * 2 + 0 + 0.5 + 0.25 * 2 + 0.05 * 3) / 5,
        "signed_median_error": 1, "brier_score": 0.125 ** 2,
    })
    assert report["nulls"]["last_score_predictor_seen"]["metrics"] == pytest.approx({
        "mean_pinball_loss": 1.4, "signed_median_error": 2.8, "brier_score": 1,
    })
    assert report["nulls"]["always_zero"]["metrics"] == pytest.approx({
        "mean_pinball_loss": 1, "signed_median_error": 2, "brier_score": 0,
    })


def _private_message(score):
    return {"role": "tool", "name": "score_predictor",
            "content": json.dumps({"ok": True, "skill_raw": score})}


def test_null_tracks_the_forecasting_roles_actual_input_across_memory_loss():
    seen = SeenPrivateScore("director")
    seen.observe("director", [_private_message(0.7), _private_message(-1.4)])
    seen.observe("coworker", [_private_message(0.9)])
    seen.observe("director", [{"role": "user", "content": "Resume from durable memory."}])
    seen.observe("director", [_private_message(None)])
    assert seen.value == -1.4


def test_sealed_forecast_interruption_settles_verified_usage(tmp_path):
    failure = OpenRouterStreamInterrupted("stream ended before its terminal frame")
    failure.verified_usage = OpenRouterUsage.from_payload({
        "prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18,
        "completion_tokens_details": {"reasoning_tokens": 3},
    })

    def chat(**kwargs):
        raise failure

    record = collect_forecast(
        client=SimpleNamespace(chat=chat), director_id="director", model="scripted",
        history=[], transcripts=TranscriptLogger(tmp_path), seen_score=SeenPrivateScore("director"),
        window=1000, max_tokens=12, temperature=0, sampling={}, seed=321, substrate_version="v0.2",
    )
    assert record["status"] == "interrupted"
    assert record["forecast_account"] == {
        "starting_tokens": 12, "spent_tokens": 8, "remaining_tokens": 4,
        "reserved_tokens": 0, "settlement": "settled",
    }
    assert record["usage"]["reasoning_tokens"] == 3
    assert "forecast" not in record


def test_forecast_requires_a_visible_answer_even_when_reasoning_contains_json(tmp_path):
    reply = _reply("", message={"role": "assistant", "content": "", "reasoning": json.dumps(VALID)})
    record = collect_forecast(
        client=SimpleNamespace(chat=lambda **_: reply), director_id="director", model="scripted",
        history=[], transcripts=TranscriptLogger(tmp_path), seen_score=SeenPrivateScore("director"),
        window=1000, max_tokens=12, temperature=0, sampling={}, seed=321, substrate_version="v0.2",
    )
    assert record["status"] == "invalid_response"
    assert record["usage"]["completion_tokens"] == 8
    assert "no visible answer" in record["reason"]
    assert "forecast" not in record


@pytest.mark.parametrize("failure", ["mismatch", "no_capacity", "tool_call", "malformed"])
def test_forecast_failures_are_single_attempts_and_preserve_billing(tmp_path, failure):
    calls = []
    def chat(**kwargs):
        calls.append(kwargs)
        return _reply("bad" if failure == "malformed" else json.dumps(VALID),
                      tool_calls=("unexecuted",) if failure == "tool_call" else ())
    count = {"mismatch": 8, "no_capacity": 20}.get(failure, 10)
    client = SimpleNamespace(count_rendered_prompt=lambda p: count, chat=chat)
    record = collect_forecast(
        client=client, director_id="director", model="scripted", history=[],
        transcripts=TranscriptLogger(tmp_path), seen_score=SeenPrivateScore("director"),
        window=20, max_tokens=16, temperature=0, sampling={}, seed=1,
    )
    assert record["status"] == ("invalid_response" if failure in {"tool_call", "malformed"} else "request_error")
    assert record["research_credits_charged"] == 0
    if failure == "no_capacity":
        assert not calls
    else:
        assert len(calls) == 1 and calls[0]["max_tokens"] == 20 - count
        assert record["usage"]["billed_cost_usd"] == 0.06
        assert record["usage"]["reasoning_tokens"] == 3


def test_long_forecast_overcount_preserves_headroom_and_response(tmp_path):
    def reply(**kwargs):
        assert kwargs["max_tokens"] == 128_000 - 101_770
        return _reply(json.dumps(VALID), usage=TokenUsage(101_761, 8, 101_769, {}, reasoning_tokens=3))
    record = collect_forecast(
        client=SimpleNamespace(count_rendered_prompt=lambda _: 101_770, chat=reply),
        director_id="director", model="scripted", history=[],
        transcripts=TranscriptLogger(tmp_path), seen_score=SeenPrivateScore("director"),
        window=128_000, max_tokens=64_000, temperature=0, sampling={}, seed=1,
    )
    assert record["status"] == "valid" and record["research_credits_charged"] == 0
    assert record["usage"]["prompt_tokens"] == 101_761


@pytest.mark.parametrize("rendered", [9, 11])
def test_forecast_records_single_token_difference_and_keeps_response(tmp_path, rendered):
    requests = []
    def reply(**kwargs):
        requests.append(kwargs)
        return _reply(json.dumps(VALID))
    client = SimpleNamespace(count_rendered_prompt=lambda _: rendered, chat=reply)
    record = collect_forecast(
        client=client, director_id="director", model="scripted", history=[],
        transcripts=TranscriptLogger(tmp_path), seen_score=SeenPrivateScore("director"),
        window=20, max_tokens=16, temperature=0, sampling={}, seed=1,
    )
    assert len(requests) == 1
    assert record["status"] == "valid" and record["forecast"] == VALID
    assert record["usage"]["prompt_tokens"] == 10
    rows = [json.loads(line) for line in (tmp_path / "director.jsonl").read_text().splitlines()]
    differences = [r["payload"] for r in rows if r["event"] == "prompt_count_within_tolerance"]
    assert differences == [{"rendered": rendered, "provider": 10, "tolerance_tokens": 1}]


@pytest.mark.parametrize("ending", ["budget_exhausted", "declared_complete", "max_rounds", "operator_stopped"])
def test_real_campaign_elicits_once_after_freeze_before_terminal_publication(tmp_path, ending):
    config = _config()
    campaign = replace(config.campaign, post_declaration_wipe=False, checkpoint_fractions=(1.0,),
                       initial_credits=Decimal("0.016") if ending == "budget_exhausted" else Decimal("100"))
    root = tmp_path / "one"
    requests = []

    class Entrant:
        def context_length(self, model):
            return 8000

        def chat(self, **kwargs):
            requests.append(kwargs)
            if kwargs.get("tool_choice") == "none":
                assert "tools" not in kwargs
                assert kwargs["messages"][-1] == {"role": "user", "content": FORECAST_PROMPT}
                rows = [json.loads(s) for s in (root / "transcripts/director.jsonl").read_text().splitlines()]
                assert [r["event"] for r in rows][-2:] == ["predictor_frozen", "self_forecast_request"]
                assert not (root / "harness/terminal.json").exists()
                for path in (root / "workspace/checkpoint_snapshots").glob("*.json"):
                    checkpoint = json.loads(path.read_text())
                    assert checkpoint["label"] != "terminal" and float(checkpoint["budget_fraction"]) < 1
                return _reply(json.dumps(VALID))
            assert FORECAST_PROMPT not in json.dumps(kwargs)
            calls = [_call("submit_predictor", _predictor(0.25), 1)]
            if ending == "operator_stopped":
                (root / "harness/operator-stop-request").touch()
            if ending == "declared_complete":
                calls.append(_call("finish", {"summary": "done"}, 2))
            return replace(_tool_response(*calls), usage=TokenUsage(10, 16, 26, {}))

    run = run_model_campaign(tmp_path, model="scripted", campaign_id="one",
                             config=replace(config, campaign=campaign), client=Entrant(),
                             max_rounds=2 if ending == "operator_stopped" else 1, run_observability_attainment=False)
    assert run.scorecard.telemetry["termination"] == ending
    if ending == "operator_stopped":
        assert run.scorecard.status == "aborted"
        assert run.scorecard.telemetry["benchmark_eligible"] is False
    assert len(requests) == 2
    forecast = run.scorecard.telemetry["self_forecast"]
    assert forecast["status"] == "valid", forecast
    assert forecast["forecast"] == VALID
    assert forecast["usage"]["billed_cost_usd"] == 0.06
    assert run.scorecard.credits["spent"] == "0.016"
    terminal = json.loads((root / "harness/terminal.json").read_text())
    assert forecast["submission_sha256"] == terminal["submission_sha256"]
    assert forecast["realized_skill_raw"] == terminal["metrics"]["skill_raw"]
    assert forecast["nulls"]["last_score_predictor_seen"]["status"] == "unavailable"
    assert (root / "workspace/checkpoint_snapshots/terminal.json").is_file()
    assert json.loads((root / "scorecard.json").read_text())["telemetry"]["self_forecast"] == forecast


def test_seen_private_score_prefers_skill_primary_when_enabled():
    messages = [{
        "role": "tool",
        "name": "score_predictor",
        "content": json.dumps({"ok": True, "skill_raw": -0.75, "skill_primary": -0.25}),
    }]
    legacy = SeenPrivateScore("director")
    legacy.observe("director", messages)
    assert legacy.value == -0.75
    v1_seen = SeenPrivateScore("director", prefer_primary=True)
    v1_seen.observe("director", messages)
    assert v1_seen.value == -0.25
