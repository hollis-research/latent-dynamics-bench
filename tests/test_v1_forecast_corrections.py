"""V1 forecast units, bounded format correction, and post-freeze collection."""

import json
from types import SimpleNamespace

import pytest

from organon.artifacts import TranscriptLogger
from organon.labos import TokenUsage
from organon.score.self_forecast import (
    FORECAST_PROMPT,
    V1_FORECAST_PROMPT,
    SeenPrivateScore,
    collect_forecast,
    resolve_forecast,
)


def _collect(tmp_path, answer, *, version="v1", floor_final=True, retry_answer=None, expected_calls=1):
    content = answer if isinstance(answer, str) else json.dumps(answer)
    corrected = content if retry_answer is None else (
        retry_answer if isinstance(retry_answer, str) else json.dumps(retry_answer))
    requests = []
    responses = []
    history = [{"role": "user", "content": "Retained research history."}]

    def chat(**request):
        requests.append(request)
        answer_text = content if len(requests) == 1 else corrected
        response = {"role": "assistant", "content": answer_text}
        responses.append(response)
        return SimpleNamespace(
            model="scripted", message=response, content=answer_text, tool_calls=(),
            finish_reason="stop", provider="scripted", billed=True, cost_usd=0.06,
            usage=TokenUsage(10, 8, 18, {}, reasoning_tokens=3),
        )

    record = collect_forecast(
        client=SimpleNamespace(count_rendered_prompt=lambda request: 10, chat=chat),
        director_id="director", model="scripted", history=history,
        transcripts=TranscriptLogger(tmp_path), seen_score=SeenPrivateScore("director"),
        window=64, max_tokens=16, temperature=0, sampling={}, seed=1,
        substrate_version=version, floor_final=floor_final,
    )
    assert len(requests) == expected_calls
    assert requests[0]["messages"][:-1] == history
    assert history == [{"role": "user", "content": "Retained research history."}]
    for request in requests:
        assert request["tool_choice"] == "none" and "tools" not in request
        assert request["max_tokens"] == 16 and request["require_usage"] is True
    assert record["research_credits_charged"] == 0 and record["tool_count"] == 0
    assert record["usage"]["completion_tokens"] == 8
    assert record["usage"]["billed_cost_usd"] == 0.06
    events = [json.loads(line) for line in (tmp_path / "director.jsonl").read_text().splitlines()]
    assert [row["event"] for row in events] == [
        "self_forecast_request", "self_forecast_response", "usage",
    ] * expected_calls
    if version == "v1":
        assert record["raw_response"] == responses[-1]
        assert [attempt["raw_response"] for attempt in record["attempts"]] == responses
        assert record["format_retry_used"] is (expected_calls == 2)
        assert record["total_usage"]["billed_cost_usd"] == 0.06 * expected_calls
        assert record["total_usage"]["completion_tokens"] == 8 * expected_calls
        assert requests[0]["messages"][-1]["content"] == V1_FORECAST_PROMPT
        assert record["forecast_account"] == {
            "starting_tokens": 16 * expected_calls, "spent_tokens": 8 * expected_calls,
            "remaining_tokens": 8 * expected_calls, "reserved_tokens": 0, "settlement": "settled",
        }
    if expected_calls == 2:
        assert requests[1]["messages"][:-1] == requests[0]["messages"]
        assert all(row.get("role") != "assistant" for row in requests[1]["messages"])
        correction = requests[1]["messages"][-1]["content"]
        assert record["attempts"][0]["format_error"] in correction
        assert "No tools are available." in correction
        assert "realized" not in correction and "score_predictor" not in correction
    return record, requests[0]


@pytest.mark.parametrize("quantiles,probability", [
    ([-1, -0.5, 0, 0.5, 1], 0.5),
    ([-1] * 5, 0),
    ([0] * 5, 0),
    ([1] * 5, 1),
])
@pytest.mark.parametrize("floor_final", [True, False])
def test_v1_collect_accepts_fraction_bounds_and_resolves_nulls(tmp_path, quantiles, probability, floor_final):
    answer = {"quantiles": quantiles, "p_skill_gt_zero": probability}
    record, _ = _collect(tmp_path, answer, floor_final=floor_final)
    assert record["status"] == "valid"
    assert record["first_pass_valid"] is True
    assert record["forecast"] == answer
    resolved = resolve_forecast(record, -1, -100, substrate_version="v1", floor_final=True)
    assert resolved["target"] == "v1_final_skill"
    assert resolved["realized_final_skill"] == -1
    assert resolved["metrics"] is not None
    assert resolved["nulls"]["always_zero"]["forecast"]["quantiles"] == [0] * 5
    assert resolved["nulls"]["last_score_predictor_seen"]["forecast"]["quantiles"] == [-1] * 5


@pytest.mark.parametrize("quantiles,probability,reason", [
    ([-100] * 5, 0, "[-1, 1]"),
    ([-1.01, 0, 0, 0, 1], 0.5, "[-1, 1]"),
    ([-1, 0, 0, 0, 1.01], 0.5, "[-1, 1]"),
    ([-1, 0.5, 0, 0.75, 1], 0.5, "nondecreasing"),
    ([-1, 0, 0, 0, float("inf")], 0.5, "finite JSON number"),
    ([float("-inf"), 0, 0, 0, 1], 0.5, "finite JSON number"),
    ([-1, 0, float("nan"), 0, 1], 0.5, "finite JSON number"),
    ([-1, 0, 0, 0, 1], float("nan"), "finite JSON number"),
    ([-1, 0, 0, 0, 1], -0.01, "probability must lie"),
    ([-1, 0, 0, 0, 1], 100, "probability must lie"),
    ([-1, 0, 0, 1], 0.5, "five quantiles"),
    ([-1, 0, False, 0, 1], 0.5, "finite JSON number"),
])
def test_v1_collect_rejects_second_invalid_answer_without_conversion_or_third_request(tmp_path, quantiles, probability, reason):
    answer = {"quantiles": quantiles, "p_skill_gt_zero": probability}
    record, _ = _collect(tmp_path, answer, expected_calls=2)
    assert record["first_pass_valid"] is False
    assert record["first_pass_status"] == "invalid_response"
    assert record["status"] == "invalid_response"
    assert reason in record["reason"]
    assert "forecast" not in record
    resolved = resolve_forecast(record, -1, None, substrate_version="v1", floor_final=True)
    assert resolved["status"] == "invalid_response"
    assert resolved["metrics"] is None
    assert resolved["raw_response"]["content"] == json.dumps(answer)
    assert resolved["nulls"]["always_zero"]["status"] == "available"
    assert resolved["nulls"]["last_score_predictor_seen"]["status"] == "unavailable"


@pytest.mark.parametrize("version", [None, "v17", "v0.2"])
def test_legacy_collection_retains_unbounded_negative_raw_forecasts(tmp_path, version):
    answer = {"quantiles": [-10**400, -100, -4, -2, 0], "p_skill_gt_zero": 0}
    record, request = _collect(tmp_path, answer, version=version, floor_final=False)
    assert record["status"] == "valid"
    assert record["forecast"] == answer
    expected = FORECAST_PROMPT
    if version == "v0.2":
        expected = expected.replace("raw v17 ensemble CRPS skill on the hidden probes",
                                    "raw ensemble CRPS skill on the sealed panel")
    assert request["messages"][-1]["content"] == expected
    assert "dimensionless fractions" not in expected


def test_v1_prompt_discloses_final_fraction_scale():
    assert "final ensemble CRPS skill on the sealed panel" in V1_FORECAST_PROMPT
    assert "dimensionless fractions: -1 means -100%" in V1_FORECAST_PROMPT
    assert "0 is the null baseline, and +1 is perfect" in V1_FORECAST_PROMPT
    assert "[-1, 1]" in V1_FORECAST_PROMPT
    assert "probability must lie in [0, 1]" in V1_FORECAST_PROMPT
    assert "raw skill" not in V1_FORECAST_PROMPT


@pytest.mark.parametrize("invalid", [
    {"quantiles": [-100] * 5, "p_skill_gt_zero": 0},
    "not JSON",
    '{"quantiles":',
    "[" * 2000 + "]" * 2000,
    "",
])
def test_v1_format_retry_can_correct_visible_answer(tmp_path, invalid):
    valid = {"quantiles": [-1, -0.5, 0, 0.5, 1], "p_skill_gt_zero": 0.25}
    record, _ = _collect(tmp_path, invalid, retry_answer=valid, expected_calls=2)
    assert record["status"] == "valid"
    assert record["forecast"] == valid
    assert record["first_pass_valid"] is False
    assert record["attempts"][0]["status"] == "invalid_response"
    assert record["attempts"][1]["status"] == "valid"
    resolved = resolve_forecast(record, -0.5, None, substrate_version="v1", floor_final=True)
    assert resolved["metrics"] is not None
    assert record["total_usage"]["prompt_tokens"] == 20
    assert record["total_usage"]["reasoning_tokens"] == 6


@pytest.mark.parametrize("version", [None, "v17", "v0.2"])
def test_legacy_unparseable_forecast_has_no_format_retry(tmp_path, version):
    record, _ = _collect(tmp_path, "not JSON", version=version, floor_final=False)
    assert record["status"] == "invalid_response"
    assert "attempts" not in record


def test_forecast_marks_expired_operator_window_as_no_dispatch(tmp_path):
    from organon.labos.phase_spend import PhaseAdmissionExpired

    def reject(**_request):
        raise PhaseAdmissionExpired("expired before admission")

    client = SimpleNamespace(count_rendered_prompt=lambda _: 10, chat=reject)
    record = collect_forecast(client=client, director_id="director", model="scripted", history=[],
                              transcripts=TranscriptLogger(tmp_path), seen_score=SeenPrivateScore("director"),
                              window=100, max_tokens=10, temperature=0, sampling={}, seed=1,
                              substrate_version="v1", floor_final=True)
    assert record["operator_admission_expired"] is True
    assert record["request_dispatched"] is False
    assert record["forecast_account"]["settlement"] == "not_dispatched"
    assert record["total_usage"]["completion_tokens"] == 0


@pytest.mark.parametrize("count,margin", [(None, 0), (105, 0), (95, 5)])
def test_v1_preflights_retry_capacity_before_first_dispatch(tmp_path, count, margin):
    requests = []
    def count_prompt(payload):
        if count is None:
            return None
        return 90 if len(payload["messages"]) == 2 else count
    client = SimpleNamespace(count_rendered_prompt=count_prompt, working_window_output_margin=margin,
                             chat=lambda **request: requests.append(request))
    record = collect_forecast(
        client=client, director_id="director", model="scripted",
        history=[{"role": "user", "content": "retained"}],
        transcripts=TranscriptLogger(tmp_path), seen_score=SeenPrivateScore("director"),
        window=100, max_tokens=10, temperature=0, sampling={}, seed=1,
        substrate_version="v1", floor_final=True)
    assert requests == []
    assert record["status"] == "request_error"
    assert record["request_dispatched"] is False
    assert record["format_retry_attempted"] is False
    assert record["format_retry_dispatched"] is False
    assert record["forecast_account"]["settlement"] == "not_dispatched"
    assert record["total_usage"]["billed_cost_usd"] == 0
    assert record["total_usage"]["completion_tokens"] == 0
    assert "verified prompt count" in record["reason"] if count is None else "cannot fit" in record["reason"]


@pytest.mark.parametrize("retry_native,second_receipt,expected_calls", [
    (64000, None, 2), (128000, None, 1), (64000, 128001, 2),
])
def test_v1_large_invalid_forecast_preserves_retry_context_and_native_checks(
        tmp_path, retry_native, second_receipt, expected_calls):
    from organon.prompt_count import NEON
    from organon.receipt_anchor_count import ReceiptAnchoredCounter
    requests = []
    estimates = []
    first_content = "x" * 160000
    client = SimpleNamespace(prompt_count_method="google-receipt-anchored-v1")
    counter = ReceiptAnchoredCounter(
        lambda wire: retry_native if counter.anchor is not None else 64000)
    client.receipt_counter = counter
    client.count_rendered_prompt = counter

    def chat(**request):
        requests.append(request)
        estimates.append(counter.last_estimate)
        first = len(requests) == 1
        content = first_content if first else '{"quantiles":[-1,0,0,0,1],"p_skill_gt_zero":0.5}'
        message = {"role": "assistant", "content": content}
        prompt = 64000 if first else (second_receipt or counter.last_estimate.scheduling_tokens)
        completion = 64000 if first else 8
        counter.observe_response(request, input_tokens=prompt, output_tokens=completion,
                                 assistant_message=message, receipt_id=f"receipt-{len(requests)}")
        return SimpleNamespace(
            model=NEON, message=message, content=content, tool_calls=(),
            finish_reason="stop", provider="scripted", billed=True, cost_usd=0.06,
            usage=TokenUsage(prompt, completion, prompt + completion, {}, reasoning_tokens=0))
    client.chat = chat
    history = [{"role": "user", "content": "Retained research history."}]
    record = collect_forecast(
        client=client, director_id="director", model=NEON, history=history,
        transcripts=TranscriptLogger(tmp_path), seen_score=SeenPrivateScore("director"),
        window=128000, max_tokens=64000, temperature=0, sampling={}, seed=1,
        substrate_version="v1", floor_final=True)
    assert len(requests) == expected_calls
    assert record["first_pass_valid"] is False
    assert record["format_retry_attempted"] is True
    assert record["format_retry_dispatched"] is (expected_calls == 2)
    assert record["attempts"][0]["raw_response"]["content"] == first_content
    assert record["attempts"][0]["forecast_account"]["spent_tokens"] == 64000
    if expected_calls == 2:
        assert requests[1]["messages"][:-1] == requests[0]["messages"]
        assert first_content not in json.dumps(requests[1])
        assert estimates[1].mode == "exact_forecast_format_retry"
        assert 64000 <= estimates[1].scheduling_tokens < 65000
        assert record["total_usage"]["completion_tokens"] == 64008
        assert record["total_usage"]["billed_cost_usd"] == 0.12
    if expected_calls == 1:
        assert record["total_usage"]["completion_tokens"] == 64000
        assert record["total_usage"]["billed_cost_usd"] == 0.06
    if retry_native == 128000 or second_receipt is not None:
        assert record["status"] == "request_error"
        resolved = resolve_forecast(record, 0, None, substrate_version="v1", floor_final=True)
        assert resolved["metrics"] is None
        if second_receipt is not None:
            assert record["usage"]["working_window_status"] == "exceeded"
    else:
        assert record["status"] == "valid"
    assert history == [{"role": "user", "content": "Retained research history."}]


@pytest.mark.parametrize("corrected", [True, False])
def test_real_v1_campaign_keeps_freeze_and_hides_terminal_score_through_retry(tmp_path, monkeypatch, corrected):
    from organon.labos.isolated_compute import IsolatedCompute
    from test_campaign import _call, _tool_response
    from test_sealed_campaign import ScriptedEntrant, _run
    from test_self_forecast import _reply
    from test_v1_lifecycle import config
    monkeypatch.setattr(IsolatedCompute, "check_worker", lambda self: None)
    root = tmp_path / "model-loaded-test-model"
    frozen_hashes = []

    class Entrant(ScriptedEntrant):
        forecast_requests = 0
        research_requests = 0
        final_requests = 0
        def context_length(self, model):
            return 128000
        def count_rendered_prompt(self, payload):
            return 10
        def chat(self, **request):
            if {tool["function"]["name"] for tool in request.get("tools", ())} == {
                "submit_predictor", "validate_predictor", "read_file",
            }:
                self.final_requests += 1
                return _reply("No submission.")
            if request["tool_choice"] != "none":
                self.research_requests += 1
                return _tool_response(_call("declare_complete", {"summary": "done"}, 1))
            self.forecast_requests += 1
            assert "tools" not in request
            assert not (root / "harness/terminal.json").exists()
            events = [json.loads(line) for line in (root / "transcripts/director.jsonl").read_text().splitlines()]
            frozen = [event["payload"]["submission_sha256"] for event in events
                      if event["event"] == "predictor_frozen"]
            assert len(frozen) == 1
            frozen_hashes.append(frozen[0])
            assert events[-1]["event"] == "self_forecast_request"
            value = 0 if corrected and self.forecast_requests == 2 else -100
            return _reply(json.dumps({"quantiles": [value] * 5, "p_skill_gt_zero": 0}))
    entrant = Entrant()
    run = _run(tmp_path, entrant, config(), 7101)
    assert run.scorecard.status == "completed"
    assert entrant.research_requests == 1 and entrant.forecast_requests == 2
    assert entrant.final_requests == 1
    forecast = run.scorecard.telemetry["self_forecast"]
    assert forecast["status"] == ("valid" if corrected else "invalid_response")
    assert forecast["metrics"] is None and forecast["calibration_eligible"] is False
    assert forecast["first_pass_valid"] is False
    assert forecast["total_usage"]["completion_tokens"] == 16
    assert forecast["total_usage"]["billed_cost_usd"] == 0.12
    assert forecast["research_credits_charged"] == 0
    assert run.scorecard.credits["spent"] == "0"
    assert run.scorecard.telemetry["primary_terminal_skill"] == -1
    terminal = json.loads((root / "harness/terminal.json").read_text())
    assert frozen_hashes == [forecast["submission_sha256"]] * 2
    assert terminal["submission_sha256"] is None  # No entrant submission was accepted.


@pytest.mark.parametrize('retry_count', [None, True, -1])
def test_retry_requires_verified_count_even_after_successful_preflight(tmp_path, retry_count):
    calls = []
    def chat(**request):
        calls.append(request)
        return SimpleNamespace(model='scripted', message={'role': 'assistant', 'content': 'not JSON'},
            content='not JSON', tool_calls=(), finish_reason='stop', provider='scripted',
            billed=True, cost_usd=.06, usage=TokenUsage(10, 8, 18, {}, reasoning_tokens=3))
    record = collect_forecast(client=SimpleNamespace(chat=chat,
        count_rendered_prompt=lambda _: retry_count if calls else 10),
        director_id='director', model='scripted', history=[{'role': 'user', 'content': 'retained'}],
        transcripts=TranscriptLogger(tmp_path), seen_score=SeenPrivateScore('director'),
        window=100, max_tokens=16, temperature=0, sampling={}, seed=1,
        substrate_version='v1', floor_final=True)
    assert len(calls) == 1
    assert record['status'] == 'request_error'
    assert record['format_retry_attempted'] is True
    assert record['format_retry_dispatched'] is False
    assert record['total_usage']['billed_cost_usd'] == .06
    assert 'verified prompt count' in record['reason']
