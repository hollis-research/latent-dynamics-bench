from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

from organon.labos import (
    BATCH_PRICE_MULTIPLIER,
    BatchCoordinator,
    BatchError,
    OpenRouterClient,
    OpenRouterSettings,
    standard_slug,
)
from organon.labos.openrouter import HTTPResponse
from test_openrouter import _catalogue, _messages


MODEL = "anthropic/claude-sonnet-4.6"


def _body(index: int, *, cost: float = 0.001) -> dict[str, Any]:
    return {
        "id": f"gen-{index}",
        "model": MODEL,
        "choices": [
            {
                "message": {"role": "assistant", "content": f"answer {index}"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "total_tokens": 110,
            "prompt_tokens_details": {"cached_tokens": 0},
            "cost": cost,
        },
    }


class FakeBackend:
    """Records batches and answers them on the requested poll cycle."""

    def __init__(self, *, polls_before_done: int = 1, fail_index: int | None = None):
        self.batches: list[dict[str, Any]] = []
        self.polls_before_done = polls_before_done
        self.fail_index = fail_index
        self._polls: dict[str, int] = {}
        self.lock = threading.Lock()

    def create_batch(
        self,
        *,
        endpoint: str,
        model: str,
        requests: Sequence[Mapping[str, Any]],
    ) -> Mapping[str, Any]:
        with self.lock:
            batch_id = f"batch-{len(self.batches)}"
            self.batches.append(
                {"id": batch_id, "endpoint": endpoint, "model": model,
                 "requests": [dict(request) for request in requests]}
            )
            self._polls[batch_id] = 0
        return {"id": batch_id, "status": "validating"}

    def get_batch(self, batch_id: str) -> Mapping[str, Any]:
        with self.lock:
            self._polls[batch_id] += 1
            polls = self._polls[batch_id]
            batch = next(item for item in self.batches if item["id"] == batch_id)
        if polls < self.polls_before_done:
            return {"id": batch_id, "status": "in_progress"}
        results = []
        for index, request in enumerate(batch["requests"]):
            if self.fail_index is not None and index == self.fail_index:
                results.append(
                    {"custom_id": request["custom_id"], "error": "upstream refused"}
                )
                continue
            results.append(
                {
                    "custom_id": request["custom_id"],
                    "response": {"status_code": 200, "body": _body(index)},
                    "error": None,
                }
            )
        return {"id": batch_id, "status": "completed", "results": results}


def _coordinator(backend: Any, participants: int, **kwargs: Any) -> BatchCoordinator:
    options: dict[str, Any] = {
        "model": MODEL,
        "participants": participants,
        "poll_interval_seconds": 0.001,
        "barrier_timeout_seconds": 5.0,
        "sleep": lambda _: None,
    }
    options.update(kwargs)
    return BatchCoordinator(backend, **options)


def _payload(seed: int) -> dict[str, Any]:
    return {"model": MODEL, "messages": _messages(), "seed": seed}


def test_batch_variant_slugs_are_normalised() -> None:
    # The catalogue advertises batch pricing under a ':batch' slug, but the
    # Batch API itself expects the standard one.
    assert standard_slug("anthropic/claude-opus-5:batch") == "anthropic/claude-opus-5"
    assert standard_slug("anthropic/claude-opus-5") == "anthropic/claude-opus-5"


def test_pending_turns_are_submitted_as_one_batch() -> None:
    backend = FakeBackend()
    coordinator = _coordinator(backend, 3)

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(coordinator.submit_request, _payload(s)) for s in (1, 2, 3)]
        responses = [future.result() for future in futures]

    assert len(backend.batches) == 1
    batch = backend.batches[0]
    assert batch["model"] == MODEL
    assert batch["endpoint"] == "/v1/chat/completions"
    assert len(batch["requests"]) == 3
    # custom_ids must be unique, and the model belongs to the batch, not the item.
    assert len({request["custom_id"] for request in batch["requests"]}) == 3
    assert all("model" not in request["body"] for request in batch["requests"])
    assert {json.dumps(r["choices"][0]["message"]) for r in responses}.__len__() == 3
    assert coordinator.stats.batches == 1 and coordinator.stats.requests == 3


def test_batch_body_serialises_endpoint_before_requests() -> None:
    """The API requires `endpoint` to precede `requests` in the JSON body."""

    sent: dict[str, Any] = {}

    def transport(method, url, payload, headers, timeout):
        if url.endswith("/models"):
            return HTTPResponse(200, _catalogue(), {})
        if url.endswith("/batches"):
            sent["order"] = list(payload)
            sent["url"] = url
            return HTTPResponse(200, {"id": "b1", "status": "completed", "results": []}, {})
        raise AssertionError(f"unexpected url {url}")

    client = OpenRouterClient(
        api_key="test-key", settings=OpenRouterSettings(), transport=transport
    )
    client.create_batch(
        endpoint="/v1/chat/completions",
        model=MODEL,
        requests=[{"custom_id": "a", "body": {"messages": []}}],
    )
    assert sent["order"].index("endpoint") < sent["order"].index("requests")
    assert sent["url"] == "https://openrouter.ai/api/beta/batches"


def test_finished_campaigns_release_the_barrier() -> None:
    backend = FakeBackend()
    coordinator = _coordinator(backend, 3)
    # Two campaigns are still running; the third has already finished.
    coordinator.release()
    assert coordinator.participants == 2

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(coordinator.submit_request, _payload(s)) for s in (1, 2)]
        assert all(future.result() for future in futures)
    assert len(backend.batches) == 1
    assert len(backend.batches[0]["requests"]) == 2


def test_a_wedged_participant_does_not_hold_the_others_forever() -> None:
    backend = FakeBackend()
    ticks = {"now": 0.0}

    def clock() -> float:
        ticks["now"] += 1.0
        return ticks["now"]

    # Only one of the two expected participants ever arrives.
    coordinator = _coordinator(
        backend, 2, barrier_timeout_seconds=3.0, clock=clock
    )
    response = coordinator.submit_request(_payload(1))
    assert response["choices"][0]["message"]["content"] == "answer 0"
    assert coordinator.stats.barrier_timeouts == 1
    assert len(backend.batches[0]["requests"]) == 1


def test_a_mismatched_model_is_refused() -> None:
    coordinator = _coordinator(FakeBackend(), 1)
    with pytest.raises(BatchError, match="one model to every request"):
        coordinator.submit_request({"model": "openai/gpt-5.1", "messages": []})
    # The ':batch' spelling of the same model is accepted.
    assert coordinator.submit_request(
        {"model": f"{MODEL}:batch", "messages": _messages()}
    )


def test_per_request_failures_reach_only_their_own_caller() -> None:
    backend = FakeBackend(fail_index=1)
    coordinator = _coordinator(backend, 2)
    outcomes: list[Any] = [None, None]

    def call(index: int) -> None:
        try:
            outcomes[index] = coordinator.submit_request(_payload(index))
        except BaseException as exc:
            outcomes[index] = exc

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(call, range(2)))

    # The backend rejects the second arrival. Threads can reach the
    # coordinator in either order, so identify its caller from the sent body.
    failed_seed = backend.batches[0]["requests"][1]["body"]["seed"]
    assert isinstance(outcomes[failed_seed], BatchError)
    assert isinstance(outcomes[1 - failed_seed], dict)
    assert coordinator.stats.failed_requests == 1


def test_a_non_completed_batch_fails_every_waiter() -> None:
    class ExpiredBackend(FakeBackend):
        def get_batch(self, batch_id: str) -> Mapping[str, Any]:
            return {"id": batch_id, "status": "expired"}

    coordinator = _coordinator(ExpiredBackend(), 2)
    outcomes: list[Any] = [None, None]

    def call(index: int) -> None:
        try:
            outcomes[index] = coordinator.submit_request(_payload(index))
        except BaseException as exc:
            outcomes[index] = exc

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(call, range(2)))

    assert all(isinstance(outcome, BatchError) for outcome in outcomes)
    assert all("expired" in str(outcome) for outcome in outcomes)


def test_a_batch_that_never_completes_times_out() -> None:
    class StuckBackend(FakeBackend):
        def get_batch(self, batch_id: str) -> Mapping[str, Any]:
            return {"id": batch_id, "status": "in_progress"}

    ticks = {"now": 0.0}

    def clock() -> float:
        ticks["now"] += 100.0
        return ticks["now"]

    coordinator = _coordinator(StuckBackend(), 1, max_wait_seconds=300.0, clock=clock)
    with pytest.raises(BatchError, match="did not complete"):
        coordinator.submit_request(_payload(1))


def test_missing_results_are_reported_rather_than_silently_dropped() -> None:
    class ShortBackend(FakeBackend):
        def get_batch(self, batch_id: str) -> Mapping[str, Any]:
            return {
                "id": batch_id,
                "status": "completed",
                "results": [
                    {
                        "custom_id": "organon-0",
                        "response": {"status_code": 200, "body": _body(0)},
                    }
                ],
            }

    coordinator = _coordinator(ShortBackend(), 2)
    outcomes: list[Any] = [None, None]

    def call(index: int) -> None:
        try:
            outcomes[index] = coordinator.submit_request(_payload(index))
        except BaseException as exc:
            outcomes[index] = exc

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(call, range(2)))

    kinds = sorted(type(outcome).__name__ for outcome in outcomes)
    assert kinds == ["BatchError", "dict"]


# --------------------------------------------------------------------------- #
# Client integration
# --------------------------------------------------------------------------- #


def _batching_client(backend: FakeBackend, participants: int) -> OpenRouterClient:
    def transport(method, url, payload, headers, timeout):
        if url.endswith("/models"):
            return HTTPResponse(200, _catalogue(), {})
        raise AssertionError(f"a batched client must not call {url}")

    client = OpenRouterClient(
        api_key="test-key",
        settings=OpenRouterSettings(response_cache=False, sticky_sessions=False),
        transport=transport,
        sleep=lambda _: None,
    )
    client.attach_batch_coordinator(_coordinator(backend, participants))
    return client


def test_a_batched_client_never_touches_the_synchronous_endpoint() -> None:
    backend = FakeBackend()
    client = _batching_client(backend, 2)

    def call(seed: int) -> Any:
        return client.chat(model=MODEL, messages=_messages(), seed=seed)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(call, (1, 2)))

    assert all(result.batched for result in results)
    assert len(backend.batches) == 1
    report = client.cost_report()
    assert report["batched_requests"] == 2
    # Batch tokens bill at half rate, so the billed amount is also the saving.
    assert report["cost_usd"] == pytest.approx(0.002)
    assert report["avoided_usd"] == pytest.approx(0.002)
    assert BATCH_PRICE_MULTIPLIER == 0.5


def test_seed_sweep_batches_turns_across_seeds(tmp_path, monkeypatch) -> None:
    from organon.config import CampaignConfig, ModelConfig, OrganonConfig, PriceConfig
    from organon.openrouter_runner import run_openrouter_seed_sweep
    from test_openrouter import CampaignTransport

    class SweepBackend(FakeBackend):
        """Answers every batched turn with the scripted campaign program."""

        def __init__(self) -> None:
            super().__init__()
            self.scripts: dict[str, CampaignTransport] = {}

        def get_batch(self, batch_id: str) -> Mapping[str, Any]:
            with self.lock:
                batch = next(item for item in self.batches if item["id"] == batch_id)
            results = []
            for request in batch["requests"]:
                # The request seed is deliberately advanced between model turns.
                # custom_id identifies the persistent campaign lane within each
                # synchronized batch and therefore owns the scripted state.
                script = self.scripts.setdefault(
                    request["custom_id"], CampaignTransport()
                )
                response = script(
                    "POST",
                    "/v1/chat/completions",
                    {"messages": request["body"]["messages"]},
                    {},
                    1.0,
                )
                results.append(
                    {
                        "custom_id": request["custom_id"],
                        "response": {"status_code": 200, "body": response.body},
                    }
                )
            return {"id": batch_id, "status": "completed", "results": results}

    config = OrganonConfig(
        prices=PriceConfig(
            token_per_1k=Decimal("1"),
            experiment_run=Decimal("20"),
            instrument_build=Decimal("50"),
        ),
        model=ModelConfig(
            working_context_tokens=8_000, max_completion_tokens=16, temperature=0.0,
            compaction_max_tokens=32, compaction_reasoning_tokens=32
        ),
        campaign=CampaignConfig(
            initial_credits=Decimal("70.020"),
            max_subagents=0,
            universe_seed=321,
            experiment_steps=8,
            checkpoint_fractions=(0.25, 0.75, 1.0),
            scheduled_wipe_fraction=0.75,
            max_turns=5,
        ),
    )
    backend = SweepBackend()

    def transport(method, url, payload, headers, timeout):
        if url.endswith("/models"):
            return HTTPResponse(200, _catalogue(), {})
        raise AssertionError(f"a batched sweep must not call {url}")

    client = OpenRouterClient(
        api_key="test-key",
        settings=OpenRouterSettings(response_cache=False, sticky_sessions=False),
        transport=transport,
        sleep=lambda _: None,
    )
    # This synthetic backend always reports a ten-token prompt.
    monkeypatch.setattr(client, "count_rendered_prompt", lambda payload: 10)
    # The runner installs its own coordinator; give it the fake backend by
    # pointing the client's batch calls at it.
    client.create_batch = backend.create_batch  # type: ignore[method-assign]
    client.get_batch = backend.get_batch  # type: ignore[method-assign]

    report = run_openrouter_seed_sweep(
        tmp_path,
        model=f"{MODEL}:batch",
        seeds=[11, 22],
        config=config,
        client=client,
        max_rounds=5,
        run_baseline=False,
        run_observability_attainment=False,
        poll_interval_seconds=0.001,
        barrier_timeout_seconds=5.0,
    )

    assert report.failed == 0
    assert [entry["status"] for entry in report.entries] == ["completed", "completed"]
    # Each barrier carried both seeds, so every batch held more than one turn.
    assert report.batch["batches"] >= 1
    assert report.batch["mean_batch_size"] > 1.0
    assert report.cost["batched_requests"] == report.batch["requests"]
    written = json.loads(Path(report.report_path).read_text())
    assert written["batched"] is True

    # The sweep is a multi-seed run, so its report carries the same mean and
    # spread aggregate that `--seeds` produces elsewhere.
    assert report.aggregate is not None
    assert report.aggregate.seeds == (11, 22)
    headline = report.aggregate.entrants["model"].headline()
    assert headline.count == 2
    assert headline.minimum <= headline.mean <= headline.maximum
    assert headline.spread == pytest.approx(headline.maximum - headline.minimum)
    assert "baseline" not in report.aggregate.entrants
    aggregated = written["aggregate"]["entrants"]["model"]
    assert aggregated["counts"]["status"] == {"completed": 2}
    assert sorted(aggregated["metrics"]["terminal.rfs"]["by_seed"]) == ["11", "22"]
    assert written["batch_price_multiplier"] == 0.5
    assert written["model"] == MODEL  # the ':batch' suffix is normalised away
