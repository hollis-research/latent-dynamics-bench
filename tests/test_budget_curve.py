from decimal import Decimal


from organon.labos.credits import CreditMeter, CreditPrices


def test_uncapped_meter_keeps_finite_reservations_and_native_token_accounting():
    meter = CreditMeter(None, CreditPrices(token_per_1k=Decimal(1000)))
    estimate = meter.reserve(agent_id="director", amount=64_000)
    meter.settle_tokens(estimate, total_tokens=32_010, prompt_tokens=10, completion_tokens=32_000,
                        reasoning_tokens=31_200)
    snapshot = meter.snapshot()
    assert snapshot["starting_credits"] is snapshot["available"] is snapshot["remaining"] is None
    assert snapshot["spent"] == "32000"
    assert snapshot["token_usage"]["reported_reasoning_tokens"] == 31_200
    assert not meter.exhausted
