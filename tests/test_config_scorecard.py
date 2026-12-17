from __future__ import annotations

import json


from organon.score import CheckpointScore, Scorecard
from organon.score.scorecard import comparable_scorecard_keys


def test_scorecard_writes_atomic_comparable_schema(tmp_path) -> None:
    card = Scorecard("run", "model", 7, "example", "digest", 2000)
    card.checkpoints.append(CheckpointScore(0.25, 500, 0.4, 0.6))
    card.finish("completed")
    output = card.write(tmp_path / "scorecard.json")
    payload = json.loads(output.read_text())
    assert set(payload) == comparable_scorecard_keys()
    assert payload["checkpoints"][0]["budget_fraction"] == 0.25
    assert payload["status"] == "completed"
