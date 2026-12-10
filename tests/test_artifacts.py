from __future__ import annotations

import json

import pytest

from organon.artifacts import CampaignArtifacts, TranscriptLogger


def test_campaign_artifact_layout_uses_absolute_paths(tmp_path) -> None:
    paths = CampaignArtifacts.create(tmp_path, "campaign-1")
    assert paths.raw.is_dir()
    assert paths.board.is_dir()
    assert paths.transcripts.is_dir()
    assert all(value.startswith(str(tmp_path.resolve())) for value in paths.scorecard_paths().values())
    with pytest.raises(FileExistsError):
        CampaignArtifacts.create(tmp_path, "campaign-1")


def test_transcript_logger_appends_full_payload(tmp_path) -> None:
    logger = TranscriptLogger(tmp_path)
    logger.append("director", "message", {"role": "assistant", "content": "one"})
    logger.append("director", "usage", {"total_tokens": 12})
    records = [json.loads(line) for line in (tmp_path / "director.jsonl").read_text().splitlines()]
    assert [record["event"] for record in records] == ["message", "usage"]
    assert records[0]["payload"]["content"] == "one"


@pytest.mark.parametrize("identifier", ["../escape", "", "has space", "/absolute"])
def test_artifact_identifiers_are_path_safe(tmp_path, identifier: str) -> None:
    with pytest.raises(ValueError):
        CampaignArtifacts.create(tmp_path, identifier)
