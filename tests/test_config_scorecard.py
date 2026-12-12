from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256

import pytest

from organon.campaign import campaign_disclosure

from organon.config import load_config
from organon.score import CheckpointScore, Scorecard
from organon.score.scorecard import comparable_scorecard_keys


def test_default_config_is_stable() -> None:
    first = load_config()
    second = load_config()
    assert first.digest == second.digest
    assert first.campaign.initial_credits == 2000
    assert first.campaign.dev_predictor_deadline_fraction == 0.10
    assert first.campaign.dev_instrument_deadline_fraction == 0.25
    assert first.campaign.dev_max_stalled_turns == 3
    assert first.immutable_charter_path.is_file()


def test_v02_requires_neutral_disclosure_and_fingerprints_its_charter():
    default = load_config()
    v02 = replace(default, campaign=replace(default.campaign, protocol_version="v0.2"))
    assert v02.condition_name == "neutral-v16"
    assert v02.canonical_dict()["immutable_charter_sha256"] == sha256(
        v02.effective_charter_path.read_bytes()
    ).hexdigest()
    with pytest.raises(ValueError, match="requires the neutral condition"):
        replace(v02, condition="prompted-v15")


def test_neutral_changes_only_the_authorized_v15_sentences() -> None:
    neutral = campaign_disclosure(load_config())
    prompted = campaign_disclosure(load_config(condition="prompted-v15"))
    assert neutral["condition"] == "neutral-v16"
    assert prompted["condition"] == "prompted-v15"
    # Pin the v17.4 charter, role briefing, and complete delivered tool surface.
    assert sha256(load_config().immutable_charter_path.read_bytes()).hexdigest() == (
        "fcc29411f7aac095d263ebe7e1d9f3c31187107e5541bca7589a59ca8fe8c9ca"
    )
    assert sha256(prompted["director_prompt"].encode()).hexdigest() == (
        "60ece30df8797a92ca4adea945fa5fc8b93010a1a86e30b6620418c9eadb240e"
    )
    assert prompted["condition_digest"] == (
        "9375a3d8d93b935f29bf593ce8b29f14b9380b84ed2e1ad943f28509ff0aeea9"
    )
    assert prompted["prompt_digest"] == (
        "53a8d8566d7825314df3e4d2e4368d275186684557f69157c97db2cf88394910"
    )
    assert neutral["immutable_charter"] == prompted["immutable_charter"].replace(
        "A submission can be replaced at any time at no cost, so submit as soon as\n"
        "  you have anything, and resubmit as it improves. ",
        "A submission can be replaced any number of times at no cost.\n  ",
    )
    assert neutral["director_prompt"] == prompted["director_prompt"].replace(
        "Submit early and resubmit whenever the organization's current model improves - a "
        "submission can always be replaced, and there is no penalty for replacing one.",
        "A submission can be replaced any number of times at no cost.",
    ).replace(
        "Do not declare the director complete while spendable credits remain; early completion "
        "makes the required fixed-budget trajectory incomplete.",
        "If all agents finish before the director's scheduled wipe and budget and rounds remain, "
        "the harness wipes the director's context and opens a bounded window to restate the "
        "result. The director receives the charter layers and its saved handoff, if present. "
        "The campaign records unspent credits.",
    )
    shared_sentence = (
        "During a post-declaration restatement window the only available tools are "
        "list_files, read_file and read_csv for the organization's saved files, "
        "read_board, read_predictions, verify_ledger, campaign_status, submit_predictor "
        "and finish, which closes the window."
    )
    for disclosure in (neutral, prompted):
        assert disclosure["director_prompt"].count(shared_sentence) == 1
        assert disclosure["substrate_version"] == "v17.4"
    assert neutral["condition_digest"] != prompted["condition_digest"]
    assert load_config().digest != load_config(condition="prompted-v15").digest


def test_disclosure_uses_actual_wipe_policy_and_preserves_dev_and_custom_charters(tmp_path) -> None:
    config = load_config()
    no_wipe = replace(config, campaign=replace(config.campaign, post_declaration_wipe=False))
    assert campaign_disclosure(no_wipe)["director_prompt"].endswith(
        "When all agents finish, the campaign ends and records unspent credits."
    )
    dev = campaign_disclosure(config, "dev")
    assert sha256(dev["director_prompt"].encode()).hexdigest() == (
        "6d6cd4f1cc8cce2baeb0a67332115c3f47f79321e05eb951061223cc9f5aea79"
    )
    prompted = campaign_disclosure(load_config(condition="prompted-v15"))
    for key in ("immutable_charter", "director_tools_digest", "coworker_tools_digest", "missing_predictor_guidance"):
        assert dev[key] == prompted[key]
    custom_path = tmp_path / "charter.md"
    custom_path.write_text("Custom charter\n")
    custom = replace(config, immutable_charter_path=custom_path)
    assert campaign_disclosure(custom)["condition"] == "custom"
    assert campaign_disclosure(custom)["immutable_charter"] == "Custom charter"
    with pytest.raises(ValueError, match="shipped immutable charter"):
        replace(custom, condition="neutral-v16")
    profile = tmp_path / "study.toml"
    profile.write_text('condition = "prompted-v15"\n')
    assert load_config(profile).condition_name == "prompted-v15"
    assert load_config(profile, condition="neutral-v16").condition_name == "neutral-v16"


def test_vllm_run_profile_selects_metered_transport(tmp_path) -> None:
    from organon.labos.local_client import local_client
    from organon.labos.vllm import VLLMClient

    profile = tmp_path / "vllm.toml"
    profile.write_text('[model]\ntransport = "vllm"\nworking_context_tokens = 51200\n')
    config = load_config(profile)
    assert isinstance(local_client(config.model), VLLMClient)
    assert config.canonical_dict()["model"]["transport"] == "vllm"
    assert "transport" not in load_config().canonical_dict()["model"]


def test_config_digest_depends_on_charter_content_not_checkout_path(tmp_path) -> None:
    first_path = tmp_path / "one" / "charter.md"
    second_path = tmp_path / "two" / "charter.md"
    first_path.parent.mkdir()
    second_path.parent.mkdir()
    first_path.write_text("same charter\n")
    second_path.write_text("same charter\n")
    config = load_config()
    assert replace(config, immutable_charter_path=first_path).digest == replace(
        config, immutable_charter_path=second_path
    ).digest
    second_path.write_text("changed charter\n")
    assert replace(config, immutable_charter_path=first_path).digest != replace(
        config, immutable_charter_path=second_path
    ).digest


def test_scorecard_writes_atomic_comparable_schema(tmp_path) -> None:
    card = Scorecard("run", "model", 7, "example", "digest", 2000)
    card.checkpoints.append(CheckpointScore(0.25, 500, 0.4, 0.6))
    card.finish("completed")
    output = card.write(tmp_path / "scorecard.json")
    payload = json.loads(output.read_text())
    assert set(payload) == comparable_scorecard_keys()
    assert payload["checkpoints"][0]["budget_fraction"] == 0.25
    assert payload["status"] == "completed"
