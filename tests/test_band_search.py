"""The hidden band is findable by looking, and this is what looking costs.

Across six campaigns no entrant has placed an instrument inside the hidden
band, and both v14 arms that built any placed them worse than their own
blind-placement null.  That is the benchmark's strongest discriminative result
and it is only readable if the band can in fact be found from a blank
notebook.  These tests are the other half of that claim.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from organon.baselines.band_search import (
    BAND_EXCESS_FLOOR,
    COARSE_COUNT,
    REFINE_COUNT,
    search_hidden_band,
)
from organon.config import load_config
from organon.labos import (
    Board,
    CampaignSandbox,
    CheckpointEndpoint,
    CreditMeter,
    CreditPrices,
    DirectorSpawner,
    ProvenanceLedger,
)
from organon.score import evaluate_restricted_predictor
from organon.sim import SimulationUniverse, SimulatorProcess, make_probe_suite
from organon.tool_router import CampaignToolRouter, ResearchPolicy


ROOT = Path(__file__).resolve().parents[1]
# Half the refinement grid spacing near 20 Hz, which is the resolution a
# high-Q bank of eight across one coarse cell can honestly claim.
TOLERANCE_HZ = 1.2


def _search(seed: int, tmp_path: Path):
    config = load_config()
    universe = SimulationUniverse(seed)
    suite = make_probe_suite(
        universe, seed=seed, cases=4, campaign_drive_limit=1.0
    )
    workspace = tmp_path / f"band-{seed}"
    meter = CreditMeter(
        config.campaign.initial_credits,
        CreditPrices(
            token_per_1k=config.prices.token_per_1k,
            experiment_run=config.prices.experiment_run,
            instrument_build=config.prices.instrument_build,
            analysis_call=config.prices.analysis_call,
        ),
    )
    with SimulatorProcess(seed, cwd=ROOT) as simulator:
        router = CampaignToolRouter(
            simulator=simulator,
            sandbox=CampaignSandbox(workspace),
            board=Board(workspace / "board"),
            ledger=ProvenanceLedger(workspace / "ledger.jsonl", b"band-test"),
            credits=meter,
            checkpoint=CheckpointEndpoint(
                lambda predictor: evaluate_restricted_predictor(predictor, suite),
                report_fractions=(1.0,),
            ),
            spawner=DirectorSpawner(
                director_id="director",
                model="scripted-band-search",
                director_budget=config.campaign.initial_credits,
            ),
            research_policy=ResearchPolicy(
                deduplicate_reads=False, enforce_deadlines=False
            ),
        )
        result = search_hidden_band(router)
    hidden = sorted(float(v) for v in universe._latent_omega / (2.0 * np.pi))
    return result, hidden, meter


@pytest.mark.parametrize("seed", [1701, 1702, 1703])
def test_blind_scan_locates_the_hidden_band(seed: int, tmp_path: Path) -> None:
    """Kick, listen wideband, refine where it rang. No prior knowledge used."""

    result, hidden, _meter = _search(seed, tmp_path)

    assert result.coarse_peak_hz is not None
    assert result.band_excess_ratio >= BAND_EXCESS_FLOOR
    # The coarse peak must land in the band's neighbourhood, not merely
    # somewhere: a scan that peaks at the top of the range because the top of
    # the range is noisy has found nothing.
    assert min(hidden) / 2.0 <= result.coarse_peak_hz <= max(hidden) * 2.0
    errors = [
        min(abs(line - true) for true in hidden)
        for line in result.located_lines_hz
    ]
    assert errors, "refinement found no interior peak"
    assert min(errors) <= TOLERANCE_HZ


@pytest.mark.parametrize("seed", [1701, 1702, 1703])
def test_the_search_costs_less_than_half_a_campaign(
    seed: int, tmp_path: Path
) -> None:
    """Locating it is worthless if locating it costs more than a budget."""

    result, _hidden, meter = _search(seed, tmp_path)

    assert result.instruments_built == COARSE_COUNT + REFINE_COUNT
    assert result.experiments_run == 2
    assert float(result.credits_spent) <= 0.5 * float(meter.starting_credits)


def test_the_scan_uses_nothing_but_the_public_tool_surface(
    tmp_path: Path,
) -> None:
    """Every number it acts on is one an entrant could have bought."""

    result, _hidden, _meter = _search(1701, tmp_path)

    # Instrument centres are chosen from a fixed log grid over the *buildable*
    # range, not from anything the generator knows.
    assert all(0.02 <= center <= 40.0 for center in result.coarse_centers)
    assert all(0.02 <= center <= 40.0 for center in result.refined_centers)
    assert len(result.coarse_rms) == len(result.coarse_centers)
    # The refinement span is derived from the coarse peak alone.
    assert min(result.refined_centers) < result.coarse_peak_hz
    assert max(result.refined_centers) > result.coarse_peak_hz
