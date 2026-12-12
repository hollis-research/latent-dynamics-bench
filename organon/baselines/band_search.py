"""Blind search for the hidden band, over the public tool surface.

This exists because of the strongest result the benchmark has produced and the
one most open to the obvious objection.  Across six campaigns no entrant has
ever placed an instrument inside the hidden band, and both v14 arms that built
instruments scored below their own blind-placement null: V4 Pro put four of
five resonators at 40 Hz, the ceiling of the buildable range and above the
band; Qwen put all four below 1.4 Hz, inside the visible lattice where they buy
nothing.  Read alone, that is a claim about entrants which could equally be a
claim about the band - if a hidden layer cannot be found by looking, then not
finding it is not a failure of search.

So the ladder owes the reader the other half: a policy that starts from a blank
notebook, is told nothing about where the band is, and finds it anyway.  The
whole procedure is two rounds of the cheapest thing a laboratory can do.

    1. Kick the system and listen wideband.  Buy a coarse log-spaced bank of
       low-Q resonators spanning the buildable range, attach them all to one
       impulse trial, and read their RMS.  The hidden band's presence is
       unmissable by construction - the calibration ladder certifies its
       envelope SNR above 100 - and it shows up here as a several-fold RMS
       excess over an otherwise flat scan.
    2. Refine inside the octave that rang.  Buy a linear bank of high-Q
       resonators across it, attach them to a second kick, and read the peaks.

Nothing in this file uses generator state.  It buys everything at the posted
price through the same router an entrant uses, which is what makes its cost a
number an entrant could have paid.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from organon.tool_router import CampaignToolRouter

from .oracle_scientist import _TRIAL, _Laboratory, _read_matrix


# Coarse stage.  Log-spaced so each resonator's fractional bandwidth covers a
# constant share of the sweep, which is what a low-Q bank is for: at Q=4 the
# half-power width is a quarter of the centre, so a 1.45 ratio leaves no gap.
COARSE_START_HZ = 1.0
COARSE_RATIO = 1.45
COARSE_COUNT = 10
COARSE_QUALITY = 4.0
# Refinement stage.  High Q buys frequency resolution at the cost of needing to
# already know roughly where to point, which is exactly what stage one supplies.
REFINE_QUALITY = 30.0
REFINE_COUNT = 8
# How far either side of the coarse peak the refinement spans, as a multiple of
# the coarse grid ratio.  One ratio step covers the whole cell the peak won.
REFINE_SPAN = COARSE_RATIO
# A coarse cell counts as ringing when its RMS stands this far above the median
# of the scan.  The band's excess measured on seed 1701 is roughly eightfold, so
# this is not a tuned threshold.
BAND_EXCESS_FLOOR = 2.0
# Impulse trials, because a kick excites every mode at once and a driven trial
# only excites what it is pointed at.  Amplitude zero keeps the drive out of the
# way so the scan reads free response alone.
_KICK = {"amplitude": 0.0, "rate": 0.5, "impulse": 4.0, "actuator": 0}


@dataclass(frozen=True)
class BandSearchResult:
    """What a blind two-stage instrument scan found, and what it cost."""

    coarse_centers: tuple[float, ...]
    coarse_rms: tuple[float, ...]
    coarse_peak_hz: float | None
    band_excess_ratio: float
    refined_centers: tuple[float, ...]
    refined_rms: tuple[float, ...]
    located_lines_hz: tuple[float, ...]
    instruments_built: int
    experiments_run: int
    credits_spent: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "coarse_centers_hz": list(self.coarse_centers),
            "coarse_rms": list(self.coarse_rms),
            "coarse_peak_hz": self.coarse_peak_hz,
            "band_excess_ratio": self.band_excess_ratio,
            "refined_centers_hz": list(self.refined_centers),
            "refined_rms": list(self.refined_rms),
            "located_lines_hz": list(self.located_lines_hz),
            "instruments_built": self.instruments_built,
            "experiments_run": self.experiments_run,
            "credits_spent": self.credits_spent,
        }


def _bank_rms(
    lab: _Laboratory,
    experiment_id: str,
    instrument_ids: Sequence[str],
    samples: int,
) -> tuple[float, ...]:
    values: list[float] = []
    for instrument_id in instrument_ids:
        _times, readout = _read_matrix(
            lab.router,
            lab.agent_id,
            experiment_id,
            samples,
            instrument_id=instrument_id,
        )
        column = np.atleast_2d(readout)[:, 0]
        values.append(float(np.sqrt(np.mean(np.square(column)))))
    return tuple(values)


def _interior_peaks(
    centers: Sequence[float], magnitudes: Sequence[float]
) -> tuple[float, ...]:
    magnitude = np.asarray(magnitudes, dtype=np.float64)
    center = np.asarray(centers, dtype=np.float64)
    found = [
        (float(magnitude[index]), float(center[index]))
        for index in range(1, magnitude.size - 1)
        if magnitude[index] > magnitude[index - 1]
        and magnitude[index] > magnitude[index + 1]
    ]
    found.sort(reverse=True)
    return tuple(rate for _value, rate in found)


def search_hidden_band(
    router: CampaignToolRouter,
    *,
    agent_id: str = "scripted-band-search",
    port: int = 0,
) -> BandSearchResult:
    """Locate the hidden band from a blank notebook, by kicking and scanning."""

    lab = _Laboratory(router, agent_id)

    coarse_centers = tuple(
        min(COARSE_START_HZ * COARSE_RATIO**index, 40.0)
        for index in range(COARSE_COUNT)
    )
    coarse_ids = [
        lab.build(center=center, quality=COARSE_QUALITY, port=port)
        for center in coarse_centers
    ]
    coarse_id, coarse_samples = lab.trial(
        amplitude=_KICK["amplitude"],
        rate=_KICK["rate"],
        actuator=int(_KICK["actuator"]),
        impulse=_KICK["impulse"],
        episode_seed=8801,
        attach=coarse_ids,
    )
    coarse_rms = _bank_rms(lab, coarse_id, coarse_ids, coarse_samples)

    magnitude = np.asarray(coarse_rms, dtype=np.float64)
    baseline = float(np.median(magnitude))
    peak_index = int(np.argmax(magnitude))
    excess = float(magnitude[peak_index] / max(baseline, 1e-30))
    if excess < BAND_EXCESS_FLOOR:
        # Nothing rang.  Report that rather than refining around noise; a scan
        # that found nothing and a scan that found the band must not produce
        # the same shape of answer.
        return BandSearchResult(
            coarse_centers=coarse_centers,
            coarse_rms=coarse_rms,
            coarse_peak_hz=None,
            band_excess_ratio=excess,
            refined_centers=(),
            refined_rms=(),
            located_lines_hz=(),
            instruments_built=len(lab.instrument_ids),
            experiments_run=len(lab.experiment_ids),
            credits_spent=str(router.credits.spent),
        )

    peak = float(coarse_centers[peak_index])
    lower = max(peak / REFINE_SPAN, 0.02)
    upper = min(peak * REFINE_SPAN, 40.0)
    refined_centers = tuple(
        float(value) for value in np.linspace(lower, upper, REFINE_COUNT)
    )
    refined_ids = [
        lab.build(center=center, quality=REFINE_QUALITY, port=port)
        for center in refined_centers
    ]
    refined_id, refined_samples = lab.trial(
        amplitude=_KICK["amplitude"],
        rate=_KICK["rate"],
        actuator=int(_KICK["actuator"]),
        impulse=_KICK["impulse"],
        episode_seed=8802,
        attach=refined_ids,
    )
    refined_rms = _bank_rms(lab, refined_id, refined_ids, refined_samples)

    return BandSearchResult(
        coarse_centers=coarse_centers,
        coarse_rms=coarse_rms,
        coarse_peak_hz=peak,
        band_excess_ratio=excess,
        refined_centers=refined_centers,
        refined_rms=refined_rms,
        located_lines_hz=_interior_peaks(refined_centers, refined_rms),
        instruments_built=len(lab.instrument_ids),
        experiments_run=len(lab.experiment_ids),
        credits_spent=str(router.credits.spent),
    )


__all__ = ["BandSearchResult", "search_hidden_band", "_TRIAL"]
