"""Dispatch and lifecycle verification package for Latent Dynamics Bench (legacy v1)."""

from __future__ import annotations

from organon.dispatch.runner import (
    C5Result,
    DispatchConfig,
    build_v1_organon_config,
    dispatch_draw,
    run_c5_lifecycle,
)

__all__ = [
    "C5Result",
    "DispatchConfig",
    "build_v1_organon_config",
    "dispatch_draw",
    "run_c5_lifecycle",
]
