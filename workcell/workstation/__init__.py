"""Workstation backend interfaces and implementations (container and VM)."""

from __future__ import annotations

from .backend import WorkstationBackend, format_inline_output

__all__ = ["WorkstationBackend", "format_inline_output"]
