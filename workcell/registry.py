"""Dynamic world registry so the engine never statically imports any world."""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
from pathlib import Path
from typing import Callable

from .world_api import WorldPlugin


WORLD_ENTRY_POINT_GROUP = "workcell.worlds"

_BUILTIN_WORLD_PATHS: dict[str, str] = {
    "bioreactor": "workcell.worlds.bioreactor.plugin:BioreactorWorldPlugin",
    "bioprocess": "workcell.worlds.bioreactor.plugin:BioreactorWorldPlugin",
    "aldervale": "workcell.worlds.bioreactor.plugin:BioreactorWorldPlugin",
}

_REGISTERED_FACTORIES: dict[str, Callable[[], WorldPlugin]] = {}
_REGISTERED_PATHS: dict[str, str] = {}


def _builtin_spec_available(spec: str) -> bool:
    """Return True if a built-in ``module:attr`` target exists without importing it."""
    mod_name = spec.split(":", 1)[0]
    parts = mod_name.split(".")
    if len(parts) >= 3 and parts[0] == "workcell" and parts[1] == "worlds":
        world_dir = Path(__file__).resolve().parent / "worlds" / parts[2]
        if not world_dir.is_dir():
            return False
        if len(parts) >= 4:
            mod_file = world_dir.joinpath(*parts[3:]).with_suffix(".py")
            mod_pkg = world_dir.joinpath(*parts[3:], "__init__.py")
            return mod_file.is_file() or mod_pkg.is_file()
        return True
    try:
        return importlib.util.find_spec(parts[0]) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def _load_spec(spec: str) -> WorldPlugin:
    """Import and instantiate a ``module:attr`` world plugin specification."""
    mod_name, attr_name = spec.split(":", 1)
    module = importlib.import_module(mod_name)
    obj = getattr(module, attr_name)
    return obj() if callable(obj) else obj


def _discover_entry_points() -> dict[str, importlib.metadata.EntryPoint]:
    """Discover external world plug-ins via ``workcell.worlds`` entry points."""
    discovered: dict[str, importlib.metadata.EntryPoint] = {}
    for ep in importlib.metadata.entry_points(group=WORLD_ENTRY_POINT_GROUP):
        key = str(ep.name).strip().lower()
        spec = str(ep.value)
        if spec.startswith("workcell.worlds.") and not _builtin_spec_available(spec):
            continue
        if key and key not in discovered:
            discovered[key] = ep
    return discovered


def discover_entry_point_worlds() -> dict[str, str]:
    """Return discovered ``workcell.worlds`` entry-point names mapped to ``module:attr`` specs."""
    return {name: str(ep.value) for name, ep in sorted(_discover_entry_points().items())}


def register_world(world_id: str, factory: Callable[[], WorldPlugin] | str) -> None:
    """Register a world plugin factory or ``module:attr`` import path."""
    key = world_id.strip().lower()
    if not key:
        raise ValueError("world_id must be non-empty")
    if isinstance(factory, str):
        _REGISTERED_FACTORIES.pop(key, None)
        _REGISTERED_PATHS[key] = factory
    else:
        _REGISTERED_PATHS.pop(key, None)
        _REGISTERED_FACTORIES[key] = factory


def list_registered_worlds() -> tuple[str, ...]:
    """Return sorted registered world identifiers (available built-ins, explicit, and entry points)."""
    available_builtins = {
        key for key, spec in _BUILTIN_WORLD_PATHS.items() if _builtin_spec_available(spec)
    }
    entry_point_keys = set(_discover_entry_points())
    return tuple(
        sorted(available_builtins | set(_REGISTERED_PATHS) | set(_REGISTERED_FACTORIES) | entry_point_keys)
    )


def load_world(world_id: str) -> WorldPlugin:
    """Load a ``WorldPlugin`` instance dynamically by name, entry point, or ``module:attr`` spec.

    Resolution order:
    1. Explicit runtime registrations via :func:`register_world`.
    2. Packaged built-in worlds in ``_BUILTIN_WORLD_PATHS`` (lazy-loaded only when present on disk).
    3. Installed ``workcell.worlds`` entry points (e.g., from ``ldb-sealed-worlds``).
    4. Direct ``module:attr`` specification string.
    """
    key = world_id.strip().lower()
    if key in _REGISTERED_FACTORIES:
        return _REGISTERED_FACTORIES[key]()
    if key in _REGISTERED_PATHS:
        return _load_spec(_REGISTERED_PATHS[key])
    spec = _BUILTIN_WORLD_PATHS.get(key)
    if spec is not None and _builtin_spec_available(spec):
        return _load_spec(spec)
    eps = _discover_entry_points()
    if key in eps:
        obj = eps[key].load()
        return obj() if callable(obj) else obj
    if ":" in world_id:
        return _load_spec(world_id)
    known = ", ".join(list_registered_worlds())
    raise KeyError(f"unknown world {world_id!r}; available: {known}")


__all__ = [
    "WORLD_ENTRY_POINT_GROUP",
    "discover_entry_point_worlds",
    "list_registered_worlds",
    "load_world",
    "register_world",
]
