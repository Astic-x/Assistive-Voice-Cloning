"""Engine lookup. Engines are imported lazily, so a missing dependency of one
engine never breaks the other (or the DSP/evaluation code)."""
from __future__ import annotations

import importlib
from typing import Callable, Optional

from .base import VoiceEngine

_FACTORIES: dict[str, Callable[[], VoiceEngine]] = {}
_LAZY = {
    "xtts": "python_service.cloning.xtts_engine:XttsEngine",       # Engine A
    "modular": "python_service.cloning.modular_engine:ModularEngine",  # Engine B
}
_CACHE: dict[str, VoiceEngine] = {}


def register_engine(name: str, factory: Callable[[], VoiceEngine]) -> None:
    """Add an engine at runtime (used by tests and for future models)."""
    _FACTORIES[name] = factory
    _CACHE.pop(name, None)


def available_engines() -> list[str]:
    return sorted(set(_LAZY) | set(_FACTORIES))


def get_engine(name: Optional[str] = None) -> VoiceEngine:
    if name is None:
        from python_service import config

        name = config.DEFAULT_ENGINE
    if name in _CACHE:
        return _CACHE[name]
    if name in _FACTORIES:
        engine = _FACTORIES[name]()
    elif name in _LAZY:
        module_path, cls_name = _LAZY[name].split(":")
        engine = getattr(importlib.import_module(module_path), cls_name)()
    else:
        raise ValueError(f"Unknown engine '{name}'. Available: {available_engines()}")
    _CACHE[name] = engine
    return engine
