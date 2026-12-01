# ruff: noqa: PLC0415 — defer imports to keep plugin discovery lightweight
"""
spectrochempy-kinetics — reactor models for SpectroChemPy (experimental prototype).

Lot 1, inert transport: :class:`Feed`, :class:`TransferLine`,
:class:`CSTRSeries` / :class:`CSTR` (empty reactor), :class:`BedProbe`,
:class:`Detector` and :class:`Setup`. All names are provisional.
"""

from __future__ import annotations

from spectrochempy.api.plugins import CORE_PLUGIN_API_VERSION
from spectrochempy.api.plugins import PluginCapability
from spectrochempy.api.plugins import SpectroChemPyPlugin

_PUBLIC = {
    "Feed": "._feed",
    "TransferLine": "._elements",
    "CSTRSeries": "._elements",
    "CSTR": "._elements",
    "BedProbe": "._elements",
    "Detector": "._elements",
    "Setup": "._setup",
    "SimulationResult": "._setup",
    "DetectorResult": "._setup",
}

__all__ = [*sorted(_PUBLIC), "KineticsPlugin"]


def __getattr__(name: str):
    module = _PUBLIC.get(name)
    if module is None:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)
    import importlib

    return getattr(importlib.import_module(module, __name__), name)


def __dir__() -> list[str]:
    return list(__all__)


class KineticsPlugin(SpectroChemPyPlugin):
    """Reactor-model plugin (experimental)."""

    name = "kinetics"
    version = "0.0.1.dev0"
    description = (
        "Reactor models: feeds, transfer lines, stirred tanks, probes and detectors"
    )
    spectrochempy_min_version = "1.4.0"
    PLUGIN_API_VERSION = CORE_PLUGIN_API_VERSION
    capabilities = [PluginCapability.SIMULATION]

    def register_simulations(self) -> list[dict]:
        return []
