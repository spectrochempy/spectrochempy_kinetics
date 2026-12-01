"""Rig elements of lot 1: transfer lines, empty reactor, probe and detectors."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field

import numpy as np

from ._units import DEFAULT_LINE_TEMPERATURE
from ._units import magnitude
from ._units import nonnegative


def _check_n(n, owner):
    if isinstance(n, bool) or int(n) != n or n < 1:
        msg = f"{owner}: n must be a positive integer, got {n!r}"
        raise ValueError(msg)
    return int(n)


def _tank_rates(feed, volume, n, temperature):
    """Inverse residence times (1/s) of `n` equal tanks sharing `volume` (m3)."""
    if volume == 0:
        return []
    return [feed.actual_flow(temperature) / (volume / n)] * n


@dataclass
class TransferLine:
    """
    Line without reaction: a pure delay followed by `n` stirred tanks.

    Parameters
    ----------
    volume : Quantity, default 0
        Total volume of the tanks (m3 if no units). Zero gives a pure delay.
    n : int, default 1
        Number of equal tanks (N-tank residence-time distribution).
    delay : Quantity, default 0
        Pure delay (s if no units).
    temperature : Quantity, optional
        Gas temperature in the line, used to convert the feed flow to the
        actual volumetric flow. Default 25 degC.
    rtd : str, default "tanks"
        Residence-time distribution. Only ``"tanks"`` in lot 1.
    """

    volume: object = 0.0
    n: int = 1
    delay: object = 0.0
    temperature: object = None
    rtd: str = "tanks"

    def __post_init__(self):
        if self.rtd != "tanks":
            msg = f"rtd={self.rtd!r} is not available yet: only 'tanks' in lot 1"
            raise NotImplementedError(msg)
        self.n = _check_n(self.n, "TransferLine")
        self._volume = nonnegative(self.volume, "m^3", "volume")
        self._delay = nonnegative(self.delay, "s", "delay")
        self._temperature = (
            DEFAULT_LINE_TEMPERATURE
            if self.temperature is None
            else magnitude(self.temperature, "K", "temperature")
        )
        if not np.isfinite(self._temperature) or self._temperature <= 0:
            msg = "temperature must be finite and > 0 K"
            raise ValueError(msg)

    def _tanks(self, feed):
        return _tank_rates(feed, self._volume, self.n, self._temperature)


@dataclass
class CSTRSeries:
    """
    Reactor modelled as `n` equal stirred tanks in series.

    Parameters
    ----------
    n : int
        Number of tanks.
    volume : Quantity
        Total gas volume of the reactor (m3 if no units).
    temperature : Quantity
        Reactor temperature (K if no units).
    mechanism : None
        Reserved. ``None`` is an empty reactor; mechanisms come in a later lot.
    """

    n: int
    volume: object
    temperature: object
    mechanism: object = None

    def __post_init__(self):
        if self.mechanism is not None:
            msg = "reaction mechanisms are not available yet (planned for lot 2)"
            raise NotImplementedError(msg)
        self.n = _check_n(self.n, "CSTRSeries")
        self._volume = nonnegative(self.volume, "m^3", "volume")
        self._temperature = magnitude(self.temperature, "K", "temperature")
        if not np.isfinite(self._temperature) or self._temperature <= 0:
            msg = "temperature must be finite and > 0 K"
            raise ValueError(msg)

    def _tanks(self, feed):
        return _tank_rates(feed, self._volume, self.n, self._temperature)


class CSTR(CSTRSeries):
    """A single stirred tank: ``CSTRSeries(1, volume, temperature)``."""

    def __init__(self, volume, temperature, mechanism=None):
        super().__init__(1, volume, temperature, mechanism)


@dataclass
class BedProbe:
    """
    Spectrometer probing the reactor.

    The composition it sees is the weighted mean of the tank compositions,
    ``sum(w_i x_i) / sum(w_i)``.

    Parameters
    ----------
    weights : array-like, optional
        One non-negative weight per reactor tank (uniform if omitted). Tanks
        with weight 0 are not seen. Only relative values matter for the
        composition seen.
    """

    weights: object = None

    def __post_init__(self):
        if self.weights is not None:
            w = np.asarray(self.weights, dtype=float)
            if (
                w.ndim != 1
                or not np.all(np.isfinite(w))
                or np.any(w < 0)
                or w.sum() <= 0
            ):
                msg = "BedProbe weights must be a 1D sequence of finite values >= 0 with a positive sum"
                raise ValueError(msg)
            self.weights = w

    def _weights(self, n_tanks):
        if n_tanks == 0:
            msg = "BedProbe needs a reactor with a non-zero volume"
            raise ValueError(msg)
        if self.weights is None:
            return np.full(n_tanks, 1.0 / n_tanks)
        if len(self.weights) != n_tanks:
            msg = f"BedProbe: {len(self.weights)} weights for {n_tanks} reactor tanks"
            raise ValueError(msg)
        return self.weights / self.weights.sum()


@dataclass
class Detector:
    """
    Gas measurement point fed by the reactor outlet through its own line.

    Parameters
    ----------
    line : TransferLine, optional
        Sampling line between the reactor outlet and the detector inlet.
    cell_volume : Quantity, optional
        Volume of the measurement cell, modelled as one stirred tank (m3 if no
        units). If given, the composition inside the cell is also computed.
    cell_temperature : Quantity, optional
        Cell temperature. Default 25 degC.
    """

    line: TransferLine = field(default_factory=TransferLine)
    cell_volume: object = None
    cell_temperature: object = None

    def __post_init__(self):
        if not isinstance(self.line, TransferLine):
            msg = "Detector line must be a TransferLine"
            raise TypeError(msg)
        self._cell = None
        if self.cell_volume is not None:
            self._cell = TransferLine(self.cell_volume, 1, 0.0, self.cell_temperature)
            if self._cell._volume == 0:
                msg = "cell_volume must be > 0 (omit it for no cell)"
                raise ValueError(msg)
