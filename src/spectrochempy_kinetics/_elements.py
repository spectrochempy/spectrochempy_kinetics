"""Rig elements of lot 1: transfer lines, empty reactor, probe and detectors."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field

import numpy as np

from ._units import DEFAULT_LINE_TEMPERATURE
from ._units import is_sequence
from ._units import magnitude
from ._units import nonnegative
from ._units import nonnegative_array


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
    Reactor modelled as stirred tanks in series.

    The tank volumes can be given in three ways:

    - ``CSTRSeries(n, volume, temperature)``: `n` equal tanks sharing the
      total `volume`;
    - ``CSTRSeries(volume=[v1, v2, ...], temperature=T)``: one volume per
      tank;
    - ``CSTRSeries(volume=V, fractions=[f1, f2, ...], temperature=T)``: the
      total `volume` split in proportion to `fractions` (only relative values
      matter).

    Parameters
    ----------
    n : int, optional
        Number of tanks. Inferred from `volume` or `fractions` when they are
        sequences; if given as well, it must match their length.
    volume : Quantity or sequence
        Total gas volume of the reactor, or one volume per tank: a
        ``Quantity`` array, a list of ``Quantity`` or bare numbers. Bare
        numbers are in m3, also in a list: prefer ``Quantity([...], "mL")``.
    temperature : Quantity
        Reactor temperature (K if no units).
    mechanism : None
        Reserved. ``None`` is an empty reactor; mechanisms come in a later lot.
    fractions : array-like, optional
        One positive share of the total `volume` per tank. Not allowed with a
        sequence of volumes.

    Attributes
    ----------
    n : int
        Number of tanks (0 tanks, with `n` unchanged, for a zero volume).
    volumes : Quantity
        Read-only volume of each tank, in mL, in flow order.

    Notes
    -----
    A total volume of 0 with equal tanks gives no tank at all (the reactor
    is a pure pass-through). With per-tank volumes or fractions, every tank
    must have a volume > 0.
    """

    n: int = None
    volume: object = None
    temperature: object = None
    mechanism: object = None
    fractions: object = None

    def __post_init__(self):
        if self.mechanism is not None:
            msg = "reaction mechanisms are not available yet (planned for lot 2)"
            raise NotImplementedError(msg)
        if self.volume is None:
            msg = "CSTRSeries: volume is required"
            raise TypeError(msg)
        if self.temperature is None:
            msg = "CSTRSeries: temperature is required"
            raise TypeError(msg)
        self._temperature = magnitude(self.temperature, "K", "temperature")
        if not np.isfinite(self._temperature) or self._temperature <= 0:
            msg = "temperature must be finite and > 0 K"
            raise ValueError(msg)
        n = None if self.n is None else _check_n(self.n, "CSTRSeries")
        self._volumes = self._resolve_volumes(n)
        self.n = len(self._volumes) if self._volumes.size else n
        self._volume = float(self._volumes.sum())

    def _resolve_volumes(self, n):
        if is_sequence(self.volume):
            if self.fractions is not None:
                msg = "CSTRSeries: give either a list of volumes or fractions, not both"
                raise ValueError(msg)
            volumes = nonnegative_array(self.volume, "m^3", "CSTRSeries: volume")
            label = "volumes"
        else:
            total = nonnegative(self.volume, "m^3", "CSTRSeries: volume")
            if self.fractions is None:
                if n is None:
                    msg = (
                        "CSTRSeries: give the number of tanks n, a list of volumes "
                        "or fractions"
                    )
                    raise TypeError(msg)
                return np.full(n, total / n) if total > 0 else np.array([])
            if not is_sequence(self.fractions):
                msg = (
                    "CSTRSeries: fractions must be a sequence, one share per tank "
                    f"(got {self.fractions!r}; use n for equal tanks)"
                )
                raise TypeError(msg)
            if total == 0:
                msg = (
                    "CSTRSeries: the total volume must be > 0 when fractions are given"
                )
                raise ValueError(msg)
            shares = nonnegative_array(self.fractions, "", "CSTRSeries: fractions")
            volumes = total * shares / shares.sum() if shares.sum() > 0 else shares
            label = "fractions"
        if n is not None and len(volumes) != n:
            msg = f"CSTRSeries: n={n} but {len(volumes)} {label}"
            raise ValueError(msg)
        empty = np.flatnonzero(volumes <= 0)
        if empty.size:
            msg = (
                f"CSTRSeries: every tank needs a volume > 0; {label} at index "
                f"{empty.tolist()} give an empty tank"
            )
            raise ValueError(msg)
        return volumes

    @property
    def volumes(self):
        """Volume of each tank, as a ``Quantity`` in mL."""
        from spectrochempy import Quantity

        return Quantity(self._volumes * 1e6, "mL")

    def _tanks(self, feed):
        q = feed.actual_flow(self._temperature)
        return [q / v for v in self._volumes]


class CSTR(CSTRSeries):
    """A single stirred tank: ``CSTRSeries(1, volume, temperature)``."""

    def __init__(self, volume, temperature, mechanism=None):
        if is_sequence(volume):
            msg = "CSTR takes a single volume; use CSTRSeries for several tanks"
            raise ValueError(msg)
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
