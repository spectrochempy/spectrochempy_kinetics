"""Assembly of the rig and simulation results."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._elements import BedProbe
from ._elements import CSTRSeries
from ._elements import Detector
from ._elements import TransferLine
from ._engine import propagate
from ._feed import Feed
from ._units import time_array


def _dataset(t, data, species, title):
    import spectrochempy as scp  # noqa: PLC0415

    ds = scp.NDDataset(np.asarray(data), title=title)
    ds.set_coordset(
        y=scp.Coord(t, title="time", units="s", rounding=False),
        x=scp.Coord(labels=list(species), title="species"),
    )
    return ds


class DetectorResult:
    """
    Composition at a detector inlet and, if the detector has a cell, inside it.

    Attributes
    ----------
    inlet : NDDataset
        Mole fractions at the detector inlet (time x species).
    cell : NDDataset or None
        Mole fractions inside the cell (time x species), if `cell_volume` was
        given.
    """

    def __init__(self, inlet, cell, evaluate):
        self.inlet = inlet
        self.cell = cell
        self._evaluate = evaluate

    def at(self, t, where="inlet"):
        """
        Composition at other times, computed exactly (not interpolated).

        Parameters
        ----------
        t : array-like, Quantity or Coord
            Times, not earlier than the start of the simulation.
        where : {"inlet", "cell"}
        """
        if where not in ("inlet", "cell"):
            msg = "where must be 'inlet' or 'cell'"
            raise ValueError(msg)
        if where == "cell" and self.cell is None:
            msg = "this detector has no cell volume"
            raise ValueError(msg)
        return self._evaluate(time_array(t), where)

    def __repr__(self):
        cell = None if self.cell is None else self.cell.shape
        return f"DetectorResult(inlet={self.inlet.shape}, cell={cell})"


@dataclass
class SimulationResult:
    """
    Result of :meth:`Setup.simulate`.

    Attributes
    ----------
    outlet : NDDataset
        Mole fractions at the reactor outlet (time x species).
    probe : NDDataset or None
        Mole fractions seen by the `BedProbe` (time x species).
    detectors : dict of DetectorResult
    """

    outlet: object
    probe: object
    detectors: dict


class Setup:
    """
    Experimental rig: feed, inlet line, reactor, probe and detectors.

    Parameters
    ----------
    feed : Feed
    reactor : CSTRSeries
    inlet_line : TransferLine, optional
        Line between the feed switching valve and the reactor.
    probe : BedProbe, optional
        Spectrometer probing the reactor.
    detectors : dict of Detector, optional
        Gas measurement points after the reactor, each with its own line.

    Notes
    -----
    Transport is inert and linear and the feed is piecewise constant, so the
    tank compositions are computed exactly between breakpoints. For inert
    transport at constant flow, pure delays commute with the tanks; each
    detector branch is therefore computed as one chain fed by the feed delayed
    by the sum of its delays. This no longer holds once a mechanism is present.
    """

    def __init__(self, feed, reactor, inlet_line=None, probe=None, detectors=None):
        if not isinstance(feed, Feed):
            msg = "feed must be a Feed"
            raise TypeError(msg)
        if not isinstance(reactor, CSTRSeries):
            msg = "reactor must be a CSTRSeries or a CSTR"
            raise TypeError(msg)
        inlet_line = TransferLine() if inlet_line is None else inlet_line
        if not isinstance(inlet_line, TransferLine):
            msg = "inlet_line must be a TransferLine"
            raise TypeError(msg)
        if probe is not None and not isinstance(probe, BedProbe):
            msg = "probe must be a BedProbe"
            raise TypeError(msg)
        detectors = dict(detectors or {})
        for name, det in detectors.items():
            if not isinstance(det, Detector):
                msg = f"detector {name!r} must be a Detector"
                raise TypeError(msg)
        self.feed = feed
        self.reactor = reactor
        self.inlet_line = inlet_line
        self.probe = probe
        self.detectors = detectors

    def __repr__(self):
        return (
            f"Setup(feed={self.feed!r}, inlet_line={self.inlet_line!r}, "
            f"reactor={self.reactor!r}, probe={self.probe!r}, detectors={list(self.detectors)})"
        )

    # ------------------------------------------------------------------ helpers
    def _initial(self, initial, t0):
        f = self.feed
        if isinstance(initial, str):
            if initial != "steady":
                msg = "initial must be 'steady' or a dict of mole fractions"
                raise ValueError(msg)
            return f(t0)[0]
        unknown = set(initial) - set(f.species)
        if unknown:
            msg = f"initial: species not in the feed: {sorted(unknown)}"
            raise ValueError(msg)
        x0 = np.zeros(len(f.species))
        if not initial:
            return x0
        tmp = Feed([0.0], [initial], 1.0)  # reuse fraction validation
        for s, v in zip(tmp.species, tmp.values[0], strict=True):
            x0[f.species.index(s)] = v
        return x0

    def _branch(self, extra_rates, extra_delay, t, x0):
        f = self.feed
        rates = self.inlet_line._tanks(f) + self.reactor._tanks(f) + extra_rates
        return propagate(rates, f, self.inlet_line._delay + extra_delay, t, x0)

    def _detector(self, det, t, x0):
        """Detector inlet and cell compositions, shape (n_t, n_species) each."""
        f = self.feed
        line, cell = det.line._tanks(f), (det._cell._tanks(f) if det._cell else [])
        delay = det.line._delay
        Y = self._branch(line + cell, delay, t, x0)
        n_up = Y.shape[1] - len(cell)
        if n_up > 0:
            inlet = Y[:, n_up - 1]
        else:  # pure delays only upstream of the cell
            total = self.inlet_line._delay + delay
            inlet = np.where((t < t[0] + total)[:, None], x0, f(t - total))
        return inlet, (Y[:, -1] if cell else None)

    # ------------------------------------------------------------------ public
    def simulate(self, t, initial="steady"):
        """
        Simulate the rig on the output times `t`.

        Parameters
        ----------
        t : array-like, Quantity or Coord
            Strictly increasing output times (s if no units).
        initial : "steady" or dict, default "steady"
            Composition held by the whole rig (tanks and pure delays) at
            ``t[0]``. ``"steady"`` uses the feed composition at ``t[0]``; a
            dict gives mole fractions (missing species are 0). Feed switches
            before ``t[0]`` are ignored: for a periodic feed, start ``t`` a few
            cycles early or discard the first cycles.

        Returns
        -------
        SimulationResult
        """
        f = self.feed
        t = time_array(t)
        x0 = self._initial(initial, t[0])
        X = self._branch([], 0.0, t, x0)
        n_in = len(self.inlet_line._tanks(f))
        if X.shape[1]:
            outlet = X[:, -1]
        else:
            d = self.inlet_line._delay
            outlet = np.where((t < t[0] + d)[:, None], x0, f(t - d))

        probe = None
        if self.probe is not None:
            w = self.probe._weights(X.shape[1] - n_in)
            seen = np.einsum("tns,n->ts", X[:, n_in:], w)
            probe = _dataset(t, seen, f.species, "mole fraction seen by the probe")

        detectors = {}
        for name, det in self.detectors.items():
            inlet, cell = self._detector(det, t, x0)

            def evaluate(t_new, where, det=det, name=name):
                if t_new[0] < t[0]:
                    msg = "at(): times must not precede the start of the simulation"
                    raise ValueError(msg)
                grid = t_new if t_new[0] == t[0] else np.concatenate([[t[0]], t_new])
                values = self._detector(det, grid, x0)[0 if where == "inlet" else 1]
                values = values[len(grid) - len(t_new) :]
                return _dataset(
                    t_new, values, f.species, f"mole fraction at {name} {where}"
                )

            detectors[name] = DetectorResult(
                _dataset(t, inlet, f.species, f"mole fraction at {name} inlet"),
                None
                if cell is None
                else _dataset(t, cell, f.species, f"mole fraction in {name} cell"),
                evaluate,
            )

        return SimulationResult(
            _dataset(t, outlet, f.species, "mole fraction at reactor outlet"),
            probe,
            detectors,
        )
