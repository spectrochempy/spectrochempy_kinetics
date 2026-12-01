"""Inlet feed: piecewise-constant composition and constant molar flow."""

from __future__ import annotations

import numpy as np

from ._units import NORMAL_TEMPERATURE
from ._units import magnitude


class Feed:
    """
    Inlet composition (piecewise constant in time) and molar flow.

    Parameters
    ----------
    times : array-like or Quantity, shape (n_segments,)
        Start time of each segment (s if no units). The first segment also
        holds before ``times[0]``.
    compositions : list of dict
        Mole fraction of each tracked species in each segment, as numbers or
        dimensionless quantities (e.g. ``Quantity(1000, "ppm")``). The carrier
        gas is implicit; a species missing from a segment has fraction 0.
    flow : Quantity
        Volumetric flow at `reference_temperature` and 1 atm (m3/s if no
        units).
    reference_temperature : Quantity, optional
        Temperature at which `flow` is given. Default 0 degC, i.e. normal flow
        (Ncc/min). Use ``Quantity(20, "degC")`` for standard flows referred to
        20 degC.
    """

    def __init__(self, times, compositions, flow, reference_temperature=None):
        if hasattr(times, "to"):
            times = times.to("s").m
        times = np.atleast_1d(np.asarray(times, dtype=float))
        compositions = list(compositions)
        if times.ndim != 1 or len(times) != len(compositions) or len(times) == 0:
            msg = "times and compositions must be non-empty and of the same length"
            raise ValueError(msg)
        if not np.all(np.isfinite(times)) or np.any(np.diff(times) < 0):
            msg = "times must be finite and sorted"
            raise ValueError(msg)
        species = []
        for comp in compositions:
            for name in comp:
                if name not in species:
                    species.append(name)
        if not species:
            msg = "the feed must track at least one species"
            raise ValueError(msg)
        values = np.array(
            [
                [
                    magnitude(c.get(s, 0.0), "dimensionless", f"fraction of {s}")
                    for s in species
                ]
                for c in compositions
            ]
        )
        if (
            not np.all(np.isfinite(values))
            or np.any(values < 0)
            or np.any(values.sum(axis=1) > 1 + 1e-12)
        ):
            msg = "mole fractions must be finite, >= 0 and sum to at most 1 in each segment"
            raise ValueError(msg)
        self.species = species
        self.times = times
        self.values = values
        self.flow = magnitude(flow, "m^3/s", "flow")
        if not np.isfinite(self.flow) or self.flow <= 0:
            msg = f"flow must be finite and > 0, got {flow!r}"
            raise ValueError(msg)
        self.reference_temperature = (
            NORMAL_TEMPERATURE
            if reference_temperature is None
            else magnitude(reference_temperature, "K", "reference_temperature")
        )
        if (
            not np.isfinite(self.reference_temperature)
            or self.reference_temperature <= 0
        ):
            msg = "reference_temperature must be finite and > 0 K"
            raise ValueError(msg)

    def __repr__(self):
        return (
            f"Feed(species={self.species}, segments={len(self.times)}, "
            f"flow={self.flow:.4g} m3/s at {self.reference_temperature:.2f} K)"
        )

    # ------------------------------------------------------------------ constructors
    @classmethod
    def constant(cls, composition, flow, **kwargs):
        """Constant feed."""
        return cls([0.0], [composition], flow, **kwargs)

    @classmethod
    def from_switches(cls, times, states, high, low, flow, **kwargs):
        """
        Feed from a valve log.

        ``states[i]`` true means composition `high` from ``times[i]``, false
        means `low`.
        """
        comps = [high if s else low for s in np.asarray(states, dtype=bool)]
        return cls(times, comps, flow, **kwargs)

    @classmethod
    def square(cls, high, low, period, flow, n_cycles, duty=0.5, start=0.0, **kwargs):
        """
        Square wave: `high` from `start` during ``duty * period``, then `low`.

        `low` also holds before `start`.
        """
        P = magnitude(period, "s", "period")
        t0 = magnitude(start, "s", "start")
        if P <= 0 or not 0 < duty < 1 or int(n_cycles) != n_cycles or n_cycles < 1:
            msg = "period must be > 0, 0 < duty < 1 and n_cycles a positive integer"
            raise ValueError(msg)
        n = int(n_cycles)
        on = t0 + np.arange(n) * P
        times = np.concatenate(
            [[t0 - P], np.ravel(np.column_stack([on, on + duty * P]))]
        )
        states = np.concatenate([[False], np.tile([True, False], n)])
        return cls.from_switches(times, states, high, low, flow, **kwargs)

    # ------------------------------------------------------------------ evaluation
    @property
    def breakpoints(self):
        """Times (s) at which the composition may jump."""
        return self.times[1:]

    def __call__(self, t):
        """Composition at times `t` (s), shape (n_t, n_species)."""
        i = np.searchsorted(self.times, np.atleast_1d(t), side="right") - 1
        return self.values[np.clip(i, 0, None)]

    def actual_flow(self, temperature):
        """Volumetric flow (m3/s) at `temperature` (K), ideal gas, 1 atm."""
        return self.flow * temperature / self.reference_temperature
