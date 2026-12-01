"""Exact propagation of inert tank chains fed by a piecewise-constant input."""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm


def _chain_matrix(rates):
    rates = np.asarray(rates, dtype=float)
    n = len(rates)
    A = np.diag(-rates)
    A[np.arange(1, n), np.arange(n - 1)] = rates[1:]
    return A


def propagate(rates, feed, delay, t_out, x0):
    """
    Tank compositions of an inert chain, exactly.

    The chain (inverse residence times `rates`, 1/s) is fed by the source
    ``s(t) = x0`` for ``t < t_out[0] + delay`` and ``feed(t - delay)`` after:
    the whole branch, tanks and pure delays, holds `x0` at ``t_out[0]``.
    Because the source is piecewise constant, between events
    ``x(t) = u + expm(A dt) (x(t0) - u)``, with the first input entering the
    first tank only.

    Returns
    -------
    ndarray, shape (n_t, n_tanks, n_species)
    """
    t_out = np.asarray(t_out, dtype=float)
    n = len(rates)
    x0 = np.asarray(x0, dtype=float)
    out = np.empty((len(t_out), n, x0.size))
    if n == 0:
        return out
    A = _chain_matrix(rates)
    t_start, t_end = t_out[0], t_out[-1]
    switch = t_start + delay
    breaks = np.concatenate([[switch], feed.breakpoints + delay])
    breaks = breaks[(breaks > t_start) & (breaks < t_end)]
    events = np.union1d(t_out, breaks)
    is_out = np.isin(events, t_out)

    cache = {}

    def step(dt):
        # Steps closer than 5e-10 s share one matrix: the error, about
        # rate * 5e-10 * |x - u|, is negligible at realistic residence times.
        key = round(dt, 9)
        E = cache.get(key)
        if E is None:
            E = cache[key] = expm(A * dt)
        return E

    def source(t):
        return x0 if t < switch else feed(t - delay)[0]

    x = np.tile(x0, (n, 1))
    out[0] = x
    j = 1
    for t0, t1, keep in zip(events[:-1], events[1:], is_out[1:], strict=True):
        # input constant on [t0, t1); the midpoint avoids round-off at fronts
        u = source(0.5 * (t0 + t1))
        x = u + step(t1 - t0) @ (x - u)
        if keep:
            out[j] = x
            j += 1
    return out
