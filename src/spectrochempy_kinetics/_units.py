"""Unit handling: user units in, SI magnitudes inside."""

from __future__ import annotations

import numpy as np

NORMAL_TEMPERATURE = 273.15  # K, reference of normal flows (Ncc/min), 1 atm
DEFAULT_LINE_TEMPERATURE = 298.15  # K, lines and cells without a temperature


def magnitude(value, unit, name):
    """
    Return the magnitude of `value` expressed in `unit`.

    A pint ``Quantity`` (or any object with a ``to`` method) is converted; a
    bare number is read as already expressed in SI (`unit`).
    """
    if value is None:
        return None
    if hasattr(value, "to"):
        try:
            return float(value.to(unit).m)
        except Exception as exc:  # pint DimensionalityError, UndefinedUnitError
            msg = f"{name}: cannot convert {value!r} to {unit}"
            raise ValueError(msg) from exc
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        msg = f"{name}: expected a number or a Quantity, got {value!r}"
        raise TypeError(msg) from exc


def nonnegative(value, unit, name):
    """Magnitude in `unit`, checked finite and >= 0."""
    m = magnitude(value, unit, name)
    if not np.isfinite(m) or m < 0:
        msg = f"{name} must be finite and >= 0, got {value!r}"
        raise ValueError(msg)
    return m


def nonnegative_array(value, unit, name):
    """
    1D float array of magnitudes in `unit`, checked finite and >= 0.

    Accepts a pint ``Quantity`` array, a sequence of ``Quantity`` or bare
    numbers (read as SI `unit`).
    """
    if hasattr(value, "to"):
        values = magnitude_array(value, unit, name)
    else:
        items = list(value)
        if any(is_sequence(v) for v in items):
            msg = f"{name} must be a non-empty 1D sequence, got {value!r}"
            raise ValueError(msg)
        values = np.array([magnitude(v, unit, name) for v in items], dtype=float)
    if values.ndim != 1 or values.size == 0:
        msg = f"{name} must be a non-empty 1D sequence, got {value!r}"
        raise ValueError(msg)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        msg = f"{name} must be finite and >= 0, got {value!r}"
        raise ValueError(msg)
    return values


def magnitude_array(value, unit, name):
    """Magnitudes of a pint ``Quantity`` array converted to `unit`."""
    try:
        return np.atleast_1d(np.asarray(value.to(unit).m, dtype=float))
    except Exception as exc:  # pint DimensionalityError, UndefinedUnitError
        msg = f"{name}: cannot convert {value!r} to {unit}"
        raise ValueError(msg) from exc


def is_sequence(value):
    """True for a list, tuple, array or array-valued ``Quantity``."""
    if isinstance(value, (list, tuple)):
        return True
    return np.ndim(getattr(value, "m", value)) > 0


def time_array(t):
    """
    Return output times as a 1D float array in seconds.

    Accepts an array-like (read as seconds), a pint ``Quantity`` array or a
    SpectroChemPy ``Coord`` (with or without units).
    """
    units = getattr(t, "units", None)
    if hasattr(t, "to") and units is not None:
        try:
            converted = t.to("s")
        except Exception as exc:
            msg = f"t: cannot convert {t!r} to seconds"
            raise ValueError(msg) from exc
        values = getattr(converted, "m", None)
        if values is None:  # Coord
            values = converted.data
    elif hasattr(t, "data") and not isinstance(t, np.ndarray):  # Coord without units
        values = t.data
    else:
        values = t
    values = np.atleast_1d(np.asarray(values, dtype=float))
    if values.ndim != 1 or values.size == 0:
        msg = "t must be a non-empty 1D sequence of times"
        raise ValueError(msg)
    if not np.all(np.isfinite(values)):
        msg = "t must contain finite values only"
        raise ValueError(msg)
    if np.any(np.diff(values) <= 0):
        msg = "t must be strictly increasing"
        raise ValueError(msg)
    return values
