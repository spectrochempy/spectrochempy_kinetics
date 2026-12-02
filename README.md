# spectrochempy-kinetics (prototype, lot 1)

Experimental prototype of the reactor-model plugin described in the
SpectroChemPy maintainer RFC *Kinetic simulation and reactor models*
(status `PROPOSED`). Lot 1 covers inert transport only: no mechanism.

All public names are provisional and not yet approved. Bare numbers are read as SI, so a bare temperature is in kelvin: prefer `Quantity(90, "degC")`.

```python
import numpy as np
import spectrochempy as scp

kin = scp.kinetics
Q_ = scp.Quantity

feed = kin.Feed.square({"tracer": Q_(1000, "ppm")}, {"tracer": 0},
                       period=Q_(600.11, "s"), flow=Q_(20, "mL/min"), n_cycles=36)
setup = kin.Setup(
    feed,
    inlet_line=kin.TransferLine(Q_(2.1, "mL"), n=3, delay=Q_(2.9, "s")),
    reactor=kin.CSTRSeries(3, Q_(0.9, "mL"), Q_(90, "degC")),
    probe=kin.BedProbe(),
    detectors={"gas_cell": kin.Detector(kin.TransferLine(Q_(0.05, "mL"), 3, Q_(2.7, "s")),
                                        cell_volume=Q_(1.1, "mL"))},
)
res = setup.simulate(Q_(np.arange(0, 6 * 600.11, 1.0), "s"))
res.outlet, res.probe, res.detectors["gas_cell"].inlet, res.detectors["gas_cell"].cell
```

The tests and the example use synthetic data only.

## Choices made in the prototype (to be approved)

- `initial="steady"` (default): the whole rig, tanks and pure delays, holds
  the feed composition at `t[0]`. `initial={...}` gives another composition.
  Holding the delays too keeps the detector shortcut (delays commuting with
  tanks) exact.
- `CSTRSeries` volumes: `CSTRSeries(n, V, T)` gives `n` equal tanks;
  `CSTRSeries(volume=[v1, v2, ...], temperature=T)` one volume per tank
  (e.g. from the cell geometry); `CSTRSeries(volume=V, fractions=[...],
  temperature=T)` splits `V` in proportion to the fractions. `.volumes`
  returns the tank volumes in mL.
- `BedProbe` returns the composition seen, `sum(w x) / sum(w)`; weights are
  relative. Pure spectra come later.
- `DetectorResult` has `.inlet`, `.cell` and `.at(t, where=...)`, computed
  exactly at any times (GC injections), not interpolated.
- No fitting helper: the example calls `scipy.optimize.least_squares`
  until the shared core fitting infrastructure (RFC D3.1) can take a
  simulation-based model.
- Species keep their order of first appearance in the feed.

## Frictions found (SpectroChemPy core)

- `scp.read_csv` reads only the first data column of a multi-column file
  (warning since #1974); the example reads its CSV with NumPy.
- A `Coord` built from non-round values is rounded (e.g. `linspace(0, 2, 13)`
  minutes become 0.167 min = 10.02 s). The plugin builds its time axes with
  `rounding=False`, but a rounded `Coord` given as `t` is used as it is.
- `Optimize` cannot fit a simulation-based model on several datasets (D3.1).

## Tests

    python -m pytest tests     # synthetic cases only
