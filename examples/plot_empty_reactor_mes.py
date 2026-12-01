"""
Empty reactor under concentration modulation
============================================

A reactor without catalyst is fed with a square wave of a tracer: a valve
switches every 300 s between 1000 ppm of tracer in the carrier and pure
carrier. IR spectra are recorded in the operando reactor cell and in a gas
cell further downstream. With no reaction, the fronts seen in each cell only
reflect transport: delays and mixing volumes.

This example builds the rig with ``scp.kinetics``, compares it with the mean
modulation cycle seen in both cells, and adjusts the transport volumes and
delays.

.. note::
   The data are **synthetic**: transport model plus noise. In addition, the
   tracer front reaching the gas cell was delayed by 23 s by construction,
   while the carrier front was not, to show what linear transport cannot
   describe.
"""

# %%
import numpy as np
from scipy.optimize import least_squares

import spectrochempy as scp

kin = scp.kinetics
Q_ = scp.Quantity

# %%
# Mean modulation cycle
# ---------------------
# The tracer band area, normalised between the two plateaus and averaged over
# 35 cycles, for both cells (blue: reactor cell, orange: gas cell).
# ``scp.read_csv`` reads a single data column, so
# the file is read with NumPy.
data = np.loadtxt("synthetic_mean_cycles.csv", delimiter=",")
period = 600.11  # s; the tracer flows from phase 0 to period / 2
cycles = scp.NDDataset(
    data[:, 1:].T,
    coordset=[
        scp.Coord(labels=["reactor cell", "gas cell"], title="cell"),
        scp.Coord(data[:, 0], title="phase", units="s"),
    ],
    title="normalised band area",
)
_ = cycles.plot()

# %%
# The rig
# -------
# The feed line (pure delay and mixing volume), the reactor (three tanks in
# series at 90 °C) and the gas cell with its sampling line. The probe sees
# the mean composition of the reactor tanks. Flows are normal flows (0 °C,
# 1 atm); each element converts them to its own temperature.
feed = kin.Feed.square(
    {"tracer": Q_(1000, "ppm")},
    {"tracer": 0},
    period=Q_(period, "s"),
    flow=Q_(20, "mL/min"),
    n_cycles=6,
)


def rig(d_in=3.0, v_in=2.0, v_r=1.0, d_line=3.0, v_cell=1.0):
    return kin.Setup(
        feed,
        inlet_line=kin.TransferLine(Q_(v_in, "mL"), n=3, delay=Q_(d_in, "s")),
        reactor=kin.CSTRSeries(3, Q_(v_r, "mL"), Q_(90, "degC")),
        probe=kin.BedProbe(),
        detectors={
            "gas cell": kin.Detector(
                kin.TransferLine(Q_(0.05, "mL"), n=3, delay=Q_(d_line, "s")),
                cell_volume=Q_(v_cell, "mL"),
            )
        },
    )


def mean_cycle(setup):
    """Normalised composition in both cells during the last cycle."""
    t = np.concatenate([[0.0], 5 * period + data[:, 0]])
    res = setup.simulate(t)
    x = [res.probe.data[1:, 0], res.detectors["gas cell"].cell.data[1:, 0]]
    return np.array(x) / 1e-3


# %%
# Adjusting the transport
# -----------------------
# The reactor cell gives the feed line and the reactor volume, using both
# fronts. The gas cell is then adjusted on the carrier front only (second
# half of the cycle). SpectroChemPy cannot yet fit a simulation-based model
# (the shared fitting infrastructure is in progress), so
# ``scipy.optimize.least_squares`` is used directly.
off = data[:, 0] >= period / 2


def reactor_residuals(p):
    return mean_cycle(rig(*p))[0] - data[:, 1]


reactor = least_squares(reactor_residuals, [3.0, 2.0, 1.0], bounds=(0, np.inf))
d_in, v_in, v_r = reactor.x


def gas_residuals(p):
    return (mean_cycle(rig(d_in, v_in, v_r, *p))[1] - data[:, 2])[off]


gas = least_squares(gas_residuals, [3.0, 1.0], bounds=(0, np.inf))
print(f"feed line: delay {d_in:.1f} s, volume {v_in:.2f} mL; reactor {v_r:.2f} mL")
print(f"gas cell: line delay {gas.x[0]:.1f} s, cell volume {gas.x[1]:.2f} mL")

# %%
# Model and data
# --------------
# Data in colour, model as a dashed black line, one figure per cell.
model = cycles.copy()
model.data = mean_cycle(rig(d_in, v_in, v_r, *gas.x))
for i in range(2):
    _ = cycles[i].plot(title=cycles.y.labels[i])
    _ = model[i].plot(clear=False, color="k", ls="--")

# %%
# The reactor cell is reproduced on both fronts. In the gas cell, the model
# fitted on the carrier front predicts the tracer front 23 s too early.
# Linear transport (delays and mixing volumes) is the same for both fronts,
# so it cannot produce such an asymmetry. Retention between the reactor and
# the gas cell, for instance adsorption on the walls of a line, would; it
# needs a surface mechanism, planned in a next stage of ``scp.kinetics``.
