"""Tests of lot 1 (inert transport). Synthetic cases only."""

import numpy as np
import pytest
from scipy.stats import gamma

import spectrochempy as scp
from spectrochempy_kinetics import CSTR
from spectrochempy_kinetics import BedProbe
from spectrochempy_kinetics import CSTRSeries
from spectrochempy_kinetics import Detector
from spectrochempy_kinetics import Feed
from spectrochempy_kinetics import Setup
from spectrochempy_kinetics import TransferLine

Q_ = scp.Quantity
FLOW = Q_(20, "mL/min")  # normal flow
Q_NORMAL = 20e-6 / 60  # m3/s at 0 degC


def step_feed(t_step=10.0, **kwargs):
    return Feed([0.0, t_step], [{"A": 0.0}, {"A": 1e-3}], FLOW, **kwargs)


def tau(volume_ml, temperature_k, reference_k=273.15):
    return volume_ml * 1e-6 / (Q_NORMAL * temperature_k / reference_k)


# ------------------------------------------------------------------ exactness
@pytest.mark.parametrize("n", [1, 3, 10])
def test_tank_chain_matches_gamma_cdf(n):
    t = np.linspace(0, 400, 801)
    setup = Setup(step_feed(), CSTRSeries(n, Q_(2.0, "mL"), Q_(90, "degC")))
    out = setup.simulate(t).outlet.data[:, 0] / 1e-3
    expected = gamma.cdf(t - 10.0, a=n, scale=tau(2.0, 363.15) / n)
    assert np.max(np.abs(out - expected)) < 1e-12


def test_constant_feed_is_steady_everywhere():
    feed = Feed.constant({"A": 0.01, "B": Q_(500, "ppm")}, FLOW)
    setup = Setup(
        feed,
        CSTRSeries(4, Q_(1, "mL"), Q_(300, "K")),
        inlet_line=TransferLine(Q_(1, "mL"), 2, Q_(3, "s")),
        probe=BedProbe(),
        detectors={
            "d": Detector(
                TransferLine(Q_(0.2, "mL"), 3, Q_(5, "s")), cell_volume=Q_(1, "mL")
            )
        },
    )
    res = setup.simulate(np.linspace(0, 100, 11))
    for ds in (
        res.outlet,
        res.probe,
        res.detectors["d"].inlet,
        res.detectors["d"].cell,
    ):
        np.testing.assert_allclose(ds.data, [[0.01, 5e-4]] * 11, rtol=0, atol=1e-15)


# ------------------------------------------------------------------ flow temperature
@pytest.mark.parametrize(
    ("temperature", "reference", "reference_k"),
    [(Q_(90, "degC"), None, 273.15), (Q_(25, "degC"), Q_(20, "degC"), 293.15)],
)
def test_actual_flow_follows_element_temperature(temperature, reference, reference_k):
    t = np.linspace(0, 200, 401)
    setup = Setup(
        step_feed(reference_temperature=reference), CSTR(Q_(1.5, "mL"), temperature)
    )
    out = setup.simulate(t).outlet.data[:, 0] / 1e-3
    T = temperature.to("K").m
    expected = np.where(t >= 10, 1 - np.exp(-(t - 10) / tau(1.5, T, reference_k)), 0.0)
    np.testing.assert_allclose(out, expected, atol=1e-12)


def test_line_default_temperature_is_25_degC():
    line = TransferLine(Q_(1, "mL"))
    assert line._tanks(step_feed())[0] == pytest.approx(1 / tau(1.0, 298.15))


# ------------------------------------------------------------------ time grids
def test_breakpoints_between_output_times():
    feed = Feed.square({"A": 1e-3}, {"A": 0}, period=Q_(60, "s"), flow=FLOW, n_cycles=5)
    setup = Setup(
        feed,
        CSTRSeries(3, Q_(0.5, "mL"), Q_(350, "K")),
        TransferLine(delay=Q_(1.3, "s")),
    )
    coarse = np.arange(0, 300, 7.0)  # never hits a front
    fine = np.union1d(coarse, np.arange(0, 300, 0.1))
    a = setup.simulate(coarse).outlet.data
    b = setup.simulate(fine).outlet.data[np.isin(fine, coarse)]
    np.testing.assert_allclose(a, b, atol=1e-14)


def test_time_units_are_converted():
    setup = Setup(step_feed(), CSTR(Q_(1, "mL"), Q_(300, "K")))
    in_s = setup.simulate(np.linspace(0, 120, 13)).outlet.data
    in_min = setup.simulate(Q_(np.linspace(0, 2, 13), "min")).outlet.data
    np.testing.assert_allclose(in_min, in_s, atol=1e-15)
    # quarter-minute steps: a linear Coord rounds its values (core behaviour)
    in_coord = setup.simulate(scp.Coord(np.linspace(0, 2, 9), units="min")).outlet.data
    np.testing.assert_allclose(
        in_coord, setup.simulate(np.linspace(0, 120, 9)).outlet.data, atol=1e-15
    )


def test_output_dataset_layout():
    feed = Feed.constant({"B": 0.1, "A": 0.2}, FLOW)
    ds = Setup(feed, CSTR(Q_(1, "mL"), 300.0)).simulate([0, 1, 2]).outlet
    assert ds.shape == (3, 2)
    assert list(ds.x.labels) == ["B", "A"]  # order of first appearance
    assert ds.y.units == scp.ur.s


# ------------------------------------------------------------------ zero volumes and delays
def test_zero_volume_line_is_a_pure_delay():
    t = np.linspace(0, 100, 201)
    feed = step_feed()
    with_line = Setup(
        feed, CSTR(Q_(1, "mL"), 300.0), TransferLine(0, delay=Q_(4.5, "s"))
    )
    shifted = Setup(
        Feed([0.0, 14.5], [{"A": 0}, {"A": 1e-3}], FLOW), CSTR(Q_(1, "mL"), 300.0)
    )
    np.testing.assert_allclose(
        with_line.simulate(t).outlet.data, shifted.simulate(t).outlet.data, atol=1e-15
    )


def test_detector_delay_shifts_outlet():
    t = np.arange(0, 200, 0.5)
    setup = Setup(
        step_feed(),
        CSTRSeries(2, Q_(1, "mL"), 300.0),
        detectors={"d": Detector(TransferLine(delay=Q_(7.5, "s")))},
    )
    res = setup.simulate(t)
    inlet = res.detectors["d"].inlet.data
    outlet = res.outlet.data
    np.testing.assert_allclose(inlet[15:], outlet[:-15], atol=1e-14)  # 15 steps = 7.5 s


def test_zero_volume_everywhere_gives_delayed_feed():
    t = np.arange(0, 30, 1.0)
    setup = Setup(
        step_feed(),
        CSTRSeries(1, 0, 300.0),
        TransferLine(delay=Q_(2, "s")),
        detectors={"d": Detector(TransferLine(delay=Q_(3, "s")))},
    )
    res = setup.simulate(t)
    np.testing.assert_allclose(res.outlet.data[:, 0], np.where(t >= 12, 1e-3, 0))
    np.testing.assert_allclose(
        res.detectors["d"].inlet.data[:, 0], np.where(t >= 15, 1e-3, 0)
    )


def test_zero_volume_reactor_with_probe_is_rejected():
    setup = Setup(step_feed(), CSTRSeries(1, 0, 300.0), probe=BedProbe())
    with pytest.raises(ValueError, match="non-zero volume"):
        setup.simulate([0, 1])


# ------------------------------------------------------------------ probe
def test_probe_weights_give_weighted_mean_composition():
    t = np.linspace(0, 100, 51)
    reactor = CSTRSeries(3, Q_(1, "mL"), 300.0)
    last = Setup(step_feed(), reactor, probe=BedProbe([0, 0, 5])).simulate(t)
    np.testing.assert_allclose(last.probe.data, last.outlet.data, atol=1e-15)
    uniform = Setup(step_feed(), reactor, probe=BedProbe()).simulate(t).probe.data
    scaled = (
        Setup(step_feed(), reactor, probe=BedProbe([2, 2, 2])).simulate(t).probe.data
    )
    np.testing.assert_allclose(scaled, uniform, atol=1e-15)


@pytest.mark.parametrize(
    "weights", [[1, -1, 1], [0, 0, 0], [1, np.nan, 1], [[1, 1, 1]]]
)
def test_bad_probe_weights(weights):
    with pytest.raises(ValueError, match="BedProbe weights"):
        BedProbe(weights)


def test_probe_weight_count_must_match_tanks():
    setup = Setup(
        step_feed(), CSTRSeries(3, Q_(1, "mL"), 300.0), probe=BedProbe([1, 1])
    )
    with pytest.raises(ValueError, match="2 weights for 3"):
        setup.simulate([0, 1])


# ------------------------------------------------------------------ initial condition
def test_explicit_initial_fills_tanks_and_delays():
    t = np.linspace(0, 60, 121)
    feed = Feed.constant({"A": 1e-3}, FLOW)
    setup = Setup(feed, CSTR(Q_(1, "mL"), 300.0), TransferLine(delay=Q_(5, "s")))
    out = setup.simulate(t, initial={"A": 0}).outlet.data[:, 0] / 1e-3
    expected = np.where(t >= 5, 1 - np.exp(-(t - 5) / tau(1.0, 300.0)), 0.0)
    np.testing.assert_allclose(out, expected, atol=1e-12)
    np.testing.assert_allclose(
        setup.simulate(t, initial={}).outlet.data[:, 0] / 1e-3, expected, atol=1e-12
    )


def test_detector_with_explicit_initial_matches_serial_rig():
    # line delay commutes with the tanks only if delays also start at x0
    t = np.linspace(0, 80, 161)
    feed = Feed.constant({"A": 1e-3}, FLOW)
    det = Setup(
        feed,
        CSTR(Q_(1, "mL"), 300.0),
        detectors={"d": Detector(TransferLine(delay=Q_(6, "s")))},
    ).simulate(t, initial={"A": 0})
    out = det.outlet.data
    inlet = det.detectors["d"].inlet.data
    np.testing.assert_allclose(inlet[12:], out[:-12], atol=1e-14)
    np.testing.assert_allclose(inlet[:12], 0.0, atol=1e-15)


def test_initial_errors():
    setup = Setup(step_feed(), CSTR(Q_(1, "mL"), 300.0))
    with pytest.raises(ValueError, match="not in the feed"):
        setup.simulate([0, 1], initial={"B": 0.1})
    with pytest.raises(ValueError, match="'steady'"):
        setup.simulate([0, 1], initial="empty")


# ------------------------------------------------------------------ detector results
def test_detector_at_is_exact():
    feed = Feed.square(
        {"A": 1e-3}, {"A": 0}, period=Q_(100, "s"), flow=FLOW, n_cycles=3
    )
    setup = Setup(
        feed,
        CSTRSeries(3, Q_(1, "mL"), 300.0),
        detectors={
            "gc": Detector(
                TransferLine(Q_(0.3, "mL"), 2, Q_(4, "s")), cell_volume=Q_(1, "mL")
            )
        },
    )
    fine = np.arange(0, 300, 0.25)
    res = setup.simulate(fine)
    t_inj = np.array([33.25, 101.5, 250.0])
    idx = np.searchsorted(fine, t_inj)
    gc = res.detectors["gc"]
    np.testing.assert_allclose(gc.at(t_inj).data, gc.inlet.data[idx], atol=1e-14)
    np.testing.assert_allclose(
        gc.at(t_inj, where="cell").data, gc.cell.data[idx], atol=1e-14
    )
    with pytest.raises(ValueError, match="precede"):
        gc.at([-1.0])


def test_detector_without_cell():
    setup = Setup(step_feed(), CSTR(Q_(1, "mL"), 300.0), detectors={"ms": Detector()})
    ms = setup.simulate([0, 20, 40]).detectors["ms"]
    assert ms.cell is None
    with pytest.raises(ValueError, match="no cell"):
        ms.at([20], where="cell")


# ------------------------------------------------------------------ explicit errors
def test_only_tank_rtd_in_lot1():
    with pytest.raises(NotImplementedError, match="only 'tanks'"):
        TransferLine(Q_(1, "mL"), rtd="dispersion")


def test_no_mechanism_in_lot1():
    with pytest.raises(NotImplementedError, match="lot 2"):
        CSTRSeries(3, Q_(1, "mL"), 300.0, mechanism=object())


@pytest.mark.parametrize("n", [0, -1, 2.5, True])
def test_bad_tank_count(n):
    with pytest.raises(ValueError, match="positive integer"):
        CSTRSeries(n, Q_(1, "mL"), 300.0)


def test_bad_units_and_values():
    with pytest.raises(ValueError, match="cannot convert"):
        TransferLine(Q_(1, "s"))
    with pytest.raises(ValueError, match=">= 0"):
        TransferLine(delay=-1)
    with pytest.raises(ValueError, match="cell_volume"):
        Detector(cell_volume=0)
    with pytest.raises(ValueError, match="sum to at most 1"):
        Feed.constant({"A": 0.7, "B": 0.6}, FLOW)
    with pytest.raises(ValueError, match="sorted"):
        Feed([1.0, 0.0], [{"A": 0}, {"A": 0.1}], FLOW)
    with pytest.raises(ValueError, match="flow"):
        Feed.constant({"A": 0.1}, 0)


def test_bad_time_grids():
    setup = Setup(step_feed(), CSTR(Q_(1, "mL"), 300.0))
    for t in ([], [0, 0, 1], [2, 1], [[0, 1]]):
        with pytest.raises(ValueError, match="t must"):
            setup.simulate(t)


def test_square_feed():
    feed = Feed.square(
        {"A": 1e-3}, {"A": 0}, period=Q_(1, "min"), flow=FLOW, n_cycles=2, duty=0.25
    )
    np.testing.assert_allclose(
        feed([-1, 0, 14.9, 15, 59.9, 60, 75, 200])[:, 0],
        [0, 1e-3, 1e-3, 0, 0, 1e-3, 0, 0],
    )


def test_plugin_namespace():
    assert scp.kinetics.Setup is Setup
