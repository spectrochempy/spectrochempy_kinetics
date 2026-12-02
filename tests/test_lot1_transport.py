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


# ------------------------------------------------------------------ independent ODE reference
def _chain_rhs(rates, source):
    rates = np.asarray(rates)

    def rhs(t, y):
        x = y.reshape(len(rates), -1)
        upstream = np.vstack([source(t)[None, :], x[:-1]])
        return (rates[:, None] * (upstream - x)).ravel()

    return rhs


def _solve_piecewise(rates, source, breaks, t0, t1, x0):
    """Dense solve_ivp solution of a tank chain, restarted at each break."""
    from scipy.integrate import solve_ivp

    edges = np.unique(np.concatenate([[t0, t1], [b for b in breaks if t0 < b < t1]]))
    y = np.tile(x0, len(rates))
    pieces = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        sol = solve_ivp(
            _chain_rhs(rates, source),
            (a, b),
            y,
            method="DOP853",
            rtol=1e-12,
            atol=1e-16,
            dense_output=True,
        )
        pieces.append((a, b, sol.sol))
        y = sol.y[:, -1]

    def evaluate(t):
        for a, b, f in pieces:
            if a <= t <= b:
                return f(t).reshape(len(rates), -1)
        raise ValueError(t)

    return evaluate


def test_rig_matches_serial_ode_reference():
    # non-zero start, explicit initial state, two species, tanks everywhere
    feed = Feed(
        [0.0, 10.0, 40.0, 70.0],
        [
            {"A": 0.0, "B": 0.01},
            {"A": 2e-3, "B": 0.0},
            {"A": 5e-4},
            {"A": 1e-3, "B": 0.02},
        ],
        FLOW,
    )
    inlet = TransferLine(Q_(0.6, "mL"), 2, Q_(1.5, "s"))
    reactor = CSTRSeries(3, Q_(0.9, "mL"), Q_(360, "K"))
    det = Detector(
        TransferLine(Q_(0.4, "mL"), 2, Q_(4.0, "s"), Q_(320, "K")),
        cell_volume=Q_(0.8, "mL"),
        cell_temperature=Q_(330, "K"),
    )
    probe = BedProbe([1, 2, 3])
    t = np.linspace(3.0, 120.0, 118)
    x0 = np.array([1e-3, 5e-3])
    res = Setup(feed, reactor, inlet, probe, {"d": det}).simulate(
        t, initial={"A": 1e-3, "B": 5e-3}
    )

    t0, d_in, d_l = t[0], 1.5, 4.0
    up_rates = inlet._tanks(feed) + reactor._tanks(feed)

    def s1(tt):
        return x0 if tt < t0 + d_in else feed(tt - d_in)[0]

    up = _solve_piecewise(
        up_rates, s1, [t0 + d_in, *(feed.breakpoints + d_in)], t0, t[-1], x0
    )
    X = np.array([up(tt) for tt in t])
    np.testing.assert_allclose(res.outlet.data, X[:, -1], atol=1e-12)
    expected_probe = np.average(
        X[:, 2:], axis=1, weights=[1, 2, 3]
    )  # skips 2 inlet tanks
    np.testing.assert_allclose(res.probe.data, expected_probe, atol=1e-12)

    down_rates = det.line._tanks(feed) + det._cell._tanks(feed)

    def s2(tt):
        return x0 if tt < t0 + d_l else up(tt - d_l)[-1]

    breaks2 = [t0 + d_l, t0 + d_in + d_l, *(feed.breakpoints + d_in + d_l)]
    down = _solve_piecewise(down_rates, s2, breaks2, t0, t[-1], x0)
    Y = np.array([down(tt) for tt in t])
    np.testing.assert_allclose(res.detectors["d"].inlet.data, Y[:, -2], atol=1e-11)
    np.testing.assert_allclose(res.detectors["d"].cell.data, Y[:, -1], atol=1e-11)
    t_inj = np.array([17.3, 55.55, 101.0])
    np.testing.assert_allclose(
        res.detectors["d"].at(t_inj).data,
        np.array([down(tt)[-2] for tt in t_inj]),
        atol=1e-11,
    )


def test_unitless_coord_is_read_as_seconds():
    setup = Setup(step_feed(), CSTR(Q_(1, "mL"), 300.0))
    a = setup.simulate(scp.Coord(np.linspace(0, 120, 9))).outlet.data
    b = setup.simulate(np.linspace(0, 120, 9)).outlet.data
    np.testing.assert_allclose(a, b, atol=1e-15)


@pytest.mark.parametrize("ref", [0, -5, np.nan])
def test_bad_reference_temperature(ref):
    with pytest.raises(ValueError, match="reference_temperature"):
        Feed.constant({"A": 0.1}, FLOW, reference_temperature=ref)


def test_nan_inputs_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        Feed.constant({"A": np.nan}, FLOW)
    with pytest.raises(ValueError, match="finite and > 0 K"):
        CSTR(Q_(1, "mL"), np.nan)
    with pytest.raises(ValueError, match="finite and > 0 K"):
        TransferLine(Q_(1, "mL"), temperature=np.nan)
    with pytest.raises(ValueError, match="finite and > 0 K"):
        Detector(cell_volume=Q_(1, "mL"), cell_temperature=np.nan)


# --------------------------------------------------------------- tank volumes
SANDWICH_ML = [0.0116, 0.0212, 0.0267, 0.0294, 0.0306, 0.0306, 0.0294, 0.0267, 0.0328]


def test_cstrseries_equal_tanks_unchanged():
    reactor = CSTRSeries(4, Q_(2.0, "mL"), 300.0)
    assert reactor.n == 4
    np.testing.assert_allclose(reactor.volumes.to("mL").m, [0.5] * 4)


@pytest.mark.parametrize(
    "volume",
    [
        Q_(SANDWICH_ML, "mL"),
        [Q_(v, "mL") for v in SANDWICH_ML],
        [v * 1e-6 for v in SANDWICH_ML],  # bare numbers are m3
    ],
)
def test_cstrseries_list_of_volumes(volume):
    reactor = CSTRSeries(volume=volume, temperature=Q_(90, "degC"))
    assert reactor.n == 9
    np.testing.assert_allclose(reactor.volumes.to("mL").m, SANDWICH_ML)


def test_cstrseries_fractions_of_total():
    reactor = CSTRSeries(volume=Q_(3, "mL"), fractions=[1, 2, 3], temperature=300.0)
    assert reactor.n == 3
    np.testing.assert_allclose(reactor.volumes.to("mL").m, [0.5, 1.0, 1.5])
    same = CSTRSeries(3, Q_(3, "mL"), 300.0, fractions=[0.1, 0.2, 0.3])
    np.testing.assert_allclose(same.volumes.m, reactor.volumes.m)


def test_cstrseries_equal_fractions_match_equal_tanks():
    t = np.linspace(0, 20, 81)
    equal = Setup(step_feed(), CSTRSeries(3, Q_(1, "mL"), 300.0)).simulate(t)
    shares = Setup(
        step_feed(),
        CSTRSeries(volume=Q_(1, "mL"), fractions=[2, 2, 2], temperature=300.0),
    ).simulate(t)
    np.testing.assert_allclose(shares.outlet.data, equal.outlet.data)


def test_cstrseries_unequal_tanks_match_ode():
    """Unequal tanks against an independent ODE solution of the same series.

    The outlet of a linear series does not depend on the tank order, so the
    probe (non-uniform weights) and every tank are checked as well.
    """
    from scipy.integrate import solve_ivp

    volumes_ml = np.array([0.2, 0.5, 0.3])
    weights = np.array([1.0, 2.0, 5.0])
    temperature = 350.0
    feed = step_feed(t_step=2.0)
    reactor = CSTRSeries(volume=Q_(volumes_ml, "mL"), temperature=temperature)
    t = np.linspace(0, 10, 41)
    result = Setup(feed, reactor, probe=BedProbe(weights)).simulate(t)
    rates = feed.actual_flow(temperature) / (volumes_ml * 1e-6)

    def rhs(time, x):
        inlet = np.concatenate([[feed(np.array([time]))[0, 0]], x[:-1]])
        return rates * (inlet - x)

    ref = solve_ivp(
        rhs, (0, 10), np.zeros(3), t_eval=t, rtol=1e-10, atol=1e-12, max_step=0.01
    )
    np.testing.assert_allclose(result.outlet.data[:, 0], ref.y[-1], atol=1e-6)
    probe_ref = ref.y.T @ weights / weights.sum()
    np.testing.assert_allclose(result.probe.data[:, 0], probe_ref, atol=1e-6)

    reversed_reactor = CSTRSeries(
        volume=Q_(volumes_ml[::-1], "mL"), temperature=temperature
    )
    reversed_result = Setup(feed, reversed_reactor, probe=BedProbe(weights)).simulate(t)
    np.testing.assert_allclose(
        reversed_result.outlet.data, result.outlet.data, atol=1e-9
    )
    change = np.abs(reversed_result.probe.data - result.probe.data).max()
    assert change > 0.01 * result.probe.data.max()


def test_cstrseries_n_stays_an_int():
    assert type(CSTRSeries(3.0, 0, 300.0).n) is int
    assert type(CSTRSeries(np.int64(3), Q_(1, "mL"), 300.0).n) is int
    assert type(CSTRSeries(volume=Q_([1, 2], "mL"), temperature=300.0).n) is int


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"volume": Q_(1, "mL"), "temperature": 300.0}, TypeError, "number of tanks"),
        ({"n": 3, "temperature": 300.0}, TypeError, "volume is required"),
        ({"n": 3, "volume": Q_(1, "mL")}, TypeError, "temperature is required"),
        (
            {"n": 2, "volume": Q_([1, 2, 3], "mL"), "temperature": 300.0},
            ValueError,
            "n=2 but 3 volumes",
        ),
        (
            {"volume": Q_([1, 2], "mL"), "fractions": [1, 1], "temperature": 300.0},
            ValueError,
            "not both",
        ),
        (
            {"volume": Q_([1, 0], "mL"), "temperature": 300.0},
            ValueError,
            r"volumes at index \[1\]",
        ),
        ({"volume": Q_([1, -1], "mL"), "temperature": 300.0}, ValueError, ">= 0"),
        ({"volume": Q_([1, np.nan], "mL"), "temperature": 300.0}, ValueError, ">= 0"),
        ({"volume": Q_([1, 2], "s"), "temperature": 300.0}, ValueError, "convert"),
        ({"volume": [], "temperature": 300.0}, ValueError, "non-empty 1D"),
        (
            {"volume": [[1e-6, 2e-6], [3e-6, 4e-6]], "temperature": 300.0},
            ValueError,
            "non-empty 1D",
        ),
        (
            {"volume": Q_([[1, 2], [3, 4]], "mL"), "temperature": 300.0},
            ValueError,
            "non-empty 1D",
        ),
        (
            {"volume": Q_(1, "mL"), "fractions": [1, 0], "temperature": 300.0},
            ValueError,
            r"fractions at index \[1\]",
        ),
        (
            {"volume": Q_(1, "mL"), "fractions": [1, -1], "temperature": 300.0},
            ValueError,
            ">= 0",
        ),
        (
            {"volume": Q_(1, "mL"), "fractions": 3, "temperature": 300.0},
            TypeError,
            "must be a sequence",
        ),
        (
            {"volume": 0, "fractions": [1, 1], "temperature": 300.0},
            ValueError,
            "total volume must be > 0",
        ),
        (
            {"n": 3, "volume": Q_(1, "mL"), "fractions": [1, 1], "temperature": 300.0},
            ValueError,
            "n=3 but 2 fractions",
        ),
    ],
)
def test_cstrseries_invalid_volumes(kwargs, error, match):
    with pytest.raises(error, match=match):
        CSTRSeries(**kwargs)


def test_cstr_rejects_several_volumes():
    with pytest.raises(ValueError, match="use CSTRSeries"):
        CSTR(Q_([1, 2], "mL"), 300.0)


def test_bedprobe_weights_with_unequal_tanks():
    reactor = CSTRSeries(volume=Q_([0.1, 0.4], "mL"), temperature=300.0)
    t = np.linspace(0, 5, 21)
    res = Setup(
        step_feed(t_step=1.0), reactor, probe=BedProbe(reactor.volumes.m)
    ).simulate(t)
    assert res.probe.shape == (21, 1)
    with pytest.raises(ValueError, match="2 reactor tanks"):
        Setup(step_feed(), reactor, probe=BedProbe([1, 1, 1])).simulate(t)
