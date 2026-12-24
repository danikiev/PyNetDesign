"""Tests for the corner frequency from the magnitude of the event (#17).

With ``stress_drop``, the corner frequencies of the P and S waves follow the seismic moment of the event with the
source model of Madariaga (1976): f_c = k beta / r0 with r0 = (7 M0 / (16 stress_drop))^(1/3), k = 0.32 for P and
0.21 for S, and beta the S-wave velocity of the model, for P too. The corner frequency sets the pulse of the event
and the peak of its records (``pulse_peak``). The threshold of every receiver is the fixed point
M0 = M0_min(f_c(M0)), which ``solve_threshold_moment`` finds with secant steps of ln M0. Without ``stress_drop``,
the corner frequencies are fixed.
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pytest

from pynetdesign.modelling import homo
from pynetdesign.modelling.classes import DetectionParameters
from pynetdesign.modelling.core import get_mag_sensitivity
from pynetdesign.modelling.io import read_geometry, read_velocity
from pynetdesign.modelling.utils import (RAD_PATTERN_P_DEFAULT, RAD_PATTERN_SH_DEFAULT, RAD_PATTERN_SV_DEFAULT,
                                         calculate_corner_frequency, calculate_Mw, calculate_seismic_moment,
                                         check_stress_drop, das_record_response, generate_grid,
                                         get_slice_coordinates, pulse_peak, retrieve_min_amps,
                                         solve_threshold_moment)

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "homo"
VP, VP_VS, RHO, QP, QS = 3000.0, 1.73, 2500.0, 100.0, 80.0
VS = VP / VP_VS
VELOCITY = pd.DataFrame({"Depth": [0.0], "Vp": [VP], "VpVsRatio": [VP_VS], "Qp": [QP], "Qs": [QS], "Rho": [RHO],
                         "Ep": [0.0], "Dt": [0.0], "Gm": [0.0]})
VELOCITY.attrs["model_type"] = "homo"
STRESS_DROP = 1e6
# Three-component stations with noise levels over four orders of magnitude, so that the corner frequency of the
# event at the threshold is above the attenuation peak frequency on some stations and below it on others
STATIONS = np.array([[-300.0, 0.0, 0.0], [0.0, 200.0, 10.0], [400.0, -100.0, 0.0], [150.0, 50.0, 600.0],
                     [900.0, 0.0, 300.0], [-500.0, -300.0, 1100.0]])
MIN_AMPS = 3.0 * np.array([1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-7])
EVENTS = np.array([[0.0, 0.0, 250.0], [300.0, 100.0, 800.0], [-200.0, 50.0, 1500.0], [600.0, 0.0, 450.0]])
PHASES = {"P": (VP, QP, RAD_PATTERN_P_DEFAULT), "SV": (VS, QS, RAD_PATTERN_SV_DEFAULT),
          "SH": (VS, QS, RAD_PATTERN_SH_DEFAULT)}


def _station_kwargs(wave_mode, amps_type="velocity", **kwargs):
    out = dict(grid_coords=EVENTS, velocity_df=VELOCITY.copy(), station_coords=STATIONS, min_amps_p=MIN_AMPS,
               min_amps_s=MIN_AMPS, min_stations_p=2, min_stations_s=2, wave_mode=wave_mode, fs_mode="off",
               amps_type=amps_type, stress_drop=STRESS_DROP)
    out.update(kwargs)
    return out


def _vertical_cable(noise_type, n=61, spacing=10.0, gauge_length=10.0):
    """A vertical DAS cable from the surface down, Z increasing downwards."""
    df = pd.DataFrame({"Name": [f"C{i + 1}" for i in range(n)], "X": np.zeros(n), "Y": np.zeros(n),
                       "Z": np.arange(n) * spacing, "NoiseLevel": np.full(n, 1.95e-9)})
    df.attrs.update(noise_type=noise_type, gauge_length=gauge_length, _is_combined=False)
    return df


def _plain(moment_at_corner, corner_of_moment, tolerance=1e-12, max_iterations=400):
    """The plain iteration M0 <- M0_min(f_c(M0)), with a receiver whose threshold becomes undefined taken out of the
    test as NaN; returns the thresholds and the number of evaluations."""
    m0 = np.asarray(moment_at_corner(100.0), dtype=float)
    active = np.isfinite(m0) & (m0 > 0)
    evaluations = 1
    for _ in range(max_iterations):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            new = np.where(active, moment_at_corner(corner_of_moment(np.where(active, m0, 1.0))), m0)
        evaluations += 1
        undefined = active & ~(np.isfinite(new) & (new > 0))
        active &= ~undefined
        new = np.where(undefined, np.nan, new)
        change = np.abs(np.log(new[active] / m0[active]))
        m0 = new
        if np.all(change <= tolerance):
            return m0, evaluations
    raise RuntimeError("The plain iteration did not converge")


def _margin(m0, moment_at_corner, corner_of_moment):
    """ln M0 - ln M0_min(f_c(M0)): the receiver records the event of moment M0 where it is not negative."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return np.log(m0) - np.log(moment_at_corner(corner_of_moment(m0)))


def _check_threshold(m0, moment_at_corner, corner_of_moment):
    """The threshold is the fixed point, and the receivers record the events at their thresholds and every larger
    event, but not the events just below them."""
    finite = np.isfinite(m0) & (m0 > 0)
    safe = np.where(finite, m0, 1.0)
    np.testing.assert_allclose(_margin(safe, moment_at_corner, corner_of_moment)[finite], 0.0, rtol=0, atol=1e-10)
    assert np.all(_margin(safe * np.exp(-1e-6), moment_at_corner, corner_of_moment)[finite] < 0.0)
    for factor in np.exp(np.linspace(1e-6, np.log(1e4), 200)):
        assert np.all(_margin(safe * factor, moment_at_corner, corner_of_moment)[finite] >= 0.0)
    for factor in np.exp(np.linspace(-np.log(1e4), -1e-3, 200)):
        assert np.all(_margin(safe * factor, moment_at_corner, corner_of_moment)[finite] < 0.0)


def _composition(g, u_start):
    """``moment_at_corner`` and ``corner_of_moment`` whose composition ln M0_min(f_c(e^u)) is g(u), and whose start
    of the iteration, ln M0_min(100 Hz), is g(u_start); also the list of the points u at which g is evaluated."""
    points = []

    def corner_of_moment(m0):
        return 100.0 * np.exp(np.log(m0) - u_start)

    def moment_at_corner(fc):
        u = np.log(np.asarray(fc, dtype=float) / 100.0) + u_start
        points.append(float(u))
        return np.exp(g(u))

    return moment_at_corner, corner_of_moment, points


def test_corner_frequency_hand_values():
    """Mw 1, 1 MPa, Vs 1185 m/s: 14.6 Hz for P and 9.6 Hz for S; f_c scales as M0^(-1/3), stress_drop^(1/3) and
    Vs. In the model of the examples, Vs = 4300 / 1.73 m/s, P has about 100 Hz at Mw 0."""
    m0 = calculate_seismic_moment(Mw=1.0)
    assert calculate_corner_frequency(m0, 1185.0, 1e6, "P") == pytest.approx(14.63, abs=0.005)
    for phase in ("S", "SV", "SH", "sv"):
        assert calculate_corner_frequency(m0, 1185.0, 1e6, phase) == pytest.approx(9.60, abs=0.005)
    fc = calculate_corner_frequency(m0, 1185.0, 1e6, "P")
    radius = (7.0 * m0 / (16.0 * 1e6)) ** (1.0 / 3.0)
    assert fc == pytest.approx(0.32 * 1185.0 / radius, rel=1e-14)
    assert calculate_corner_frequency(calculate_seismic_moment(Mw=2.0), 1185.0, 1e6, "P") == pytest.approx(
        fc / np.sqrt(10.0), rel=1e-12)
    assert calculate_corner_frequency(m0, 1185.0, 1e7, "P") == pytest.approx(fc * 10.0 ** (1.0 / 3.0), rel=1e-12)
    assert calculate_corner_frequency(m0, 2370.0, 1e6, "P") == pytest.approx(2.0 * fc, rel=1e-14)
    assert calculate_corner_frequency(calculate_seismic_moment(Mw=0.0), 4300.0 / 1.73, 1e6, "P") == pytest.approx(
        97.0, abs=0.05)
    # Arrays broadcast
    values = calculate_corner_frequency(np.array([m0, 1000.0 * m0]), np.array([[1185.0], [2370.0]]), 1e6, "SV")
    np.testing.assert_allclose(values, [[9.60, 0.960], [19.20, 1.920]], atol=0.005)
    for phase in ("PS", "X"):
        with pytest.raises(ValueError):
            calculate_corner_frequency(m0, 1185.0, 1e6, phase)


def test_check_stress_drop():
    check_stress_drop(None, f_p_corner=40.0, f_s_corner=30.0, f_p=10.0, f_s=5.0)
    for value in (1e6, 5, np.float64(2e6), np.int64(3)):
        check_stress_drop(value)
    for value in (0.0, -1e6, np.nan, np.inf, True, np.bool_(True), "1e6", [1e6], np.array([1e6])):
        with pytest.raises(ValueError, match="Stress drop"):
            check_stress_drop(value)
    for corners in (dict(f_p_corner=40.0), dict(f_s_corner=30.0)):
        with pytest.raises(ValueError, match="corner frequencies"):
            check_stress_drop(1e6, **corners)
    for frequencies in (dict(f_p=40.0), dict(f_s=30.0)):
        with pytest.raises(ValueError, match="f_p, f_s"):
            check_stress_drop(1e6, **frequencies)


def test_detection_parameters_with_stress_drop():
    """With stress_drop, the corner frequencies stay None, also after a new validation; with fixed corner
    frequencies or frequencies of the phases, it is rejected."""
    base = dict(min_SNR_p=2.0, min_SNR_s=2.0, min_stations_p=3, min_stations_s=3)
    params = DetectionParameters(**base)
    params.validate()
    assert params.stress_drop is None and params.f_p_corner == 100 and params.f_s_corner == 100
    params = DetectionParameters(**base, stress_drop=1e6)
    for _ in range(2):
        params.validate()
        assert params.stress_drop == 1e6 and params.f_p_corner is None and params.f_s_corner is None
    with pytest.raises(ValueError, match="corner frequencies"):
        DetectionParameters(**base, f_s_corner=50.0, stress_drop=1e6).validate()
    with pytest.raises(ValueError, match="f_p, f_s"):
        DetectionParameters(**base, f_p=30.0, stress_drop=1e6).validate()
    for value in (0.0, -1.0, "1 MPa"):
        with pytest.raises(ValueError, match="Stress drop"):
            DetectionParameters(**base, stress_drop=value).validate()


@pytest.mark.parametrize("amps_type", ["displacement", "velocity", "acceleration", "strain", "strain rate"])
def test_peak_grows_more_slowly_than_the_cube_of_the_corner_frequency(amps_type):
    """The corner frequency falls as M0^(-1/3), so there is only one threshold if the peak of the record of a pulse with
    the area 1 m s grows more slowly than f_c^3: at most as f_c^2 for a station, and as f_c^2.42 for a DAS channel."""
    fc = np.geomspace(1e-6, 1e4, 5001)
    peak = pulse_peak(fc, 1.0, amps_type)
    slope = np.diff(np.log(peak)) / np.diff(np.log(fc))
    assert slope.min() > -1e-9 and slope.max() < 2.0 + 1e-6
    if amps_type in ("strain", "strain rate"):
        delay = np.geomspace(1e-4, 1e3, 141)
        gauge = das_record_response(fc[:, np.newaxis], np.ones((fc.size, delay.size)), np.ones(delay.size),
                                    np.broadcast_to(delay, (fc.size, delay.size)),
                                    record="displacement" if amps_type == "strain" else "velocity")
        slope = np.diff(np.log(peak[:, np.newaxis] * gauge), axis=0) / np.diff(np.log(fc))[:, np.newaxis]
        assert np.nanmin(slope) > -1e-6 and np.nanmax(slope) < 2.42


def test_solve_threshold_moment():
    """The solution is the fixed point M0 = M0_min(f_c(M0)), with f_c above the attenuation peak frequency for some
    receivers and below it for others; undefined, zero and infinite values at the start stay; an iteration that does
    not converge gives its last step, here the first one, or raises with strict."""
    base = np.array([np.nan, np.inf, 0.0, 1e6, 1e9, 1e12, 1e15])
    f_att = 40.0

    def moment_at_corner(fc):
        fr = np.minimum(f_att, fc)
        return base * np.exp(fr / f_att) / fr * (1.0 + (fr / fc)**2)

    def corner_of_moment(m0):
        return calculate_corner_frequency(m0, 2000.0, 1e6, "S")

    m0 = solve_threshold_moment(moment_at_corner, corner_of_moment)
    assert np.isnan(m0[0]) and np.isinf(m0[1]) and m0[2] == 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        np.testing.assert_allclose(m0[3:], moment_at_corner(corner_of_moment(m0))[3:], rtol=1e-12)
    fc = corner_of_moment(m0[3:])
    assert np.any(fc > f_att) and np.any(fc < f_att)
    reference, _ = _plain(moment_at_corner, corner_of_moment)
    np.testing.assert_allclose(np.log(m0[3:]), np.log(reference[3:]), rtol=0, atol=1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        first = moment_at_corner(corner_of_moment(moment_at_corner(100.0)))
    np.testing.assert_allclose(solve_threshold_moment(moment_at_corner, corner_of_moment, max_iterations=1)[3:],
                               first[3:], rtol=1e-12)
    with pytest.raises(RuntimeError, match="converge"):
        solve_threshold_moment(moment_at_corner, corner_of_moment, max_iterations=1, strict=True)


@pytest.mark.parametrize("amps_type", ["displacement", "velocity", "acceleration", "strain", "strain rate"])
def test_threshold_is_the_only_fixed_point(amps_type, monkeypatch):
    """For every amplitude type, of stations and of the channels of a vertical DAS cable with events on its axis and
    beside it: every threshold is the fixed point, and the receiver records every larger event and no smaller
    one."""
    original = homo.solve_threshold_moment
    calls = []

    def checked(moment_at_corner, corner_of_moment, *args, **kwargs):
        m0 = original(moment_at_corner, corner_of_moment, *args, **kwargs)
        _check_threshold(m0, moment_at_corner, corner_of_moment)
        calls.append(int((np.isfinite(m0) & (m0 > 0)).sum()))
        return m0

    monkeypatch.setattr(homo, "solve_threshold_moment", checked)
    if amps_type in ("strain", "strain rate"):
        geometry_df = _vertical_cable(amps_type)
        min_amps_p, min_amps_s = retrieve_min_amps(geometry_df=geometry_df, SNR_p=2.0, SNR_s=2.0,
                                                   sample_interval=geometry_df.attrs["gauge_length"])
        events = np.array([[0.0, 0.0, 700.0], [0.0, 0.0, 35.0], [200.0, 0.0, 300.0], [1500.0, 300.0, 900.0]])
        kwargs = dict(grid_coords=events, velocity_df=VELOCITY.copy(), geometry_df=geometry_df,
                      min_amps_p=min_amps_p, min_amps_s=min_amps_s, wave_mode="PS", fs_mode="off",
                      stress_drop=STRESS_DROP)
    else:
        kwargs = _station_kwargs("PS", amps_type=amps_type)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        homo.mag_sensitivity_grid(return_stations=True, **kwargs)
    # P, SV and SH, each with defined thresholds, except SH on the vertical fiber, which cannot record it
    assert len(calls) == 3 and min(calls[:2]) > 0
    assert (calls[2] == 0) == (amps_type in ("strain", "strain rate"))


@pytest.mark.parametrize("wave_mode", ["P", "SV", "SH"])
def test_threshold_reproduces_the_detection_amplitude(wave_mode):
    """An event at the threshold of a station, with its own corner frequency, gives the detection amplitude on the
    station: the area under its displacement pulse times the peak of the velocity of a pulse with the area 1 m s
    (test_pulse_peak.py), both where the source shapes the pulse and where the attenuation does."""
    mw = homo.mag_sensitivity_grid(**_station_kwargs(wave_mode, return_stations=True))
    m0 = calculate_seismic_moment(Mw=mw[0 if wave_mode == "P" else 1])
    v, q, rad = PHASES[wave_mode]
    r = np.linalg.norm(EVENTS[:, np.newaxis] - STATIONS, axis=2)
    fc = calculate_corner_frequency(m0, VS, STRESS_DROP, wave_mode)
    area = m0 * rad / (4.0 * np.pi * RHO * v**3 * r)
    np.testing.assert_allclose(area * pulse_peak(fc, r / (v * q), "velocity"), np.broadcast_to(MIN_AMPS, r.shape),
                               rtol=1e-10)
    x = np.pi * fc * r / (v * q)
    assert np.any(x < 0.5) and np.any(x > 2.0)


@pytest.mark.parametrize("example", ["test_01", "test_03", "test_07"])
@pytest.mark.parametrize("stress_drop", [1e5, 1e6, 1e7])
def test_secant_iteration_gives_the_thresholds_of_the_plain_iteration(example, stress_drop, monkeypatch):
    """On a coarse slice of example 1 (stations, velocity), 3 (DAS cable, strain) and 7 (DAS cable, strain rate),
    for P, SV and SH: the secant steps give the thresholds of the plain iteration within 1e-11 in ln M0, with the
    same undefined thresholds and not more evaluations."""
    geometry_file = {"test_07": "TMPL_net_geometry_Noise_Constant.txt"}.get(example, "TMPL_net_geometryA.txt")
    geometry_df = read_geometry(str(DATA_DIR / example / geometry_file))
    velocity_df = read_velocity(str(DATA_DIR / example / "TMPL_velocity_model.txt"))
    axis = np.arange(-3000.0, 3001.0, 1000.0)
    grid = generate_grid(x=axis, y=axis, z=np.arange(250.0, 3001.0, 500.0))
    points, _ = get_slice_coordinates(grid_points=grid, slice_dimension=1, slice_coordinate=0.0)
    params = DetectionParameters(min_SNR_p=2, min_SNR_s=2, min_stations_p=3, min_stations_s=3,
                                 stress_drop=stress_drop)
    original = homo.solve_threshold_moment
    results = []

    def compared(moment_at_corner, corner_of_moment, *args, **kwargs):
        count = [0]

        def counted(fc):
            count[0] += 1
            return moment_at_corner(fc)

        m0 = original(counted, corner_of_moment, *args, **kwargs)
        results.append((m0, count[0]) + _plain(moment_at_corner, corner_of_moment))
        return m0

    monkeypatch.setattr(homo, "solve_threshold_moment", compared)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        get_mag_sensitivity(grid_coords=points, geometry_df=geometry_df, velocity_df=velocity_df, params=params,
                            wave_mode="PS")
    # P, SV and SH; the vertical cables of examples 3 and 7 cannot record SH
    assert len(results) == 3 and all(np.isfinite(reference).any() for _, _, reference, _ in results[:2])
    for m0, evaluations, reference, plain_evaluations in results:
        np.testing.assert_array_equal(np.isnan(m0), np.isnan(reference))
        defined = np.isfinite(reference) & (reference > 0)
        np.testing.assert_allclose(np.log(m0[defined]), np.log(reference[defined]), rtol=0, atol=1e-11)
        assert evaluations <= plain_evaluations


def test_threshold_that_becomes_undefined_is_nan():
    """Receiver 1 has a defined threshold at 100 Hz, which becomes undefined below 45 Hz, at the second iteration: it
    gets NaN, and the other receivers get their fixed points, instead of a RuntimeError for all of them."""
    base = np.array([1e10, 1e10, 1e8, np.nan])

    def moment_at_corner(fc):
        fc = np.broadcast_to(np.asarray(fc, dtype=float), base.shape)
        m0 = base * np.sqrt(100.0 / fc)
        m0[1] = np.nan if fc[1] < 45.0 else m0[1]
        return m0

    def corner_of_moment(m0):
        return 50.0 * np.cbrt(1e10 / m0)

    m0 = solve_threshold_moment(moment_at_corner, corner_of_moment)
    assert np.isnan(m0[1]) and np.isnan(m0[3])
    np.testing.assert_allclose(m0[[0, 2]], moment_at_corner(corner_of_moment(m0))[[0, 2]], rtol=1e-12)
    # Receiver 1: 50 Hz after the first step, 44.5 Hz after the second, where its threshold is undefined
    first = corner_of_moment(moment_at_corner(100.0))
    second = corner_of_moment(moment_at_corner(first))
    assert first[1] == pytest.approx(50.0) and second[1] == pytest.approx(50.0 * 2**(-1 / 6)) and second[1] < 45.0
    reference, _ = _plain(moment_at_corner, corner_of_moment)
    np.testing.assert_array_equal(np.isnan(m0), np.isnan(reference))
    np.testing.assert_allclose(m0[[0, 2]], reference[[0, 2]], rtol=1e-11)


def test_channel_nearly_perpendicular_to_the_ray_does_not_stop_the_map(monkeypatch):
    """Example 5 at 0.1 MPa: the P rays from two corners of its horizontal slice at 2500 m reach channel 21 of the
    inclined cable almost perpendicular to its fiber. The threshold of the channel is defined with 100 Hz, but its
    small corner frequency brings the gauge response below 1e-8 during the iteration. The channel gets no magnitude,
    the other channels detect the events, and the map does not stop, as it did when the convergence test kept the
    undefined threshold."""
    geometry_df = read_geometry(str(DATA_DIR / "test_05" / "TMPL_net_geometry_Inclined.txt"))
    velocity_df = read_velocity(str(DATA_DIR / "test_05" / "TMPL_velocity_model.txt"))
    events = np.array([[-7000.0, -7000.0, 2500.0], [-7000.0, 7000.0, 2500.0]])
    params = DetectionParameters(min_SNR_p=2, min_SNR_s=2, min_stations_p=3, min_stations_s=3, stress_drop=1e5)
    original = homo.solve_threshold_moment
    calls = []

    def recorded(moment_at_corner, corner_of_moment, *args, **kwargs):
        m0 = original(moment_at_corner, corner_of_moment, *args, **kwargs)
        calls.append((np.asarray(moment_at_corner(100.0), dtype=float), m0, moment_at_corner, corner_of_moment))
        return m0

    monkeypatch.setattr(homo, "solve_threshold_moment", recorded)
    mw = get_mag_sensitivity(grid_coords=events, geometry_df=geometry_df, velocity_df=velocity_df, params=params,
                             wave_mode="P")
    assert np.all(np.isfinite(mw))
    (start, m0, moment_at_corner, corner_of_moment), = calls
    lost = np.isfinite(start) & np.isnan(m0)
    assert np.array_equal(np.flatnonzero(lost.any(axis=0)), [21]) and lost[:, 21].all()

    def plain_without_the_rule():
        value = np.asarray(moment_at_corner(100.0), dtype=float)
        finite = np.isfinite(value) & (value > 0)
        for _ in range(200):
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                new = np.where(finite, moment_at_corner(corner_of_moment(np.where(finite, value, 1.0))), value)
                change = np.abs(np.log(new[finite] / value[finite]))
            value = new
            if np.all(change <= 1e-12):
                return value
        raise RuntimeError("did not converge")

    with pytest.raises(RuntimeError, match="converge"):
        plain_without_the_rule()


def test_secant_slope_outside_the_range_takes_the_plain_step():
    """g(u) = u / 2 below u = -1 and u / 2 + 0.3 above it, with the fixed point 0.6, from u = -1.1: the first step
    crosses the jump, and the secant slope of the second step is positive, so that the iteration takes the plain step
    to 0.025 instead of a secant step to -13.2, and then reaches the fixed point."""
    def g(u):
        return np.where(u < -1.0, 0.5 * u, 0.5 * u + 0.3)

    moment_at_corner, corner_of_moment, points = _composition(g, u_start=-2.2)
    m0 = solve_threshold_moment(moment_at_corner, corner_of_moment)
    np.testing.assert_allclose(np.log(m0), 0.6, rtol=0, atol=1e-12)
    np.testing.assert_allclose(points[:4], [-2.2, -1.1, -0.55, 0.025], rtol=0, atol=1e-12)
    assert min(points) > -2.5


def test_secant_step_to_an_undefined_threshold_takes_the_plain_step():
    """g(u) = u / 2 - u^2 / 10 below u = 0.1 and undefined above it, with the fixed point 0, from u = -1: the secant
    step of the second step overshoots to 0.18, where the threshold is undefined, so that the iteration takes the
    plain step from -0.6 to -0.336 instead; the receiver keeps the fixed point and does not become undefined."""
    def g(u):
        return np.where(u <= 0.1, 0.5 * u - 0.1 * u**2, np.nan)

    moment_at_corner, corner_of_moment, points = _composition(g, u_start=(0.5 - np.sqrt(0.65)) / 0.2)
    m0 = solve_threshold_moment(moment_at_corner, corner_of_moment)
    np.testing.assert_allclose(np.log(m0), 0.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(points[1:5], [-1.0, -0.6, -0.6 + 0.264 * 0.4 / 0.136, -0.336], rtol=0, atol=1e-12)


def _receivers(*residuals):
    """``moment_at_corner`` and ``corner_of_moment`` of receivers whose residuals ln M0_min(f_c(e^u)) - u are the
    functions ``residuals`` of u = ln M0; also the list of the points u at which they are evaluated."""
    points = []

    def corner_of_moment(m0):
        return np.exp(-np.log(m0) / 3.0)

    def moment_at_corner(fc):
        u = np.broadcast_to(-3.0 * np.log(np.asarray(fc, dtype=float)), (len(residuals),))
        points.append(u)
        return np.exp(u + np.array([float(residual(x)) for residual, x in zip(residuals, u)]))

    return moment_at_corner, corner_of_moment, points


@pytest.mark.parametrize("residual", [lambda x: -4.5 * x, lambda x: -2.5 * x, lambda x: -1.96 * x, lambda x: -0.04 * x,
                                      lambda x: -x - 3.5 * np.tanh(x), lambda x: -x - np.sign(x)],
                         ids=["unstable", "growing", "slow oscillation", "slow", "cycle", "jump"])
def test_guarded_iteration_finds_the_threshold_where_the_plain_one_does_not(residual):
    """A free-surface factor that changes fast with the corner frequency: the plain iteration moves away from the
    threshold, until it is undefined, ends in a cycle around it, or converges too slowly. The guarded steps find it."""
    target = np.log(np.array([1e8, 3e10, 5e12]))
    moment_at_corner, corner_of_moment, points = _receivers(*[lambda u, t=t: residual(u - t) for t in target])
    with np.errstate(all="ignore"):
        try:
            plain, _ = _plain(moment_at_corner, corner_of_moment)
        except RuntimeError:
            plain = np.full(target.shape, np.nan)
    assert np.all(np.isnan(plain))
    points.clear()
    m0 = solve_threshold_moment(moment_at_corner, corner_of_moment, guard=True, strict=True)
    np.testing.assert_allclose(np.log(m0), target, rtol=0, atol=1e-11)
    assert len(points) < 60


def test_guarded_steps_shrink_fast():
    """Residuals with three steps of random heights and slopes. For a few of them, the secant steps between the two
    sides of the threshold hardly shrink, and need hundreds of steps without the halved intervals."""
    rng = np.random.default_rng(1)
    centers, heights = rng.uniform(-4.0, 4.0, (2, 1000, 3))
    slopes = 10.0**rng.uniform(-0.5, 4.0, (1000, 3))
    residuals = [lambda u, c=c, a=a, s=s: 30.0 - u + np.sum(a * np.tanh(s * (u - 30.0 - c)))
                 for c, a, s in zip(centers, heights, slopes)]
    moment_at_corner, corner_of_moment, _ = _receivers(*residuals)
    u = np.log(solve_threshold_moment(moment_at_corner, corner_of_moment, guard=True, strict=True, max_iterations=40))
    for residual, root in zip(residuals, u):
        assert residual(root - 1e-9) > 0 > residual(root + 1e-9)


def test_guarded_iteration_gives_the_thresholds_of_the_secant_steps():
    """Where the iteration without guard converges, as in test_solve_threshold_moment, the guarded steps find the
    same thresholds; undefined, zero and infinite values at the start stay."""
    base = np.array([np.nan, np.inf, 0.0, 1e6, 1e9, 1e12, 1e15])

    def moment_at_corner(fc):
        fr = np.minimum(40.0, fc)
        return base * np.exp(fr / 40.0) / fr * (1.0 + (fr / fc)**2)

    def corner_of_moment(m0):
        return calculate_corner_frequency(m0, 2000.0, STRESS_DROP, "S")

    m0 = solve_threshold_moment(moment_at_corner, corner_of_moment, guard=True, strict=True)
    np.testing.assert_allclose(m0, solve_threshold_moment(moment_at_corner, corner_of_moment), rtol=1e-11)


def test_guarded_iteration_with_undefined_thresholds():
    """The threshold is at ln M0 = t. Receiver 1 records no event above t - 2 and gets no threshold. The steps of
    receiver 2 cross a band below t where the threshold is undefined, with the plain step. Receiver 3 reaches such a
    band from an event that it records, and the band bounds its threshold from below. The other receivers get their
    thresholds too."""
    t = 40.0
    moment_at_corner, corner_of_moment, points = _receivers(
        lambda u: -1.9 * (u - t),
        lambda u: np.nan if u > t - 2.0 else t - u,
        lambda u: np.nan if t - 22.0 < u < t - 21.4 else 1.0 if u < t - 1.0 else t - u,
        lambda u: t + 1.0 - u if u < t - 10.0 else np.nan if u < t - 2.0 else -3.5 * (u - t))
    m0 = solve_threshold_moment(moment_at_corner, corner_of_moment, guard=True, strict=True)
    assert np.isnan(m0[1])
    np.testing.assert_allclose(np.log(m0[[0, 2, 3]]), t, rtol=0, atol=1e-11)
    u = np.array(points)
    assert np.any((u[:, 2] > t - 22.0) & (u[:, 2] < t - 21.4)) and np.any((u[:, 3] > t - 10.0) & (u[:, 3] < t - 2.0))


def test_guarded_iteration_ends_at_the_rounding_of_steep_residuals():
    """The residual falls with the slope -650 or -5000, and the root lies between two floating-point numbers, where
    the residual is still larger than the tolerance: the iteration ends where its step is below the tolerance."""
    root = 40.844
    moment_at_corner, corner_of_moment, points = _receivers(
        *[lambda u, s=slope: np.clip(s * (u - root) + 1.5e-11, -60.0, 60.0) for slope in (-650.0, -5000.0)])
    m0 = solve_threshold_moment(moment_at_corner, corner_of_moment, guard=True, strict=True)
    np.testing.assert_allclose(np.log(m0), root, rtol=0, atol=1e-12)
    assert len(points) <= 30


def test_guarded_steps_stay_finite():
    """Far below the threshold, the residual is nearly constant, and the secant step would go beyond the largest
    number: no step goes beyond Mw 12. A receiver that does not record this event has no threshold."""
    moment_at_corner, corner_of_moment, points = _receivers(lambda u: -3.0 * np.tanh(2.0 / 3.0 * (u - 40.844)),
                                                            lambda u: 2.0)
    m0 = solve_threshold_moment(moment_at_corner, corner_of_moment, guard=True, strict=True)
    np.testing.assert_allclose(np.log(m0[0]), 40.844, rtol=0, atol=1e-11)
    assert np.isnan(m0[1])
    assert np.all(np.isfinite(points)) and np.max(points) <= np.log(calculate_seismic_moment(12.0)) + 1e-9


def test_guarded_iteration_that_does_not_converge():
    """After the largest number of steps, a receiver gets the smallest seismic moment of the steps that it records,
    here that of the start, or none if it records none of them. With ``strict``, this is an error."""
    moment_at_corner, corner_of_moment, _ = _receivers(lambda u: -4.5 * (u - 18.4), lambda u: 0.5, lambda u: 29.2 - u)
    start = moment_at_corner(100.0)
    m0 = solve_threshold_moment(moment_at_corner, corner_of_moment, guard=True, max_iterations=2)
    assert m0[0] == start[0] and np.log(m0[0]) > 18.4
    assert np.isnan(m0[1])
    np.testing.assert_allclose(np.log(m0[2]), 29.2, rtol=0, atol=1e-11)
    with pytest.raises(RuntimeError, match="converge"):
        solve_threshold_moment(moment_at_corner, corner_of_moment, guard=True, max_iterations=2, strict=True)


@pytest.mark.parametrize("strict_nan_check", [False, True])
def test_only_the_plane_wave_factor_guards_the_iteration(strict_nan_check, monkeypatch):
    """The constant factor does not depend on the corner frequency, so its iteration needs no guard."""
    options = []
    original = homo.solve_threshold_moment

    def recorded(*args, **kwargs):
        options.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(homo, "solve_threshold_moment", recorded)
    for fs_factor, fs_mode, guard in (("constant", "auto", False), ("plane_wave", "auto", True),
                                      ("plane_wave", "off", False)):
        homo.mag_sensitivity_grid(**_station_kwargs("P", fs_factor=fs_factor, fs_mode=fs_mode,
                                                    strict_nan_check=strict_nan_check))
        assert options.pop() == dict(guard=guard, strict=strict_nan_check) and not options


@pytest.mark.parametrize("receivers", ["stations", "cable"])
def test_without_stress_drop_the_results_do_not_change(receivers, monkeypatch):
    """Without stress_drop, the threshold iteration is not used, and the minimum moment magnitude of every station
    is that of the seismic moment with the fixed corner frequency, bit for bit."""
    def fail(*args, **kwargs):
        raise AssertionError("the threshold iteration runs without stress_drop")

    monkeypatch.setattr(homo, "solve_threshold_moment", fail)
    if receivers == "cable":
        geometry_df = _vertical_cable("strain")
        min_amps_p, min_amps_s = retrieve_min_amps(geometry_df=geometry_df, SNR_p=2.0, SNR_s=2.0,
                                                   sample_interval=geometry_df.attrs["gauge_length"])
        mw = homo.mag_sensitivity_grid(grid_coords=EVENTS, velocity_df=VELOCITY.copy(), geometry_df=geometry_df,
                                       min_amps_p=min_amps_p, min_amps_s=min_amps_s, wave_mode="PS",
                                       return_stations=True)
        assert np.isfinite(mw).any()
        return
    mw = homo.mag_sensitivity_grid(**_station_kwargs("PS", return_stations=True, stress_drop=None))
    r = np.linalg.norm(EVENTS[:, np.newaxis] - STATIONS, axis=2)
    amps = np.broadcast_to(MIN_AMPS, r.shape).copy()
    expected_p = calculate_Mw(homo.calculate_M0(density=RHO, v=VP, Q=QP, rad_pattern=RAD_PATTERN_P_DEFAULT, r=r,
                                                amps=amps, amps_type="velocity"))
    expected_s = np.fmin(*[calculate_Mw(homo.calculate_M0(density=RHO, v=VS, Q=QS, rad_pattern=rad, r=r, amps=amps,
                                                          amps_type="velocity"))
                           for rad in (RAD_PATTERN_SV_DEFAULT, RAD_PATTERN_SH_DEFAULT)])
    assert np.array_equal(mw[0], expected_p) and np.array_equal(mw[1], expected_s)


def test_large_stress_drop_gives_the_pulse_of_the_attenuation():
    """With a very large stress drop, only the attenuation shapes the pulse: the results are those of fixed corner
    frequencies that are very high."""
    np.testing.assert_allclose(homo.mag_sensitivity_grid(**_station_kwargs("PS", stress_drop=1e30)),
                               homo.mag_sensitivity_grid(**_station_kwargs("PS", stress_drop=None, f_p_corner=1e9,
                                                                           f_s_corner=1e9)),
                               rtol=0.0, atol=1e-12)


def test_mag_sensitivity_grid_rejects_stress_drop_with_fixed_frequencies_before_computing(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("computed before the check")

    monkeypatch.setattr(homo, "compute_free_surface_coefficients", fail)
    with pytest.raises(ValueError, match="corner frequencies"):
        homo.mag_sensitivity_grid(**_station_kwargs("PS", f_s_corner=50.0))
    with pytest.raises(ValueError, match="f_p, f_s"):
        homo.mag_sensitivity_grid(**_station_kwargs("PS", f_p=30.0))
    with pytest.raises(ValueError, match="Stress drop"):
        homo.mag_sensitivity_grid(**_station_kwargs("PS", stress_drop=-1.0))


@pytest.mark.parametrize("stress_drop", [None, 2e6])
def test_get_mag_sensitivity_passes_stress_drop_on(stress_drop, monkeypatch):
    captured = {}

    def fake_mag_sensitivity_grid(**kwargs):
        captured.update(stress_drop=kwargs["stress_drop"], f_p_corner=kwargs["f_p_corner"],
                        f_s_corner=kwargs["f_s_corner"])
        return np.zeros((2, kwargs["grid_coords"].shape[0], len(kwargs["geometry_df"])))

    monkeypatch.setattr(homo, "mag_sensitivity_grid", fake_mag_sensitivity_grid)
    geometry_df = pd.DataFrame({"X": STATIONS[:, 0], "Y": STATIONS[:, 1], "Z": STATIONS[:, 2],
                                "NoiseLevel": np.full(len(STATIONS), 1e-9)})
    geometry_df.attrs.update(noise_type="velocity", _is_combined=False)
    get_mag_sensitivity(grid_coords=EVENTS, geometry_df=geometry_df, velocity_df=VELOCITY.copy(),
                        params=DetectionParameters(min_SNR_p=2.0, min_SNR_s=2.0, min_stations_p=2, min_stations_s=2,
                                                   stress_drop=stress_drop))
    corner = None if stress_drop is not None else 100
    assert captured == dict(stress_drop=stress_drop, f_p_corner=corner, f_s_corner=corner)
