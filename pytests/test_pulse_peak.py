"""Seismic moment of the peak of a record (#30).

The noise level of a receiver is an amplitude in time, but the seismic moment follows from the area under the
displacement pulse. The moment formula therefore divides the detection amplitude by the peak of the record for a
displacement pulse with the area 1 m s: ``pulse_peak`` for the pulse of the event, and 2 pi f exp(-pi f t*) for a
harmonic wave with a fixed frequency. The tests give a receiver the peak of the record of a known event as its noise
level: with an SNR of 1, the detectable magnitude is then that of the event. The records come from a synthesis here,
from Pyrocko, and from a published map.
"""
import numpy as np
import pandas as pd
import pytest

from pynetdesign.modelling.classes import DetectionParameters
from pynetdesign.modelling.core import get_mag_sensitivity, get_mag_sensitivity_local
from pynetdesign.modelling.homo import calculate_M0
from pynetdesign.modelling.utils import calculate_Mw, calculate_seismic_moment, phase_radiation_pattern, pulse_peak

RHO, VP, VS, QP, QS = 2300.0, 4300.0, 4300.0 / 1.73, 100.0, 50.0
MEDIUM = {"P": (VP, QP), "SV": (VS, QS), "SH": (VS, QS)}
VELOCITY = pd.DataFrame({"Vp": [VP], "VpVsRatio": [1.73], "Qp": [QP], "Qs": [QS], "Rho": [RHO]})
VELOCITY.attrs["model_type"] = "homo"
# Time derivatives of the displacement in the record of each type of data
DERIVATIVES = {"displacement": 0, "velocity": 1, "acceleration": 2, "strain": 0, "strain rate": 1}


def record_peak(fc, t_star, derivatives, delay=None, causal=True):
    """Peak of the record of the Brune pulse with the area 1 m s through a constant-Q medium, with the causal phase of
    Futterman (1962) or, with causal=False, without dispersion. With ``delay``, that of the difference between two ends
    of a gauge that the wave reaches ``delay`` seconds apart. Its own synthesis: a time step 60 times shorter than the
    attenuation time, and a reference frequency of 1 Hz."""
    dt = min(2e-5, t_star / 60.0)
    n = int(2 ** np.ceil(np.log2(max(1.2, 20.0 / (2.0 * np.pi * fc)) / dt)))
    f = np.fft.rfftfreq(n, dt)
    with np.errstate(divide="ignore", invalid="ignore"):
        phase = np.where(f > 0, 2.0 * f * t_star * np.log(f), 0.0) if causal else 0.0
    spectrum = (2j * np.pi * f) ** derivatives / (1.0 + 1j * f / fc) ** 2 * np.exp(-np.pi * f * t_star + 1j * phase)
    if delay is not None:
        spectrum = spectrum * 2j * np.sin(np.pi * f * delay)
    return np.max(np.abs(np.fft.irfft(spectrum, n))) / dt


def level(magnitude, phase, r):
    """Area (m s) under the displacement pulse of an event at the distance r, without the attenuation."""
    v, _ = MEDIUM[phase]
    return calculate_seismic_moment(magnitude) * phase_radiation_pattern(phase) / (4 * np.pi * RHO * v**3 * r)


def receivers(noise_type, peak, z=(0.0,), **attrs):
    geometry_df = pd.DataFrame({"X": 0.0, "Y": 0.0, "Z": np.asarray(z, dtype=float), "NoiseLevel": peak})
    geometry_df.attrs.update(noise_type=noise_type, _is_combined=False, **attrs)
    return geometry_df


def parameters(**options):
    return DetectionParameters(**{**dict(min_SNR_p=1, min_SNR_s=1, min_stations_p=1, min_stations_s=1, fs_mode="off"),
                                  **options})


@pytest.mark.parametrize("amps_type", DERIVATIVES)
def test_peak_against_a_synthesis(amps_type):
    """From a pulse that the source shapes to one that the attenuation shapes, within 1 %, 0.003 magnitude units."""
    for x in (3e-3, 0.02, 0.1, 0.3, 1.0, 3.0, 20.0, 150.0):
        for t_star in (5e-4, 0.03):
            expected = record_peak(x / t_star, t_star, DERIVATIVES[amps_type])
            assert pulse_peak(x / t_star, t_star, amps_type) == pytest.approx(expected, rel=1e-2), (x, t_star)


def test_limits_of_the_peak():
    """Without attenuation, the pulse is u(t) = w^2 t exp(-w t), w = 2 pi f_c, with the peaks w / e and w^2, which the
    table reaches within 5 %. Below the table, the peak of the acceleration grows as f_c^2 / t*. With strong
    attenuation, the corner frequency does not matter, and the peaks fall as t*^-1, t*^-2 and t*^-3."""
    fc, w = 100.0, 2.0 * np.pi * 100.0
    for t_star in (0.0, 1e-9):
        assert pulse_peak(fc, t_star, "displacement") == pytest.approx(w / np.e, rel=1e-3)
        assert pulse_peak(fc, t_star, "velocity") == pytest.approx(w ** 2, rel=5e-2)
    assert pulse_peak(fc, 1e-9, "acceleration") == pytest.approx(10.0 * pulse_peak(fc, 1e-8, "acceleration"), rel=1e-12)
    assert pulse_peak(10.0 * fc, 1e-9, "acceleration") == pytest.approx(
        100.0 * pulse_peak(fc, 1e-9, "acceleration"), rel=1e-12)
    for order, amps_type in enumerate(("displacement", "velocity", "acceleration")):
        strong = pulse_peak(np.array([1e4, 1e6, 1e6]), np.array([0.1, 0.1, 0.2]), amps_type)
        np.testing.assert_allclose(strong / strong[0], [1.0, 1.0, 0.5 ** (order + 1)], rtol=1e-12)


def test_undefined_attenuation_and_unknown_data():
    peaks = pulse_peak(np.array([[5.0], [200.0]]), np.array([1e-3, np.nan]), "velocity")
    np.testing.assert_array_equal(np.isnan(peaks), [[False, True], [False, True]])
    for amps_type in ("m/s", None):
        with pytest.raises(ValueError, match="Unsupported amplitude type"):
            pulse_peak(10.0, 1e-3, amps_type)


@pytest.mark.parametrize("wave_mode", ["P", "SV", "SH"])
def test_station_with_the_peak_of_a_known_event_gives_its_magnitude(wave_mode):
    """Events of Mw -1 at 300 to 5000 m from a station, for the three types of data of stations: within 0.003."""
    v, q = MEDIUM[wave_mode]
    for fc in (20.0, 100.0):
        for r in (300.0, 1500.0, 5000.0):
            for noise_type in ("displacement", "velocity", "acceleration"):
                peak = level(-1.0, wave_mode, r) * record_peak(fc, r / (v * q), DERIVATIVES[noise_type])
                # The event beside the station: a ray along the vertical has no unique SV and SH
                mw = get_mag_sensitivity(np.array([[r, 0.0, 0.0]]), receivers(noise_type, peak), VELOCITY,
                                         parameters(f_p_corner=fc, f_s_corner=fc), wave_mode=wave_mode)
                assert mw[0] == pytest.approx(-1.0, abs=3e-3), (fc, r, noise_type)


@pytest.mark.parametrize("noise_type", ["strain", "strain rate"])
@pytest.mark.parametrize("wave_mode", ["P", "SV"])
def test_das_channel_with_the_peak_of_a_known_event_gives_its_magnitude(wave_mode, noise_type):
    """A channel of a vertical cable records the difference of the motion along the fiber between the ends of its gauge,
    divided by the gauge length. The table of the gauge response is within 1.6 % of the records: 0.01 magnitude units."""
    v, q = MEDIUM[wave_mode]
    gauge = 10.0
    for fc in (20.0, 100.0):
        for x, z in ((300.0, 300.0), (600.0, 1500.0), (2500.0, 1500.0)):
            r, cosine = np.hypot(x, z), z / np.hypot(x, z)
            along = cosine if wave_mode == "P" else x / r
            peak = (level(0.0, wave_mode, r) * along / gauge
                    * record_peak(fc, r / (v * q), DERIVATIVES[noise_type], delay=gauge * cosine / v))
            cable = receivers(noise_type, peak, z=(490.0, 500.0, 510.0), gauge_length=gauge)
            mw = get_mag_sensitivity_local(np.array([[x, 0.0, 500.0 + z]]), cable, VELOCITY,
                                           parameters(f_p_corner=fc, f_s_corner=fc), wave_mode=wave_mode)
            assert mw[0 if wave_mode == "P" else 1, 0, 1] == pytest.approx(0.0, abs=1e-2), (fc, x, z)


# Peaks of the displacement (m), the velocity (m/s) and the acceleration (m/s^2) of events of Mw 0 with a radiation
# factor of 1, from the exact solution for a homogeneous full space (pyrocko.ahfullgreen, far field, density
# 2300 kg/m3, vp 4300 m/s, vp/vs 1.73, Qp 100, Qs 50), for the phase, the corner frequency (Hz) and the distance (m)
PYROCKO = {("P", 30.0, 300.0): (1.197820e-07, 3.828701e-05, 4.935385e-02),
           ("P", 30.0, 8000.0): (1.777258e-09, 1.042270e-07, 1.783750e-05),
           ("P", 100.0, 1000.0): (7.611292e-08, 2.836183e-05, 2.092533e-02),
           ("P", 100.0, 8000.0): (2.233794e-09, 1.502044e-07, 4.249031e-05),
           ("SH", 30.0, 300.0): (5.462936e-07, 1.153556e-04, 5.170815e-02),
           ("SH", 30.0, 3000.0): (2.043995e-08, 9.652592e-07, 1.474773e-04),
           ("SH", 100.0, 300.0): (1.293200e-06, 4.701371e-04, 3.441450e-01),
           ("SH", 100.0, 8000.0): (3.488436e-09, 7.007918e-08, 6.584054e-06)}


def test_records_of_an_independent_program():
    """The magnitude from the peaks of records of Pyrocko. Its attenuation has no dispersion, which changes the shape of
    the pulse: the magnitudes are therefore between -0.1 and 0.1, and within 0.004 if the moment takes this shape from
    the synthesis here."""
    for (phase, fc, r), peaks in PYROCKO.items():
        v, q = MEDIUM[phase]
        t_star = r / (v * q)
        for noise_type, peak in zip(("displacement", "velocity", "acceleration"), peaks):
            m0 = calculate_M0(density=RHO, v=v, Q=q, rad_pattern=1.0, r=r, amps=peak, fcorner=fc, amps_type=noise_type)
            assert abs(calculate_Mw(m0)) < 0.1, (phase, fc, r, noise_type)
            shape = (record_peak(fc, t_star, DERIVATIVES[noise_type])
                     / record_peak(fc, t_star, DERIVATIVES[noise_type], causal=False))
            assert calculate_Mw(m0 * shape) == pytest.approx(0.0, abs=4e-3), (phase, fc, r, noise_type)


def test_published_map_with_a_fixed_frequency():
    """Hallo (2012), Figure 1: P waves of 10 Hz on three stations with a noise of 5 nm/s and an SNR of 2. The contours of
    its vertical and horizontal sections give the magnitudes at five points."""
    stations = receivers("velocity", 5e-9, z=np.zeros(3))
    stations[["X", "Y"]] = [[0.0, 0.0], [5000.0, 0.0], [2500.0, 4330.127]]
    points = np.array([[2500.0, 1443.0, 1.0], [2500.0, 1443.0, 5600.0], [2500.0, 1443.0, 9300.0],
                       [2500.0, 1443.0, 2500.0], [2500.0, 5300.0, 2500.0]])
    params = parameters(min_SNR_p=2, min_SNR_s=2, min_stations_p=3, min_stations_s=3, f_p=10.0)
    mw = get_mag_sensitivity(points, stations, VELOCITY, params, wave_mode="P")
    np.testing.assert_allclose(mw, [-1.0, -0.7, -0.5, -0.9, -0.7], rtol=0.0, atol=0.02)


@pytest.mark.parametrize("noise_type, divisions", [("displacement", 1), ("velocity", 2), ("acceleration", 3),
                                                   ("strain", 1), ("strain rate", 2)])
def test_harmonic_wave_with_a_fixed_frequency(noise_type, divisions):
    """2 pi f divides a velocity twice: once from the velocity to the displacement, and once from the height of the
    displacement to its area. A DAS channel also has its gauge response."""
    r, f, noise, gauge = 2000.0, 15.0, 1e-8, 10.0
    das = noise_type.startswith("strain")
    geometry_df = receivers(noise_type, noise, z=(0.0, 10.0), **({"gauge_length": gauge} if das else {}))
    mw = get_mag_sensitivity_local(np.array([[0.0, 0.0, r]]), geometry_df, VELOCITY, parameters(f_p=f), wave_mode="P")
    area = noise * (gauge if das else 1.0) / (2.0 * np.pi * f) ** divisions * np.exp(np.pi * f * r / (VP * QP))
    if das:
        # The wave along the fiber: the gauge response of the pulse with the corner frequency of 100 Hz
        area /= (record_peak(100.0, r / (VP * QP), DERIVATIVES[noise_type], delay=gauge / VP)
                 / record_peak(100.0, r / (VP * QP), DERIVATIVES[noise_type]))
    expected = calculate_Mw(4.0 * np.pi * RHO * VP**3 * r / phase_radiation_pattern("P") * area)
    assert mw[0, 0, 0] == pytest.approx(expected, abs=1e-2 if das else 1e-12)
