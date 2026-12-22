"""Tests for the plane-wave free-surface factor (#20).

With ``fs_factor='plane_wave'``, every receiver gets the factor F of a plane wave with the pulse of the event at its
depth below the free surface: the peak of the record of the incident wave and of the waves that the surface reflects,
over the peak of the record of the incident wave alone, both in the window of the phase. The factor of SV is the ratio
of the mean peaks over the angles of incidence near that of the ray. ``fs_factor='constant'``, the default, keeps the
factor 2 at the free surface and 1 elsewhere.
"""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from pynetdesign.modelling import homo
from pynetdesign.modelling import utils
from pynetdesign.modelling.classes import DetectionParameters
from pynetdesign.modelling.core import get_mag_sensitivity
from pynetdesign.modelling.homo import mag_sensitivity_grid
from pynetdesign.modelling.io import combine_geometry, read_geometry, read_velocity
from pynetdesign.modelling.utils import (FS_RECORDS, FS_REFERENCE_FREQUENCY, calculate_corner_frequency,
                                         calculate_seismic_moment, compute_free_surface_coefficients,
                                         free_surface_pulse_factors, normalize_fs_factor, retrieve_min_amps)

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "homo"
# The model of the examples; the critical angle of SV is 35.3 degrees
VP, VS, QP, QS = 4300.0, 4300.0 / 1.73, 100.0, 50.0
CRITICAL = np.degrees(np.arcsin(VS / VP))
VELOCITY = pd.DataFrame({"Depth": [0.0], "Vp": [VP], "VpVsRatio": [1.73], "Qp": [QP], "Qs": [QS], "Rho": [2300.0],
                         "Ep": [0.0], "Dt": [0.0], "Gm": [0.0]})
VELOCITY.attrs["model_type"] = "homo"
PHASES = ("P", "SV", "SH")
T_STAR, FC = 0.005, 100.0


def stations(coords, components=None, noise_type="velocity"):
    """Table of stations; without ``components``, they have three components."""
    coords = np.atleast_2d(np.asarray(coords, dtype=float))
    df = pd.DataFrame({"Name": [f"S{i + 1}" for i in range(len(coords))], "X": coords[:, 0], "Y": coords[:, 1],
                       "Z": coords[:, 2], "NoiseLevel": np.full(len(coords), 1e-9)})
    if components is not None:
        df["Components"] = components
    df.attrs.update(noise_type=noise_type, _is_combined=False)
    return df


def cable(start, direction, n, spacing=1.0, gauge_length=10.0, noise_type="strain"):
    """Table of the channels of a straight cable from ``start`` along ``direction``."""
    direction = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    df = stations(np.asarray(start, dtype=float) + spacing * np.arange(n)[:, np.newaxis] * direction,
                  noise_type=noise_type)
    df.attrs["gauge_length"] = gauge_length
    return df


def events(angles, distance, origin=(0.0, 0.0, 0.0)):
    """Events at ``distance`` from ``origin`` in the X-Z plane, with the angles of incidence ``angles`` (degrees);
    their waves travel towards -X."""
    angles = np.radians(np.atleast_1d(angles))
    return np.asarray(origin) + distance * np.stack([np.sin(angles), np.zeros_like(angles), np.cos(angles)], axis=1)


def coefficients(geometry_df, grid_coords, t_star=T_STAR, corner_frequency=FC, **kwargs):
    """Free surface coefficients of P, SV and SH with the plane-wave factor."""
    shape = (len(grid_coords), len(geometry_df))
    options = dict(fs_factor="plane_wave", v_p=VP, v_s=VS, corner_frequency=corner_frequency,
                   t_star={phase: np.full(shape, t_star) for phase in PHASES}, geometry_df=geometry_df)
    options.update(kwargs)
    return compute_free_surface_coefficients(geometry_df[["X", "Y", "Z"]].to_numpy(dtype=float), grid_coords,
                                             **options)


def slowness(phase, angles):
    return np.sin(np.radians(np.atleast_1d(angles))) / (VP if phase == "P" else VS)


def angle_at_the_surface(angles, distance, depth):
    """The angle of incidence at the surface above a receiver at ``depth``, for an event at ``distance`` from the
    receiver with the angle of incidence ``angles`` there (degrees)."""
    angles = np.radians(angles)
    return np.degrees(np.arctan2(distance * np.sin(angles), distance * np.cos(angles) + depth))


def surface_motion(phase, p):
    """Motion of a harmonic plane wave of unit amplitude along the direction of propagation and along the vertical, at
    the free surface (Aki and Richards, 2002, Section 5.2) and in the incident wave alone."""
    xi, eta = np.sqrt(1.0 / VP**2 - p**2 + 0j), np.sqrt(1.0 / VS**2 - p**2 + 0j)
    x = 1.0 / VS**2 - 2.0 * p**2
    rayleigh = VS**2 * (x**2 + 4.0 * p**2 * xi * eta)
    if phase == "P":
        return 4.0 * VP * p * xi * eta / rayleigh, 2.0 * VP * xi * x / rayleigh, VP * p, VP * xi
    return 2.0 * VS * eta * x / rayleigh, 4.0 * VS * p * xi * eta / rayleigh, VS * eta, VS * p


def synthesis(phase, kind, angle, t_star, fc, depth, ends=None, tangent=None, s_minus_p=np.inf, record="velocity",
              n=2**15, samples=40, angle_surface=None):
    """The factor from a Fourier synthesis of the waves with the time dependence exp(i omega t) and ``samples`` samples
    in t*: the sum of the incident and the reflected waves at the receiver, or at the two ends of its gauge. The
    reflected waves have the angle of incidence ``angle_surface``, if given, the incident wave at the receiver has
    ``angle``."""
    p_ray, p = slowness(phase, [angle, angle if angle_surface is None else angle_surface])
    # An evanescent wave decays with the depth: its vertical slowness has a negative imaginary part
    q_p, q_s = (np.conj(np.sqrt(complex(1.0 / v**2 - p**2))) for v in (VP, VS))
    q_in = (q_p if phase == "P" else q_s).real

    def longitudinal(q):
        return np.array([VP * p, 0.0, VP * q])

    def transverse(q):
        return np.array([-VS * q, 0.0, VS * p])

    def traction(u, q):
        mu, lam = VS**2, VP**2 - 2.0 * VS**2
        return np.array([mu * (q * u[0] + p * u[2]), lam * (p * u[0] + q * u[2]) + 2.0 * mu * q * u[2]])

    q_ray = np.sqrt(1.0 / (VP if phase == "P" else VS)**2 - p_ray**2)
    direct = {"P": [VP * p_ray, 0.0, -VP * q_ray], "SV": [VS * q_ray, 0.0, VS * p_ray], "SH": [0.0, 1.0, 0.0]}[phase]
    # The motion of each wave, its horizontal slowness, and its vertical slowness up to the surface and at the receiver
    waves = [(np.array(direct), p_ray, q_ray, -q_ray)]
    if phase == "SH":
        waves += [(np.array([0.0, 1.0, 0.0]), p, q_in, q_s)]
    else:
        incident = longitudinal(-q_in) if phase == "P" else transverse(-q_in)
        a_p, a_s = np.linalg.solve(np.stack([traction(longitudinal(q_p), q_p), traction(transverse(q_s), q_s)], axis=1),
                                   -traction(incident, -q_in))
        waves += [(a_p * longitudinal(q_p), p, q_in, q_p), (a_s * transverse(q_s), p, q_in, q_s)]
    duration = max(1.0 / fc, np.pi * t_star)
    stop = max(min(2.5 * duration, s_minus_p - 0.5 * duration), 0.5 * duration)
    dt = t_star / samples
    # The end of the window is one of the samples
    start = (n // 4 + np.ceil(stop / dt)) * dt - stop
    time = np.arange(n) * dt - start
    window = (time >= -0.5 * duration) & (time <= stop + 0.5 * dt)
    f = np.fft.rfftfreq(n, dt)
    with np.errstate(divide="ignore", invalid="ignore"):
        pulse = np.exp(-np.pi * f * t_star + 2j * f * t_star * np.log(f / FS_REFERENCE_FREQUENCY)) / (1 + 1j * f / fc)**2
    pulse[0] = 1.0
    pulse = pulse * (2j * np.pi * f) ** FS_RECORDS.index(record)
    points = ends if kind == "DAS" else [(0.0, depth)]
    shallow = min(z for _, z in points)
    peaks = []
    for kept in (waves, waves[:1]):
        motion = np.zeros((len(points), 3, f.size), dtype=complex)
        for wave, (amplitude, p_wave, q_up, q) in enumerate(kept):
            late = -q.imag * shallow > 4.0 * duration if np.imag(q) else q_up * depth + np.real(q) * shallow > 3.0 * duration
            if wave > 0 and late:
                continue
            for k, (h, z) in enumerate(points):
                delay = p_wave * h + q_up * depth + q * z
                motion[k] += amplitude[:, np.newaxis] * np.exp(-2j * np.pi * f * (delay + start))
        if kind == "DAS":
            trace = np.abs(np.fft.irfft(pulse * (np.asarray(tangent) @ (motion[1] - motion[0])), n))
        else:
            components = (2,) if kind == "Z" else (0, 1, 2)
            trace = np.sqrt(sum(np.fft.irfft(pulse * motion[0, c], n)**2 for c in components))
        peaks.append(trace[window].max())
    return peaks[0] / peaks[1]


class TestFactor:
    """free_surface_pulse_factors"""

    @pytest.mark.parametrize("record", FS_RECORDS)
    @pytest.mark.parametrize("fc", [2.0, 100.0, 2e4])
    def test_closed_form_at_the_surface(self, fc, record):
        """P at every angle and SV below its critical angle have real coefficients, so that the record keeps the shape
        of the pulse: the factor is that of the harmonic wave, whatever the pulse."""
        for phase, angles in (("P", np.arange(0.0, 89.5, 5.0)), ("SV", np.arange(1.0, CRITICAL, 3.0))):
            p = slowness(phase, angles)
            u_r, u_z, incident_r, incident_z = (np.abs(u) for u in surface_motion(phase, p))
            expected = {"3C": np.hypot(u_r, u_z)}
            with np.errstate(divide="ignore", invalid="ignore"):
                expected["Z"], expected["DAS"] = u_z / incident_z, u_r / incident_r
            # A receiver that records nothing of the incident wave gets 1
            expected["DAS"][incident_r < 1e-12] = 1.0
            for kind, values in expected.items():
                factors = free_surface_pulse_factors(phase, kind, p, VP, VS, T_STAR, fc, 0.0, [[-5.0, 0.0], [5.0, 0.0]],
                                                     [1.0, 0.0, 0.0], record=record)
                np.testing.assert_allclose(factors, values, rtol=1e-3, atol=1e-3, err_msg=f"{phase} {kind}")
        p = slowness("SH", np.arange(1.0, 90.0, 4.0))
        for kind in ("3C", "DAS"):
            np.testing.assert_allclose(free_surface_pulse_factors("SH", kind, p, VP, VS, T_STAR, fc, 0.0,
                                                                  [[-5.0, 0.0], [5.0, 0.0]], [0.6, 0.8, 0.0],
                                                                  record=record), 2.0, rtol=1e-6)

    @pytest.mark.parametrize("phase", PHASES)
    def test_fourier_synthesis(self, phase):
        """Stations and channels at random depths, angles of incidence and orientations, with pulses from short to
        long, every record and, for P, the S wave that ends the window. In every second case, the ray to the surface is
        steeper than the ray to the receiver. The last 30 pulses are so long that the kernel takes its fine samples only
        near the onsets of the waves."""
        rng, steeper = np.random.default_rng(20), np.random.default_rng(28)
        pairs, expected = [], []
        velocity = VP if phase == "P" else VS
        for case in range(180):
            kind = rng.choice(["3C", "DAS"] if phase == "SH" else ["3C", "Z", "DAS", "DAS"])
            record = rng.choice(FS_RECORDS)
            t_star = 10**rng.uniform(-3.0, -1.5)
            fc = 10**(rng.uniform(-1.0, 1.5) if case < 150 else rng.uniform(-1.7, -1.4)) / t_star
            duration = max(1.0 / fc, np.pi * t_star)
            angle = rng.uniform(0.0, 89.0)
            angle_surface = angle * (steeper.uniform(0.3, 1.0) if case % 2 else 1.0)
            depth = rng.choice([0.0, 1.0], p=[0.2, 0.8]) * rng.uniform(0.0, 2.0) * duration * velocity
            tangent = rng.normal(size=3)
            tangent /= np.linalg.norm(tangent)
            half = 0.5 * 10**rng.uniform(-1.0, 0.3) * velocity * t_star * tangent[[0, 2]]
            # The free surface cuts the gauge
            ends = [(h * min(1.0, depth / max(-z, 1e-9)) if z < 0 else h, max(depth + z, 0.0))
                    for h, z in (-half, half)]
            s_minus_p = rng.uniform(0.3, 4.0) * duration if phase == "P" else np.inf
            pairs.append((kind, *slowness(phase, [angle, angle_surface]), t_star, fc, depth, ends, tangent, s_minus_p,
                          record))
            expected.append(synthesis(phase, kind, angle, t_star, fc, depth, ends, tangent, s_minus_p, record,
                                      n=2**15 if case < 150 else 2**17, angle_surface=angle_surface))
        kinds, p, p_surface, t_star, fc, depth, ends, tangents, s_minus_p, records = zip(*pairs)
        factors = free_surface_pulse_factors(phase, kinds, p, VP, VS, t_star, fc, depth, ends, tangents, s_minus_p,
                                             record=records, p_surface=p_surface)
        np.testing.assert_allclose(factors, expected, rtol=0.02)
        assert np.ptp(factors) > 1.0

    def test_strain_of_deep_channels_beyond_the_critical_angle(self):
        """SV on fibers in several directions, at depths where the evanescent P wave arrives 1.6 to 12 T_d later. Its
        displacement falls only as 1/t, and the channel records the small difference between the two ends of its gauge:
        the factor changes smoothly with the depth and agrees with the Fourier synthesis."""
        for angle, t_star, fc in ((35.8, 0.035, 1.6), (37.3, 0.0127, 10.0), (48.3, 0.012, 23.0)):
            p, duration = slowness("SV", angle)[0], max(1.0 / fc, np.pi * t_star)
            depths = np.linspace(1.6, 12.0, 3000) * duration / np.sqrt(1.0 / VS**2 - p**2)
            for dip in (0.0, 40.0, 90.0):
                tangent = [np.cos(np.radians(dip)), 0.0, np.sin(np.radians(dip))]
                ends = np.stack([np.zeros_like(depths), depths], axis=1)[:, np.newaxis] + [
                    [s * tangent[0], s * tangent[2]] for s in (-5.0, 5.0)]
                factors = free_surface_pulse_factors("SV", "DAS", np.full(depths.size, p), VP, VS, t_star, fc, depths,
                                                     ends, tangent, record="displacement")
                assert np.abs(np.diff(np.log(factors))).max() < 0.02
                for k in (0, 900, 2000):
                    expected = synthesis("SV", "DAS", angle, t_star, fc, depths[k], ends[k], tangent,
                                         record="displacement", n=2**18)
                    np.testing.assert_allclose(factors[k], expected, rtol=0.01)

    @pytest.mark.parametrize("kind, record, angle, t_star, fc, delay", [
        # Long after SV: the displacement of the P wave is not zero before its onset
        ("3C", "displacement", 36.5, 0.21, 2.9, 5.7), ("3C", "displacement", 36.0, 0.05, 6.0, 9.0),
        # The small difference between the two ends of a gauge, near the onset
        ("DAS", "displacement", 37.0, 0.05, 1.0, 0.46),
        # Hardly beyond the critical angle: the P wave has a sharp onset, as below it
        ("3C", "acceleration", 35.32, 0.0032, 1.9, 0.34), ("DAS", "velocity", 35.32, 0.0036, 1.4, 0.11)])
    def test_evanescent_wave(self, kind, record, angle, t_star, fc, delay):
        """SV beyond the critical angle, with a P wave that arrives ``delay`` T_d later, against the Fourier synthesis"""
        p, duration = slowness("SV", angle)[0], max(1.0 / fc, np.pi * t_star)
        depth = delay * duration / np.sqrt(1.0 / VS**2 - p**2)
        ends, tangent = [[-5.0, depth], [5.0, depth]], [1.0, 0.0, 0.0]
        factors = free_surface_pulse_factors("SV", kind, p, VP, VS, t_star, fc, depth, ends, tangent, record=record)
        expected = synthesis("SV", kind, angle, t_star, fc, depth, ends, tangent, record=record, n=2**20)
        np.testing.assert_allclose(factors, expected, rtol=0.004)

    def test_one_without_reflected_waves(self):
        """At 500 m, the reflected waves arrive more than 3 T_d = 0.05 s after the incident wave. The evanescent P wave of
        SV at 40 degrees changes the peak by only 2e-4."""
        for phase in PHASES:
            for kind in ("3C", "DAS"):
                factors = free_surface_pulse_factors(phase, kind, slowness(phase, [0.0, 40.0, 70.0]), VP, VS, T_STAR, FC,
                                                     500.0, [[0.0, 495.0], [0.0, 505.0]], [0.0, 0.6, 0.8])
                np.testing.assert_allclose(factors, 1.0, rtol=1e-3 if phase == "SV" else 0)

    @pytest.mark.parametrize("phase", ["SV", "SH"])
    def test_one_where_the_ends_of_the_gauge_move_together(self, phase):
        """A horizontal fiber at normal incidence records nothing of the incident wave: the difference between the two
        ends of its gauge is only a rounding error."""
        t_star = np.geomspace(1e-3, 0.05, 12)
        for record in FS_RECORDS:
            for depth in (0.0, 1.0, 5.0, 20.0):
                factors = free_surface_pulse_factors(phase, "DAS", 0.0 * t_star, VP, VS, t_star, FC, depth,
                                                     [[-4.0, depth], [4.0, depth]], [0.8, 0.6, 0.0], record=record)
                np.testing.assert_array_equal(factors, 1.0)

    def test_means_over_slownesses(self):
        """A row of slownesses gives the ratio of the mean peaks, not the mean of the ratios."""
        p = slowness("SV", [40.0, 60.0])
        single = free_surface_pulse_factors("SV", "Z", p, VP, VS, T_STAR, FC, 5.0)
        # The peak of the vertical component of the incident wave goes with the sine of the angle
        incident = np.array([0.3, 0.7]) * p
        mean = free_surface_pulse_factors("SV", "Z", p[np.newaxis], VP, VS, T_STAR, FC, 5.0, weights=[[0.3, 0.7]])
        np.testing.assert_allclose(mean, incident @ single / incident.sum(), rtol=1e-3)
        assert abs(mean[0] - np.array([0.3, 0.7]) @ single) > 0.01

    def test_pulses_outside_the_tables(self):
        """The factor of the nearest x = f_c t*: 1e-3 for a longer pulse, 1e3 for a shorter one."""
        p = slowness("P", [30.0])
        for x, nearest in ((1e-5, 1e-3), (1e5, 1e3)):
            np.testing.assert_allclose(
                free_surface_pulse_factors("P", "3C", p, VP, VS, x / FC, FC, 0.001),
                free_surface_pulse_factors("P", "3C", p, VP, VS, nearest / FC if x < 1 else x / FC,
                                           FC if x < 1 else nearest * FC / x, 0.001), rtol=1e-6)

    def test_checks(self):
        arguments = ([1e-4], VP, VS, T_STAR, FC, 0.0)
        with pytest.raises(ValueError, match="phases must be"):
            free_surface_pulse_factors("PS", "3C", *arguments)
        with pytest.raises(ValueError, match="kind of a receiver"):
            free_surface_pulse_factors("P", "fiber", *arguments)
        with pytest.raises(ValueError, match="record of a receiver"):
            free_surface_pulse_factors("P", "3C", *arguments, record="strain")
        for wrong in (dict(t_star=-1.0), dict(corner_frequency=0.0), dict(corner_frequency=np.nan), dict(p=[np.inf]),
                      dict(p_surface=[np.nan])):
            with pytest.raises(ValueError, match="must be finite"):
                free_surface_pulse_factors("P", "3C", **{**dict(p=[1e-4], v_p=VP, v_s=VS, t_star=T_STAR,
                                                                corner_frequency=FC, depth=0.0), **wrong})


class TestCoefficients:
    """compute_free_surface_coefficients with fs_factor='plane_wave'"""

    def test_stations_at_the_surface(self):
        """P and SH get the factor of the angle of the ray, from any azimuth."""
        table = stations([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], components=["ZNE", "Z"])
        angles = np.array([0.0, 20.0, 45.0, 80.0])
        fs_coef = coefficients(table, events(angles, 1000.0))
        u_r, u_z, _, incident_z = (np.abs(u) for u in surface_motion("P", slowness("P", angles)))
        np.testing.assert_allclose(fs_coef["P"], np.stack([np.hypot(u_r, u_z), u_z / incident_z], axis=1), rtol=1e-3)
        np.testing.assert_allclose(fs_coef["SH"][:, 0], 2.0, rtol=1e-6)
        turned = events(angles, 1000.0)[:, [1, 0, 2]] * [1.0, -1.0, 1.0]
        np.testing.assert_allclose(coefficients(table, turned)["P"], fs_coef["P"], rtol=1e-6)

    def test_one_angle_at_the_surface(self, monkeypatch):
        """A station at the surface, or with a Surface weight, gets the factors for the slownesses ``p`` alone, bit by
        bit: the ray to the surface is that to the station."""
        grid = events(np.arange(0.0, 90.0, 7.0), 1000.0, origin=(0.0, 0.0, 30.0))
        table, weights = stations([[0.0, 0.0, 0.0], [0.0, 0.0, 30.0]]), np.array([np.nan, 1.0])
        got, original = coefficients(table, grid, station_coords_on_surface=weights), utils.free_surface_pulse_factors
        monkeypatch.setattr(utils, "free_surface_pulse_factors",
                            lambda *args, p_surface, **kwargs: original(*args, **kwargs))
        for phase, expected in coefficients(table, grid, station_coords_on_surface=weights).items():
            np.testing.assert_array_equal(got[phase], expected)

    @pytest.mark.parametrize("direction", [None, (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)])
    def test_sv_is_the_ratio_of_the_mean_peaks(self, direction):
        """The means over the angles within min(sqrt(lambda / R), 20 degrees) of that of the ray at the surface, from 0
        to 90 degrees. The angles of the incident wave at the receiver differ from them by the difference of the two
        rays, and are cut at 90 degrees. The 8 angles give the ratio of the means of 400 angles within 0.01 Mw, on
        stations and on vertical and horizontal fibers."""
        angles = np.array([1.0, 15.0, 33.0, 37.0, 60.0, 80.0, 90.0])
        for distance in (200.0, 3000.0):
            half = min(np.degrees(np.sqrt(VS * np.pi * T_STAR / distance)), 20.0)
            for z in (0.0, 10.0, 40.0) if direction is None else (10.0, 40.0):
                if direction is None:
                    kind, table, fiber = "3C", stations([[0.0, 0.0, z]]), {}
                else:
                    # The middle channel of a short cable; the waves travel towards -X
                    kind, table = "DAS", cable(np.array([0.0, 0.0, z]) - 8.0 * np.array(direction), direction, 17)
                    fiber = dict(gauge_ends=[[-s * direction[0], z + s * direction[2]] for s in (-5.0, 5.0)],
                                 tangents=[-direction[0], 0.0, direction[2]], record="displacement")
                # Each receiver has its own events, so that the angles are those of its rays
                grid = events(angles, distance, origin=(0.0, 0.0, z))
                got = coefficients(table, grid)["SV"][:, len(table) // 2]
                surface = angle_at_the_surface(angles, distance, z)
                low, high = np.maximum(surface - half, 0.0), np.minimum(surface + half, 90.0)
                nodes = low[:, np.newaxis] + (high - low)[:, np.newaxis] * (np.arange(400) + 0.5) / 400
                at_receiver = np.clip(nodes + (angles - surface)[:, np.newaxis], 0.0, 90.0)
                expected = free_surface_pulse_factors("SV", kind, slowness("SV", at_receiver), VP, VS, T_STAR, FC, z,
                                                      p_surface=slowness("SV", nodes), **fiber)
                np.testing.assert_allclose(got, expected, rtol=0.03, err_msg=f"{distance} m, {z} m")

    def test_sv_along_an_inclined_cable(self):
        """SV leaves no strain along a fiber that it follows. The ray is nearly parallel to the cable at some of its
        channels, where the factor of a single plane wave has no limit. The ratio of the mean peaks stays finite,
        changes smoothly from channel to channel and is near that of 400 angles."""
        tilt, gauge_length = 30.0, 10.0
        direction = np.array([np.sin(np.radians(tilt)), 0.0, np.cos(np.radians(tilt))])
        geometry_df = cable([0.0, 0.0, 5.0], direction, 80, gauge_length=gauge_length)
        coords = geometry_df[["X", "Y", "Z"]].to_numpy()
        event = events([tilt + 3.0], 1000.0, origin=coords[40])
        inner = slice(5, -5)  # The channels with their whole gauge length
        factors = coefficients(geometry_df, event)["SV"][0, inner]
        rays = event[0] - coords[inner]
        angles, surface = (np.degrees(np.arctan2(rays[:, 0], z)) for z in (rays[:, 2], event[0, 2]))
        half = np.degrees(np.sqrt(VS * np.pi * T_STAR / np.linalg.norm(rays, axis=1)))
        # The critical angle and the direction of the fiber are within reach of these angles
        assert np.all(angles - half < tilt) and np.all(surface + half > CRITICAL)
        p, p_surface = (slowness("SV", a[:, np.newaxis] + half[:, np.newaxis] * np.linspace(-1.0, 1.0, 401))
                        for a in (angles, surface))
        depths = coords[inner, 2]
        ends = np.stack([np.stack([-side * direction[0] * np.ones_like(depths), depths + side * direction[2]], axis=1)
                         for side in (-0.5 * gauge_length, 0.5 * gauge_length)], axis=1)
        expected = free_surface_pulse_factors("SV", "DAS", p, VP, VS, T_STAR, FC, depths, ends,
                                              [-direction[0], 0.0, direction[2]], record="displacement",
                                              p_surface=p_surface)
        magnitudes = 2.0 / 3.0 * np.log10(np.stack([factors, expected]))
        assert np.abs(np.diff(magnitudes, axis=0)).max() < 0.05
        assert np.abs(np.diff(magnitudes[0])).max() < 0.05

    def test_one_for_rays_that_go_down_and_for_events_at_the_receiver(self):
        geometry_df = stations([[0.0, 0.0, 5.0]])
        above = events([20.0, 70.0], 4.0) * [1.0, 1.0, -1.0] + [0.0, 0.0, 5.0]
        for phase, values in coefficients(geometry_df, np.vstack([above, [[0.0, 0.0, 5.0]]])).items():
            np.testing.assert_array_equal(values, 1.0, err_msg=phase)
        below = coefficients(geometry_df, events([20.0, 70.0], 4.0, origin=(0.0, 0.0, 5.0)))
        assert np.all(below["P"] > 1.3)

    @pytest.mark.parametrize("depth", [500.0, 1500.0])
    def test_one_for_deep_receivers_near_the_depth_of_the_event(self, depth):
        """The direct ray is almost horizontal, but the reflected waves reach the surface first and arrive long after
        it, at geophones and at the channels of a vertical and of a horizontal cable. Only SV near the critical angle
        keeps a trace of the evanescent P wave."""
        grid = np.array([[x, 0.0, depth + below] for x in (300.0, 1000.0) for below in (0.0, 1.0, 5.0, 20.0)])
        for table in (stations([[0.0, 0.0, depth]] * 2, components=["ZNE", "Z"]),
                      cable([0.0, 0.0, depth - 10.0], [0.0, 0.0, 1.0], 21),
                      cable([-10.0, 0.0, depth], [1.0, 0.0, 0.0], 21)):
            for phase, values in coefficients(table, grid).items():
                np.testing.assert_allclose(values, 1.0, rtol=2e-3 if phase == "SV" else 0, err_msg=phase)

    def test_full_waveform_solution_near_the_depth_of_the_event(self):
        """Geophones in a well and events up to 40 m deeper, where the ray to the surface is steeper than the direct
        ray. The records of SV cannot be compared: for shallow events, they also have the Rayleigh wave."""
        for depth, x, event_depth, *expected in FULL_WAVEFORM_WELL:
            grid = np.array([[x, 0.0, event_depth]])
            distance = np.hypot(x, event_depth - depth)
            got = [coefficients(stations([[0.0, 0.0, depth]]), grid, t_star=distance / (v * q))[phase][0, 0]
                   for phase, v, q in (("P", VP, QP), ("SH", VS, QS))]
            np.testing.assert_allclose(got, expected, rtol=0.03, err_msg=f"{depth}, {x}, {event_depth}")

    def test_window_of_p_ends_before_s_arrives(self):
        """On a vertical cable at a depth of 25 m, the reflected P wave raises the record after the peak of the incident
        wave. The S wave of a near event arrives before that."""
        geometry_df = cable([0.0, 0.0, 10.0], [0.0, 0.0, 1.0], 31)
        near, far = coefficients(geometry_df, np.array([[0.0, 0.0, 85.0], [0.0, 0.0, 3000.0]]))["P"][:, 15]
        assert near == pytest.approx(1.0, abs=0.01) and far > 1.2

    def test_undefined_where_the_receiver_records_nothing_of_a_phase(self):
        """At grazing incidence at the surface, the reflected wave cancels P."""
        fs_coef = coefficients(stations([[0.0, 0.0, 0.0]]), np.array([[1000.0, 0.0, 0.0], [1000.0, 0.0, 10.0]]))
        assert np.isnan(fs_coef["P"][0, 0]) and fs_coef["P"][1, 0] > 0.0
        np.testing.assert_allclose(fs_coef["SH"], 2.0, rtol=1e-6)

    def test_level_of_the_free_surface(self):
        """The depths count from the level of the free surface, and a receiver above it is at it."""
        depths = np.array([0.0, 3.0, 8.0])
        table = stations(np.stack([0 * depths, 0 * depths, depths], axis=1))
        higher = stations(np.stack([0 * depths, 0 * depths, depths - 200.0], axis=1))
        grid = events([10.0, 50.0], 800.0)
        expected = coefficients(table, grid)
        for phase, values in coefficients(higher, grid - [0.0, 0.0, 200.0], fs_level=200.0).items():
            np.testing.assert_allclose(values, expected[phase], rtol=1e-9)
        above = coefficients(stations([[0.0, 0.0, -4.0]]), events([30.0], 800.0, origin=(0.0, 0.0, -4.0)))
        np.testing.assert_allclose(above["P"], coefficients(stations([[0.0, 0.0, 0.0]]), events([30.0], 800.0))["P"],
                                   rtol=1e-6)

    @pytest.mark.parametrize("fs_mode", ["auto", "on", "off"])
    def test_modes_and_surface_weights(self, fs_mode):
        """A weight w gives 1 + (F0 - 1) w, with the factor F0 at the surface, in 'auto' only; 'off' gives 1."""
        table = stations([[0.0, 0.0, 30.0]] * 3)
        grid = events([25.0, 65.0], 1000.0, origin=(0.0, 0.0, 30.0))
        weights = np.array([1.0, 0.25, 0.0])
        fs_coef = coefficients(table, grid, station_coords_on_surface=weights, fs_mode=fs_mode)
        surface = coefficients(stations([[0.0, 0.0, 0.0]]), grid - [0.0, 0.0, 30.0])
        depth = coefficients(table, grid)
        for phase, values in fs_coef.items():
            if fs_mode == "auto":
                np.testing.assert_allclose(values, 1.0 + (surface[phase] - 1.0) * weights, rtol=1e-9)
            else:
                np.testing.assert_array_equal(values, depth[phase] if fs_mode == "on" else 1.0)

    def test_receivers_without_a_surface_weight(self):
        """NaN is a receiver without a weight: it gets the factor at its depth, and 1 for a ray that goes down to it, from
        the last grid point."""
        table = stations([[0.0, 0.0, 30.0]] * 3)
        grid = np.concatenate([events([25.0, 65.0], 1000.0, origin=(0.0, 0.0, 30.0)), [[400.0, 0.0, 10.0]]])
        fs_coef = coefficients(table, grid, station_coords_on_surface=np.array([np.nan, 0.25, np.nan]))
        depth = coefficients(table, grid)
        weighted = coefficients(table, grid, station_coords_on_surface=np.full(3, 0.25))
        for phase, values in fs_coef.items():
            np.testing.assert_array_equal(values[:, [0, 2]], depth[phase][:, [0, 2]])
            np.testing.assert_array_equal(values[:, 1], weighted[phase][:, 1])
            assert values[2, 0] == 1.0 != values[2, 1]

    @pytest.mark.parametrize("dip", [90.0, 50.0])
    def test_gauge_is_cut_at_the_surface_and_at_the_end_of_the_cable(self, dip):
        """A cable that comes from above the surface: the gauge of a channel in the middle is whole, the upper end of
        that of a channel near the surface is where the fiber crosses the surface, and the gauge of a channel near the
        end of the cable is cut there."""
        cosine, sine = np.cos(np.radians(dip)), np.sin(np.radians(dip))
        geometry_df = cable(np.array([-20.0 * cosine, 0.0, -20.0 * sine]), [cosine, 0.0, sine], 42)
        for channel, ends in ((32, (-5.0, 5.0)), (22, (-2.0, 5.0)), (39, (-5.0, 2.0))):
            x, _, depth = geometry_df.loc[channel, ["X", "Y", "Z"]].astype(float)
            fs_coef = coefficients(geometry_df, events([40.0], 1000.0, origin=(x, 0.0, depth)))
            # The distances of the ends along the fiber; the waves travel towards -X
            ends = [[[-s * cosine, max(depth + s * sine, 0.0)] for s in ends]]
            expected = free_surface_pulse_factors("P", "DAS", slowness("P", 40.0), VP, VS, T_STAR, FC, depth, ends,
                                                  [-cosine, 0.0, sine], record="displacement",
                                                  p_surface=slowness("P", angle_at_the_surface(40.0, 1000.0, depth)))
            np.testing.assert_allclose(fs_coef["P"][0, channel], expected[0], rtol=1e-6)

    def test_records_of_the_data(self, monkeypatch):
        """The displacement for displacement and strain data, the acceleration for acceleration data and the velocity
        otherwise, for each geometry of a combined geometry."""
        used = []

        def recorded(phase, kinds, *args, record=None, **kwargs):
            used.append((list(kinds), list(record)))
            return np.ones(len(kinds))

        monkeypatch.setattr(utils, "free_surface_pulse_factors", recorded)
        grid = np.array([[100.0, 0.0, 500.0]])
        parts = [stations([[0.0, 0.0, 0.0]], noise_type=noise_type)
                 for noise_type in ("velocity", "displacement", "acceleration")]
        parts += [cable([50.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2, noise_type=noise_type)
                  for noise_type in ("strain", "strain rate")]
        parts.append(stations([[0.0, 0.0, 0.0]], components=["Z"]))
        combined = combine_geometry(*parts, names=list("ABCDEF"))
        coefficients(combined, grid, phases=("P",))
        assert used.pop() == (["3C", "3C", "3C", "DAS", "DAS", "DAS", "DAS", "Z"],
                              ["velocity", "displacement", "acceleration", "displacement", "displacement", "velocity",
                               "velocity", "velocity"])
        for amps_type, record in (("velocity", "velocity"), ("displacement", "displacement"), (None, "velocity"),
                                  ("acceleration", "acceleration")):
            compute_free_surface_coefficients(np.zeros((1, 3)), grid, fs_factor="plane_wave", phases=("P",), v_p=VP,
                                              v_s=VS, t_star={"P": np.full((1, 1), T_STAR)}, amps_type=amps_type)
            assert used.pop() == (["3C"], [record])

    def test_arrays_of_corner_frequencies(self):
        """The factors are interpolated between the corner frequencies 10^(k/16) Hz. They do not depend on the calls
        before; a corner frequency that is not defined gives no coefficient."""
        geometry_df = cable([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 20, spacing=5.0)
        grid = events([20.0, 60.0], 1500.0)
        shape = (len(grid), len(geometry_df))
        fs_coef, other = (coefficients(geometry_df, grid, return_function=True) for _ in range(2))
        nodes = 10.0 ** (np.array([24, 25]) / 16)
        for phase in PHASES:
            low, high = (fs_coef(phase, fc) for fc in nodes)
            np.testing.assert_allclose(fs_coef(phase, np.full(shape, nodes[0])), low, rtol=1e-6)
            middle = fs_coef(phase, np.full(shape, np.sqrt(nodes.prod())))
            np.testing.assert_allclose(middle, 0.5 * (low + high), rtol=1e-6)
            corner_frequency = 10 ** np.random.default_rng(1).uniform(1.0, 2.5, shape)
            corner_frequency[0, 3] = np.nan
            values = fs_coef(phase, corner_frequency)
            np.testing.assert_array_equal(other(phase, corner_frequency), values)
            assert np.array_equal(np.argwhere(np.isnan(values)), [[0, 3]])

    def test_checks(self):
        geometry_df, grid = stations([[0.0, 0.0, 0.0]]), np.array([[100.0, 0.0, 500.0]])
        for missing in (dict(v_p=None), dict(v_s=None), dict(v_p=1000.0), dict(v_s=0.0)):
            with pytest.raises(ValueError, match="velocities"):
                coefficients(geometry_df, grid, **missing)
        for t_star in (None, {"P": np.full((1, 1), T_STAR)}):
            with pytest.raises(ValueError, match="t_star"):
                compute_free_surface_coefficients(np.zeros((1, 3)), grid, fs_factor="plane_wave", v_p=VP, v_s=VS,
                                                  t_star=t_star)
        with pytest.raises(ValueError, match="Free surface phases"):
            compute_free_surface_coefficients(np.zeros((1, 3)), grid, phases=("PS",))
        with pytest.raises(ValueError, match="fs_factor"):
            compute_free_surface_coefficients(np.zeros((1, 3)), grid, fs_factor="harmonic")


# The change of the threshold by the free surface in a full-waveform solution of the half-space (wavenumber
# integration): X of the event on the section Y = 0, its depth, and the changes for P and for S (SV)
FULL_WAVEFORM = {
    "test_03/TMPL_net_geometryA.txt": [(1500.0, 253.0, -0.298, -0.007), (3000.0, 753.0, -0.673, -0.072),
                                       (7000.0, 753.0, -1.095, -0.150), (5000.0, 1503.0, -0.594, -0.046),
                                       (7000.0, 4003.0, -0.341, -0.033)],
    "test_05/TMPL_net_geometry_Inclined.txt": [(-5000.0, 1503.0, -0.295, -0.055), (-7000.0, 2503.0, -0.602, -0.144),
                                               (-5000.0, 4003.0, -0.198, -0.067), (4000.0, 753.0, -0.370, 0.024),
                                               (7000.0, 1503.0, -0.373, 0.018), (5000.0, 250.0, -0.267, -0.074)],
}

# The factors of P and SH in the same solution for three-component geophones at X = 0 with velocity data: the depth of
# the geophone, X and the depth of the event, and the two factors
FULL_WAVEFORM_WELL = [(20.0, 300.0, 41.0, 1.011, 1.276), (20.0, 600.0, 60.0, 0.933, 1.756),
                      (40.0, 600.0, 41.0, 0.956, 1.571), (40.0, 1000.0, 81.0, 0.940, 1.682),
                      (80.0, 1000.0, 81.0, 1.004, 1.024), (150.0, 600.0, 151.0, 1.000, 1.000)]


class TestThresholds:
    """Minimum detectable magnitudes with the plane-wave factor"""

    @pytest.mark.parametrize("geometry_file", list(FULL_WAVEFORM))
    def test_full_waveform_solution(self, geometry_file):
        """The vertical cable of example 3 and the inclined cable of example 5: the third most sensitive channel, without
        the channels at the ends of the cable, with the corner frequency of 100 Hz."""
        x, z, *expected = np.array(FULL_WAVEFORM[geometry_file]).T
        geometry_df = read_geometry(str(DATA_DIR / geometry_file))
        min_amps_p, min_amps_s = retrieve_min_amps(geometry_df=geometry_df, SNR_p=2, SNR_s=2,
                                                   sample_interval=geometry_df.attrs["gauge_length"])

        def thresholds(**kwargs):
            magnitudes = mag_sensitivity_grid(grid_coords=np.stack([x, np.zeros_like(x), z], axis=1),
                                              velocity_df=VELOCITY.copy(), geometry_df=geometry_df,
                                              min_amps_p=min_amps_p, min_amps_s=min_amps_s, wave_mode="PS",
                                              return_stations=True, **kwargs)
            return np.sort(magnitudes[:, :, 1:-1], axis=2)[:, :, 2]

        change = thresholds(fs_factor="plane_wave") - thresholds(fs_mode="off")
        np.testing.assert_allclose(change, expected, rtol=0, atol=0.15)
        # With the constant factor, the surface changes nothing on these cables
        np.testing.assert_array_equal(thresholds(), thresholds(fs_mode="off"))

    def test_factor_of_each_ray(self):
        """The factor divides the minimum amplitude, with the attenuation of the ray and the corner frequency of the
        phase."""
        geometry_df = cable([0.0, 0.0, 0.0], [1.0, 0.0, 1.0], 21, spacing=5.0)
        grid = np.array([[400.0, 100.0, 900.0], [2500.0, 300.0, 700.0]])
        distances = np.linalg.norm(grid[:, np.newaxis] - geometry_df[["X", "Y", "Z"]].to_numpy(), axis=2)
        min_amps_p, min_amps_s = retrieve_min_amps(geometry_df=geometry_df, SNR_p=2, SNR_s=2, sample_interval=10.0)

        def thresholds(wave_mode, **kwargs):
            return mag_sensitivity_grid(grid_coords=grid, velocity_df=VELOCITY.copy(), geometry_df=geometry_df,
                                        min_amps_p=min_amps_p, min_amps_s=min_amps_s, wave_mode=wave_mode,
                                        f_p_corner=60.0, f_s_corner=40.0, return_stations=True,
                                        **kwargs)[0 if wave_mode == "P" else 1]

        for phase, corner_frequency, t_star in (("P", 60.0, distances / (VP * QP)), ("SV", 40.0, distances / (VS * QS)),
                                                ("SH", 40.0, distances / (VS * QS))):
            factors = coefficients(geometry_df, grid, t_star, corner_frequency)[phase]
            change = thresholds(phase, fs_factor="plane_wave") - thresholds(phase, fs_mode="off")
            np.testing.assert_allclose(change, -2.0 / 3.0 * np.log10(factors), rtol=0, atol=1e-9, err_msg=phase)
            assert np.abs(change).max() > 0.1

    @pytest.mark.parametrize("receivers", ["stations", "cable"])
    def test_stress_drop(self, receivers):
        """An event of the threshold magnitude with its own corner frequency reaches the detection amplitude: the
        threshold is that of the fixed corner frequency of this event. A smaller event does not reach it."""
        stress_drop = 1e6
        if receivers == "stations":
            geometry_df = stations([[0.0, 0.0, 0.0], [300.0, 100.0, 4.0], [-200.0, 400.0, 12.0]])
        else:
            geometry_df = cable([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 11, spacing=10.0)
        grid = np.array([[400.0, 0.0, 900.0], [2500.0, 300.0, 700.0]])
        min_amps_p, min_amps_s = retrieve_min_amps(geometry_df=geometry_df, SNR_p=2, SNR_s=2,
                                                   sample_interval=geometry_df.attrs.get("gauge_length"))
        for wave_mode in PHASES:
            magnitudes = mag_sensitivity_grid(grid_coords=grid, velocity_df=VELOCITY.copy(), geometry_df=geometry_df,
                                              min_amps_p=min_amps_p, min_amps_s=min_amps_s, wave_mode=wave_mode,
                                              return_stations=True, stress_drop=stress_drop, fs_factor="plane_wave",
                                              # A vertical fiber records no SH
                                              strict_nan_check=(receivers, wave_mode) != ("cable", "SH"))
            magnitudes = magnitudes[0 if wave_mode == "P" else 1]
            phase = "P" if wave_mode == "P" else "S"
            checked = 0
            for g, s in np.argwhere(np.isfinite(magnitudes)):
                corner = [float(calculate_corner_frequency(calculate_seismic_moment(magnitudes[g, s] + change), VS,
                                                           stress_drop, phase)) for change in (0.0, -0.01)]
                needed = [self.needed_magnitude(geometry_df, grid[g:g + 1], wave_mode, fc, min_amps_p, min_amps_s)[0, s]
                          for fc in corner]
                # The iteration interpolates the factor between corner frequencies
                assert needed[0] == pytest.approx(magnitudes[g, s], abs=0.01)
                assert needed[1] > magnitudes[g, s] - 0.01
                checked += 1
            assert checked == 0 if (receivers, wave_mode) == ("cable", "SH") else checked > 5

    @staticmethod
    def needed_magnitude(geometry_df, grid, wave_mode, corner_frequency, min_amps_p, min_amps_s):
        """Magnitude that reaches the detection amplitude with the pulse of an omega-squared source with the corner
        frequency ``corner_frequency``."""
        v, q = (VP, QP) if wave_mode == "P" else (VS, QS)
        coords = geometry_df[["X", "Y", "Z"]].to_numpy()
        r = np.linalg.norm(grid[:, np.newaxis] - coords, axis=2)
        magnitudes = mag_sensitivity_grid(grid_coords=grid, velocity_df=VELOCITY.copy(), geometry_df=geometry_df,
                                          min_amps_p=min_amps_p, min_amps_s=min_amps_s, wave_mode=wave_mode,
                                          f_p_corner=corner_frequency, f_s_corner=corner_frequency,
                                          return_stations=True, fs_factor="plane_wave")[0 if wave_mode == "P" else 1]
        # The source spectrum at the representative frequency, which the fixed corner frequency leaves out
        f = np.minimum(v * q / (np.pi * r), corner_frequency)
        return magnitudes + 2.0 / 3.0 * np.log10(1.0 + (f / corner_frequency)**2)

    def test_stress_drop_thresholds_by_bisection(self, monkeypatch):
        """The thresholds of the channels near the surface are those that bisection finds between a magnitude that the
        channel does not record and one that it records."""
        geometry_df = cable([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 21, spacing=5.0)
        grid = np.array([[3000.0, 0.0, 800.0], [100.0, 0.0, 2000.0], [6000.0, 0.0, 400.0]])
        min_amps_p, min_amps_s = retrieve_min_amps(geometry_df=geometry_df, SNR_p=2, SNR_s=2, sample_interval=10.0)
        calls = []
        original = homo.solve_threshold_moment

        def recorded(moment_at_corner, corner_of_moment, **kwargs):
            calls.append((moment_at_corner, corner_of_moment, original(moment_at_corner, corner_of_moment, **kwargs)))
            return calls[-1][2]

        monkeypatch.setattr(homo, "solve_threshold_moment", recorded)
        mag_sensitivity_grid(grid_coords=grid, velocity_df=VELOCITY.copy(), geometry_df=geometry_df,
                             min_amps_p=min_amps_p, min_amps_s=min_amps_s, wave_mode="PS", stress_drop=1e6,
                             fs_factor="plane_wave", return_stations=True)
        compared = 0
        for moment_at_corner, corner_of_moment, m0 in calls:
            finite = np.isfinite(m0)

            def residual(u):
                with np.errstate(all="ignore"):
                    return np.log(moment_at_corner(corner_of_moment(np.exp(u)))) - u

            low, high = np.log(np.where(finite, m0, 1.0)) - 1.5, np.log(np.where(finite, m0, 1.0)) + 1.5
            # Where the threshold is the only one between these magnitudes
            bracket = finite & (residual(low) > 0) & (residual(high) < 0)
            for _ in range(60):
                middle = 0.5 * (low + high)
                above = residual(middle) > 0
                low, high = np.where(above, middle, low), np.where(above, high, middle)
            np.testing.assert_allclose(np.log(m0[bracket]), low[bracket], rtol=0, atol=1e-9)
            compared += bracket.sum()
        assert len(calls) == 3 and compared > 80


class TestOption:
    def test_names(self):
        assert normalize_fs_factor() == normalize_fs_factor(" Constant ") == "constant"
        assert normalize_fs_factor("PLANE_WAVE") == "plane_wave"
        with pytest.raises(ValueError, match="Invalid fs_factor 'double'"):
            normalize_fs_factor("double")
        parameters = dict(min_SNR_p=2, min_SNR_s=2, min_stations_p=1, min_stations_s=1)
        assert DetectionParameters(**parameters).fs_factor == "constant"
        params = DetectionParameters(**parameters, fs_factor="Plane_Wave")
        params.validate()
        assert params.fs_factor == "plane_wave"
        with pytest.raises(ValueError, match="Invalid fs_factor"):
            DetectionParameters(**parameters, fs_factor="double").validate()

    @pytest.mark.parametrize("fs_factor", [None, "constant", "plane_wave"])
    def test_detection_parameters_pass_it_on(self, fs_factor):
        """None, as a parameter file can give it, is the constant factor."""
        geometry_df = cable([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 11, spacing=10.0)
        grid = np.array([[2000.0, 0.0, 600.0], [0.0, 10.0, 1500.0]])
        params = DetectionParameters(min_SNR_p=2, min_SNR_s=2, min_stations_p=3, min_stations_s=3, fs_factor=fs_factor)
        got = get_mag_sensitivity(grid_coords=grid, geometry_df=geometry_df, velocity_df=VELOCITY.copy(), params=params,
                                  wave_mode="P")
        min_amps_p, min_amps_s = retrieve_min_amps(geometry_df=geometry_df, SNR_p=2, SNR_s=2, sample_interval=10.0)
        expected = {factor: np.sort(mag_sensitivity_grid(
            grid_coords=grid, velocity_df=VELOCITY.copy(), geometry_df=geometry_df, min_amps_p=min_amps_p,
            min_amps_s=min_amps_s, wave_mode="P", fs_factor=factor, return_stations=True)[0], axis=1)[:, 2]
            for factor in ("constant", "plane_wave")}
        np.testing.assert_array_equal(np.ravel(got), expected[fs_factor or "constant"])
        assert np.abs(expected["plane_wave"] - expected["constant"]).max() > 0.1

    def test_default_is_the_constant_factor(self):
        """2 at the surface and 1 elsewhere for every phase, as before the option, without the velocities."""
        geometry_df = stations([[0.0, 0.0, 0.0], [0.0, 0.0, 20.0]])
        grid = np.array([[100.0, 0.0, 500.0], [900.0, 0.0, 50.0]])
        coords = geometry_df[["X", "Y", "Z"]].to_numpy()
        default = compute_free_surface_coefficients(coords, grid, geometry_df=geometry_df)
        function = compute_free_surface_coefficients(coords, grid, geometry_df=geometry_df, return_function=True)
        assert list(default) == list(PHASES)
        for phase in PHASES:
            np.testing.assert_array_equal(default[phase], [[2.0, 1.0], [2.0, 1.0]])
            np.testing.assert_array_equal(function(phase, 30.0), default[phase])

    def test_constant_does_not_import_numba(self):
        """Numba needs some seconds to start, so only the plane-wave factor imports it."""
        code = ("import sys, numpy as np, pandas as pd\n"
                "from pynetdesign.modelling.homo import mag_sensitivity_grid\n"
                "velocity = pd.DataFrame({'Depth': [0.0], 'Vp': [4300.0], 'VpVsRatio': [1.73], 'Qp': [100.0],"
                " 'Qs': [50.0], 'Rho': [2300.0]})\n"
                "for fs_factor in ('constant', 'plane_wave'):\n"
                "    mag_sensitivity_grid(grid_coords=np.array([[0.0, 0.0, 900.0]]), velocity_df=velocity,\n"
                "                         station_coords=np.zeros((1, 3)), min_amps_p=1e-9, min_amps_s=1e-9,\n"
                "                         min_stations_p=1, min_stations_s=1, amps_type='velocity', fs_factor=fs_factor)\n"
                "    print('numba' in sys.modules)\n")
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                                cwd=Path(__file__).resolve().parents[1])
        assert result.stdout.split() == ["False", "True"]
