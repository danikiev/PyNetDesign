"""Tests for the gauge response of a DAS channel.

A DAS channel records the difference of the motion along the fibre between the two
ends of its gauge, not the motion at one point. Its minimum amplitude is therefore
divided by the gauge response G, the peak of its record over the peak of the record
of a geophone along the fibre, for the pulse of the event. This raises its minimum
moment magnitude by 2/3*log10(1/G). The package keeps a table of G, which must match
the records computed again.
"""
import numpy as np
import pandas as pd
import pytest

from pynetdesign.modelling import homo
from pynetdesign.modelling.homo import calculate_M0, mag_sensitivity_grid
from pynetdesign.modelling.io import combine_geometry
from pynetdesign.modelling.utils import (
    DAS_RECORD_TABLE_FILE,
    DAS_RECORD_X,
    DAS_RECORD_Y,
    das_gauge_lengths,
    das_record_response,
    das_record_table,
    get_phase_station_directionality,
)

RECORDS = ('velocity', 'displacement')

VELOCITY = pd.DataFrame({
    'Depth': [0], 'Vp': [4300.0], 'VpVsRatio': [1.73], 'Qp': [100.0], 'Qs': [50.0],
    'Rho': [2300.0], 'Ep': [0.0], 'Dt': [0.0], 'Gm': [0.0],
})
V_P = 4300.0
Q_P = 100.0


def response(x, y, record):
    """G at x = f_c t* and y = L s / t*, with t* = 1 s and L = 1 m."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    return np.array([das_record_response(xi, 1.0, np.array([1.0]), np.array([[yi]]), record=record)[0, 0]
                     for xi, yi in zip(x.ravel(), y.ravel())]).reshape(x.shape)


def vertical_cable(noise_type='strain rate', n=11, spacing=100.0, top=50.0, gauge_length=10.0):
    """Vertical DAS cable below the free surface, Z increasing downwards."""
    df = pd.DataFrame({
        'Name': [f"C{i+1}" for i in range(n)],
        'X': np.zeros(n), 'Y': np.zeros(n), 'Z': top + np.arange(n) * spacing,
        'NoiseLevel': np.full(n, 1e-9),
    })
    df.attrs['noise_type'] = noise_type
    if gauge_length is not None:
        df.attrs['gauge_length'] = gauge_length
    df.attrs['_is_combined'] = False
    return df


def station_table():
    """Three three-component stations at the surface."""
    df = pd.DataFrame({
        'Name': ['A', 'B', 'C'],
        'X': [0.0, 1000.0, 500.0], 'Y': [0.0, 0.0, 866.0], 'Z': [0.0, 0.0, 0.0],
        'NoiseLevel': np.full(3, 1e-10),
    })
    df.attrs['noise_type'] = 'velocity'
    df.attrs['_is_combined'] = False
    return df


GRID = np.array([[300.0, 0.0, 250.0], [800.0, 400.0, 900.0], [1500.0, -200.0, 1700.0],
                 [50.0, 0.0, 2000.0]])


class TestTable:
    def test_table_matches_records_computed_again(self):
        i = np.array([0, 30, 56, 85, 112])
        j = np.array([0, 25, 45, 70, 90])
        again = das_record_table(x=DAS_RECORD_X[i], y=DAS_RECORD_Y[j])
        for record in RECORDS:
            # The table holds G at its nodes
            np.testing.assert_allclose(response(DAS_RECORD_X[i][:, None], DAS_RECORD_Y[j][None, :], record),
                                       again[record], rtol=1e-12)
        with np.load(DAS_RECORD_TABLE_FILE) as table:
            np.testing.assert_allclose(table['pulse_peak'][:, i], again['pulse_peak'], rtol=1e-12)

    def test_interpolation_between_the_nodes(self):
        i = np.arange(3, 112, 12)
        j = np.arange(2, 90, 11)
        x = np.sqrt(DAS_RECORD_X[i] * DAS_RECORD_X[i + 1])
        y = np.sqrt(DAS_RECORD_Y[j] * DAS_RECORD_Y[j + 1])
        exact = das_record_table(x=x, y=y)
        for record in RECORDS:
            np.testing.assert_allclose(response(x[:, None], y[None, :], record), exact[record], rtol=1e-2)

    def test_short_gauge_is_proportional_to_y(self):
        x = np.array([1e-3, 0.1, 1.0, 10.0])
        y = np.array([1e-4, 1e-5])
        exact = das_record_table(x=x, y=y)
        for record in RECORDS:
            g = response(x[:, None], y[None, :], record)
            per_y = response(x, DAS_RECORD_Y[0], record) / DAS_RECORD_Y[0]
            np.testing.assert_allclose(g / y, np.outer(per_y, np.ones_like(y)), rtol=1e-12)
            np.testing.assert_allclose(g, exact[record], rtol=1e-2)

    def test_long_displacement_pulse_is_proportional_to_x(self):
        """Below the smallest x, the gauge records only the slope of the displacement pulse."""
        y = np.array([0.01, 1.0, 30.0])
        exact = das_record_table(x=[1e-5], y=y)['displacement'][0]
        g = response(1e-5, y, 'displacement')
        np.testing.assert_allclose(g, exact, rtol=0.05)
        np.testing.assert_allclose(response(1e-6, y, 'displacement'), g / 10, rtol=1e-12)

    def test_known_values(self):
        """P from 1000 m with Vp 4300 m/s, Qp 100 and f_c 100 Hz on a 10 m gauge along the ray."""
        assert response(0.2326, 1.0, 'velocity') == pytest.approx(1.04, abs=0.01)
        assert response(0.2326, 1.0, 'displacement') == pytest.approx(0.79, abs=0.01)


class TestCloseToTheEvent:
    """Beyond the largest y of the table, G depends only on x y = f_c L s."""

    @pytest.mark.parametrize("record", RECORDS)
    def test_table_is_unchanged_up_to_its_largest_y(self, record):
        with np.load(DAS_RECORD_TABLE_FILE) as table:
            np.testing.assert_allclose(response(DAS_RECORD_X[:, None], DAS_RECORD_Y[None, :], record),
                                       table[record], rtol=1e-12)

    def test_long_delay_matches_records_computed_again(self):
        x = np.geomspace(1e-4, 30.0, 12)
        y = np.array([31.0, 60.0, 120.0])
        exact = das_record_table(x=x, y=y)
        for record in RECORDS:
            np.testing.assert_allclose(response(x[:, None], y[None, :], record), exact[record], rtol=0.06)

    @pytest.mark.parametrize("t_star", [0.0, 1e-6])
    def test_pulse_without_attenuation(self, t_star):
        """For t* close to zero, G is that of the source pulse, here with L s = 1 s."""
        w = np.geomspace(1e-3, 100.0, 201)[:, None]  # 2 pi f_c L s
        exact = {'displacement': np.where(w < 1.0, w * np.exp(1.0 - w), 1.0),
                 'velocity': np.where(w < 1.0, 1.0, 1.0 + (w - 1.0) * np.exp(-w))}
        for record in RECORDS:
            g = das_record_response(w / (2 * np.pi), np.full_like(w, t_star), np.array([1.0]),
                                    np.ones_like(w), record=record)
            np.testing.assert_allclose(g, exact[record], rtol=0.06)


class TestResponse:
    def test_stations_have_unit_response(self):
        g = das_record_response(100.0, np.full((2, 3), 0.002), np.array([np.nan, 10.0, np.nan]),
                                np.full((2, 3), 1.0 / V_P))
        np.testing.assert_array_equal(g[:, [0, 2]], 1.0)
        assert np.all(np.isfinite(g[:, 1]))

    @pytest.mark.parametrize("record", RECORDS)
    def test_wave_perpendicular_to_the_fiber_is_nan(self, record):
        g = das_record_response(100.0, np.full((1, 2), 0.002), np.array([10.0, 10.0]),
                                np.array([[0.0, 1e-20]]), record=record)
        assert np.all(np.isnan(g))

    def test_rejects_an_unknown_record(self):
        with pytest.raises(ValueError, match="Record"):
            das_record_response(100.0, 0.002, np.array([10.0]), np.array([[1.0 / V_P]]), record='strain')

    def test_gauge_lengths_of_a_combined_geometry(self):
        """Each DAS geometry keeps its own gauge length, and the stations get NaN."""
        combined = combine_geometry(station_table(), vertical_cable(n=4, gauge_length=10.0),
                                    vertical_cable(n=2, gauge_length=5.0), names=['S', 'D1', 'D2'])
        np.testing.assert_array_equal(das_gauge_lengths(combined, len(combined)),
                                      [np.nan] * 3 + [10.0] * 4 + [5.0] * 2)
        assert np.all(np.isnan(das_gauge_lengths(station_table(), 3)))
        assert np.all(np.isnan(das_gauge_lengths(None, 3)))

    def test_fiber_cosines(self):
        geom = vertical_cable(n=3)
        coords = geom[['X', 'Y', 'Z']].to_numpy()
        coefficients, cosines = get_phase_station_directionality(coords, GRID, geometry_df=geom,
                                                                 return_fiber_cosines=True)
        rays = GRID[:, None, :] - coords[None, :, :]
        np.testing.assert_allclose(cosines, np.abs(rays[..., 2]) / np.linalg.norm(rays, axis=2), rtol=1e-12)
        assert set(coefficients) == {'P', 'SV', 'SH'}
        stations = station_table()
        _, cosines = get_phase_station_directionality(stations[['X', 'Y', 'Z']].to_numpy(), GRID,
                                                      geometry_df=stations, return_fiber_cosines=True)
        assert np.all(np.isnan(cosines))


class TestSeismicMoment:
    @pytest.mark.parametrize("amps_type,record", [('strain rate', 'velocity'), ('strain', 'displacement')])
    @pytest.mark.parametrize("f", [None, 10.0])
    def test_moment_is_divided_by_the_gauge_response(self, amps_type, record, f):
        r = np.array([[400.0, 1200.0], [900.0, 2500.0]])
        amps = np.full_like(r, 2e-8)
        gauge_length = np.array([10.0, 30.0])
        slowness = np.array([[0.9, 0.3], [0.5, 0.99]]) / V_P
        kwargs = dict(density=2300.0, v=V_P, Q=Q_P, rad_pattern=0.52, r=r, amps=amps, f=f,
                      fcorner=50.0, amps_type=amps_type)
        with_g = calculate_M0(**kwargs, gauge_length=gauge_length, apparent_slowness=slowness)
        # G takes the corner frequency, also when the frequency is fixed
        g = das_record_response(50.0, r / (V_P * Q_P), gauge_length, slowness, record=record)
        np.testing.assert_allclose(with_g, calculate_M0(**kwargs) / g, rtol=1e-12)
        assert np.all(g != 1.0)

    def test_stations_are_unchanged(self):
        r = np.array([[400.0, 1200.0]])
        kwargs = dict(density=2300.0, v=V_P, Q=Q_P, rad_pattern=0.52, r=r, amps=np.full_like(r, 2e-8),
                      amps_type='velocity')
        np.testing.assert_array_equal(
            calculate_M0(**kwargs, gauge_length=np.array([np.nan, np.nan]), apparent_slowness=r / V_P),
            calculate_M0(**kwargs))


class TestSensitivityGrid:
    @staticmethod
    def run(geometry_df, wave_mode, **kwargs):
        amps = np.full(len(geometry_df), 2e-8)
        return mag_sensitivity_grid(grid_coords=GRID, velocity_df=VELOCITY, geometry_df=geometry_df,
                                    min_amps_p=amps, min_amps_s=amps, wave_mode=wave_mode,
                                    fs_mode='off', return_stations=True, **kwargs)

    @pytest.mark.parametrize("noise_type,record", [('strain rate', 'velocity'), ('strain', 'displacement')])
    @pytest.mark.parametrize("f_p", [None, 10.0])
    def test_magnitude_rises_by_two_thirds_log_of_one_over_g(self, noise_type, record, f_p):
        das = vertical_cable(noise_type)
        # The same channels without a gauge length, projected onto the cable
        projected = vertical_cable(noise_type, gauge_length=None)
        with_g = self.run(das, 'P', f_p=f_p, f_p_corner=60.0)[0]
        without_g = self.run(projected, 'P', f_p=f_p, f_p_corner=60.0, use_station_directionality=True)[0]
        coords = das[['X', 'Y', 'Z']].to_numpy()
        rays = GRID[:, None, :] - coords[None, :, :]
        r = np.linalg.norm(rays, axis=2)
        g = das_record_response(60.0, r / (V_P * Q_P), np.full(len(das), 10.0), np.abs(rays[..., 2]) / r / V_P,
                                record=record)
        np.testing.assert_allclose(with_g - without_g, 2 / 3 * np.log10(1 / g), rtol=1e-9, atol=1e-12)

    @pytest.mark.parametrize("stress_drop", [None, 1e6])
    def test_less_attenuation_does_not_raise_the_magnitude(self, stress_drop):
        """P of events up to 30 m from the cable of example 3, with three channels."""
        das = vertical_cable('strain', n=101, spacing=10.0, top=0.0)
        grid = np.array([[d, 0.0, 502.5] for d in (0.0, 5.0, 10.0, 20.0, 30.0)])
        strong, weak = (mag_sensitivity_grid(grid_coords=grid, velocity_df=VELOCITY.assign(Qp=q), geometry_df=das,
                                             min_amps_p=np.full(len(das), 1e-7), min_stations_p=3, wave_mode='P',
                                             fs_mode='off', stress_drop=stress_drop)
                        for q in (100.0, 300.0))
        assert np.all(weak <= strong)

    def test_sv_perpendicular_to_a_vertical_cable_is_undetectable(self):
        """A horizontal ray moves the whole gauge of a vertical cable together."""
        das = vertical_cable()
        grid = np.array([[400.0, 0.0, das['Z'].iloc[3]]])
        sv = mag_sensitivity_grid(grid_coords=grid, velocity_df=VELOCITY, geometry_df=das,
                                  min_amps_p=np.full(len(das), 2e-8), min_amps_s=np.full(len(das), 2e-8),
                                  wave_mode='SV', fs_mode='off', return_stations=True)[1, 0]
        assert np.isnan(sv[3])
        assert np.all(np.isfinite(np.delete(sv, 3)))

    def test_stations_do_not_use_the_gauge_response(self, monkeypatch):
        def fail(*args, **kwargs):
            raise AssertionError("das_record_response must not be called for stations")
        monkeypatch.setattr(homo, 'das_record_response', fail)
        result = self.run(station_table(), 'PS')
        assert np.all(np.isfinite(result))
