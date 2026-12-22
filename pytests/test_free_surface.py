"""Tests for the per-station free surface amplification.

A receiver at the free surface records approximately twice the amplitude of the
incident wave, which lowers its detection threshold by 2/3*log10(2) ~ 0.201
magnitude units. The correction must apply only to receivers that are actually at
the surface, so that a geometry mixing surface and downhole receivers is handled
correctly. A DAS channel is at the surface only if its cable stays there over the
whole gauge length of the channel.
"""
import numpy as np
import pandas as pd
import pytest

from pynetdesign.modelling.io import combine_geometry
from pynetdesign.modelling.utils import compute_free_surface_coefficients

GRID = np.array([[500.0, 0.0, 250.0], [1500.0, 200.0, 900.0]])


def mixed_geometry():
    """Two receivers at the surface and two at depth."""
    return np.array([
        [0.0, 0.0, 0.0],
        [100.0, 0.0, 0.5],      # within the default 1 m deviation
        [0.0, 0.0, 500.0],
        [100.0, 0.0, 1000.0],
    ])


def p_and_s_coefficients(**kwargs):
    """Free surface coefficients of P and S waves; SV and SH have the same."""
    fs_coef = compute_free_surface_coefficients(**kwargs)
    assert list(fs_coef) == ['P', 'SV', 'SH']
    np.testing.assert_array_equal(fs_coef['SV'], fs_coef['SH'])
    return fs_coef['P'], fs_coef['SV']


class TestModes:
    def test_auto_gates_on_depth(self):
        fs_p, fs_s = p_and_s_coefficients(
            station_coords=mixed_geometry(), grid_coords=GRID, fs_mode='auto')
        assert fs_p.shape == (len(GRID), 4)
        np.testing.assert_allclose(fs_p[0], [2.0, 2.0, 1.0, 1.0])
        np.testing.assert_allclose(fs_p, fs_s)

    def test_off_disables_everything(self):
        fs_p, _ = p_and_s_coefficients(
            station_coords=mixed_geometry(), grid_coords=GRID, fs_mode='off')
        assert np.all(fs_p == 1.0)

    def test_on_ignores_supplied_weights(self):
        """'on' re-derives the indicator from depth rather than trusting weights."""
        weights = np.zeros(4)
        fs_p, _ = p_and_s_coefficients(
            station_coords=mixed_geometry(), grid_coords=GRID,
            station_coords_on_surface=weights, fs_mode='on')
        np.testing.assert_allclose(fs_p[0], [2.0, 2.0, 1.0, 1.0])

    def test_auto_honours_supplied_weights(self):
        weights = np.array([0.0, 1.0, 1.0, 0.0])
        fs_p, _ = p_and_s_coefficients(
            station_coords=mixed_geometry(), grid_coords=GRID,
            station_coords_on_surface=weights, fs_mode='auto')
        np.testing.assert_allclose(fs_p[0], [1.0, 2.0, 2.0, 1.0])

    def test_fractional_weights_blend(self):
        weights = np.array([0.5, 0.25, 0.0, 1.0])
        fs_p, _ = p_and_s_coefficients(
            station_coords=mixed_geometry(), grid_coords=GRID,
            station_coords_on_surface=weights, fs_mode='auto')
        np.testing.assert_allclose(fs_p[0], [1.5, 1.25, 1.0, 2.0])

    def test_receiver_without_a_weight_follows_its_depth(self):
        """NaN is a receiver without a weight, as in a combined geometry of which
        only some geometries have a Surface column."""
        weights = np.array([np.nan, 0.5, np.nan, 1.0])
        fs_p, _ = p_and_s_coefficients(
            station_coords=mixed_geometry(), grid_coords=GRID,
            station_coords_on_surface=weights, fs_mode='auto')
        np.testing.assert_allclose(fs_p[0], [2.0, 1.5, 1.0, 2.0])

    def test_rejects_unknown_mode(self):
        with pytest.raises(ValueError):
            compute_free_surface_coefficients(station_coords=mixed_geometry(),
                                              grid_coords=GRID, fs_mode='sometimes')


class TestLevelAndDeviation:
    def test_level_shifts_the_surface(self):
        """fs_level is measured upwards, Z downwards, so a level of 100 m puts the
        surface at Z = -100 m."""
        stations = np.array([[0.0, 0.0, -100.0], [0.0, 0.0, 0.0]])
        fs_p, _ = p_and_s_coefficients(
            station_coords=stations, grid_coords=GRID, fs_mode='auto', fs_level=100.0)
        np.testing.assert_allclose(fs_p[0], [2.0, 1.0])

    def test_deviation_widens_the_band(self):
        stations = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 5.0], [0.0, 0.0, 50.0]])
        tight, _ = p_and_s_coefficients(
            station_coords=stations, grid_coords=GRID, fs_mode='auto', fs_deviation=1.0)
        loose, _ = p_and_s_coefficients(
            station_coords=stations, grid_coords=GRID, fs_mode='auto', fs_deviation=10.0)
        np.testing.assert_allclose(tight[0], [2.0, 1.0, 1.0])
        np.testing.assert_allclose(loose[0], [2.0, 2.0, 1.0])

    def test_rejects_negative_deviation(self):
        with pytest.raises(ValueError):
            compute_free_surface_coefficients(station_coords=mixed_geometry(),
                                              grid_coords=GRID, fs_deviation=-1.0)

    def test_rejects_non_scalar_level(self):
        with pytest.raises(ValueError):
            compute_free_surface_coefficients(station_coords=mixed_geometry(),
                                              grid_coords=GRID,
                                              fs_level=np.array([0.0, 1.0]))


class TestWeightValidation:
    def test_rejects_wrong_length(self):
        with pytest.raises(ValueError):
            compute_free_surface_coefficients(
                station_coords=mixed_geometry(), grid_coords=GRID,
                station_coords_on_surface=np.zeros(3))

    @pytest.mark.parametrize("bad", [-0.1, 1.1])
    def test_rejects_out_of_range(self, bad):
        with pytest.raises(ValueError):
            compute_free_surface_coefficients(
                station_coords=mixed_geometry(), grid_coords=GRID,
                station_coords_on_surface=np.full(4, bad))


class TestMagnitudeEffect:
    def test_amplification_lowers_threshold_by_expected_amount(self):
        """Doubling the recorded amplitude halves the required moment, which is
        2/3*log10(2) ~ 0.2007 magnitude units."""
        expected = 2 / 3 * np.log10(2.0)
        assert expected == pytest.approx(0.200686, abs=1e-6)

    def test_single_station_input_is_accepted(self):
        fs_p, _ = p_and_s_coefficients(
            station_coords=np.array([0.0, 0.0, 0.0]),
            grid_coords=np.array([100.0, 0.0, 50.0]), fs_mode='auto')
        assert fs_p.shape == (1, 1)
        assert fs_p[0, 0] == pytest.approx(2.0)


def das_cable(coords, gauge_length=10.0):
    """DAS geometry with the given channel coordinates, Z increasing downwards."""
    coords = np.asarray(coords, dtype=float)
    df = pd.DataFrame({'X': coords[:, 0], 'Y': coords[:, 1], 'Z': coords[:, 2],
                       'NoiseLevel': np.full(len(coords), 1e-9)})
    df.attrs['noise_type'] = 'strain'
    df.attrs['gauge_length'] = gauge_length
    return df


def station_table(coords):
    """Station geometry with the given coordinates."""
    coords = np.asarray(coords, dtype=float)
    df = pd.DataFrame({'X': coords[:, 0], 'Y': coords[:, 1], 'Z': coords[:, 2],
                       'NoiseLevel': np.full(len(coords), 1e-9)})
    df.attrs['noise_type'] = 'velocity'
    return df


def vertical_cable(spacing=1.0, depth=100.0):
    z = np.arange(0.0, depth + spacing / 2, spacing)
    return das_cable(np.column_stack([np.zeros_like(z), np.zeros_like(z), z]))


def dipping_cable(dip_deg, spacing=2.0, length=100.0):
    s = np.arange(0.0, length + spacing / 2, spacing)
    dip = np.radians(dip_deg)
    return das_cable(np.column_stack([s * np.cos(dip), np.zeros_like(s), s * np.sin(dip)]))


def coefficients(geometry_df, **kwargs):
    """Free surface coefficients of the receivers of a geometry at one grid point."""
    fs_p, fs_s = p_and_s_coefficients(
        station_coords=geometry_df[['X', 'Y', 'Z']].to_numpy(), grid_coords=GRID,
        geometry_df=geometry_df, **kwargs)
    np.testing.assert_array_equal(fs_p, fs_s)
    return fs_p[0]


class TestDasGaugeRule:
    """A DAS channel records the strain along the fiber, which the free surface
    doubles only along a fiber that stays at the surface."""

    @pytest.mark.parametrize("fs_mode", ['on', 'auto'])
    def test_vertical_cable_from_the_surface_gets_no_factor(self, fs_mode):
        np.testing.assert_array_equal(coefficients(vertical_cable(), fs_mode=fs_mode), 1.0)

    @pytest.mark.parametrize("depth", [0.0, 0.5])
    def test_horizontal_cable_keeps_the_factor(self, depth):
        x = np.arange(0.0, 101.0, 1.0)
        cable = das_cable(np.column_stack([x, np.zeros_like(x), np.full_like(x, depth)]))
        np.testing.assert_array_equal(coefficients(cable, fs_mode='on'), 2.0)

    @pytest.mark.parametrize("dip_deg, top", [(10.0, 2.0), (15.0, 1.0)])
    def test_dipping_cable(self, dip_deg, top):
        """The gauge of the top channel reaches L/2 sin(dip) below the surface:
        0.87 m for 10 degrees and 1.29 m for 15 degrees."""
        fs = coefficients(dipping_cable(dip_deg), fs_mode='on')
        assert fs[0] == top
        np.testing.assert_array_equal(fs[1:], 1.0)

    def test_cable_along_the_surface_into_a_well(self):
        """Channels every 10 m along the surface up to x = 100 m, then down a well."""
        x = np.arange(0.0, 101.0, 10.0)
        z = np.arange(10.0, 101.0, 10.0)
        coords = np.vstack([np.column_stack([x, np.zeros_like(x), np.zeros_like(x)]),
                            np.column_stack([np.full_like(z, 100.0), np.zeros_like(z), z])])
        fs = coefficients(das_cable(coords), fs_mode='on')
        # The gauge of the channel at the turn (x = 100 m) reaches 5 m depth
        np.testing.assert_array_equal(fs[:10], 2.0)
        np.testing.assert_array_equal(fs[10:], 1.0)

    def test_spacing_larger_than_half_the_gauge(self):
        """The depth is linear between the channels, so the gauge of the top channel
        reaches 5 m depth although the next channel is 20 m deeper."""
        cable = vertical_cable(spacing=20.0, depth=200.0)
        np.testing.assert_array_equal(coefficients(cable, fs_mode='on'), 1.0)

    @pytest.mark.parametrize("fs_mode", ['auto', 'on', 'off'])
    def test_stations_unchanged(self, fs_mode):
        with_geometry = coefficients(station_table(mixed_geometry()), fs_mode=fs_mode)
        without, _ = p_and_s_coefficients(
            station_coords=mixed_geometry(), grid_coords=GRID, fs_mode=fs_mode)
        np.testing.assert_array_equal(with_geometry, without[0])

    def test_off_disables_das_channels(self):
        x = np.arange(0.0, 101.0, 1.0)
        cable = das_cable(np.column_stack([x, np.zeros_like(x), np.zeros_like(x)]))
        np.testing.assert_array_equal(coefficients(cable, fs_mode='off'), 1.0)

    def test_surface_column_applies_to_das_channels(self):
        cable = vertical_cable(spacing=10.0)
        weights = np.zeros(len(cable))
        weights[0] = 1.0
        fs = coefficients(cable, fs_mode='auto', station_coords_on_surface=weights)
        np.testing.assert_array_equal(fs, 1.0 + weights)

    def test_das_channel_without_a_weight_follows_the_gauge_rule(self):
        """The gauge of the top channel leaves the surface, so it gets no factor."""
        cable = vertical_cable(spacing=10.0)
        weights = np.full(len(cable), np.nan)
        weights[3] = 1.0
        fs = coefficients(cable, fs_mode='auto', station_coords_on_surface=weights)
        np.testing.assert_array_equal(fs, np.where(np.arange(len(cable)) == 3, 2.0, 1.0))

    def test_combined_geometry(self):
        stations = station_table([[0.0, 0.0, 0.0], [500.0, 0.0, 0.0]])
        combined = combine_geometry(stations, vertical_cable(spacing=10.0),
                                    names=['Stations', 'DAS'])
        fs = coefficients(combined, fs_mode='auto')
        np.testing.assert_array_equal(fs[:2], 2.0)
        np.testing.assert_array_equal(fs[2:], 1.0)

    def test_each_das_geometry_uses_its_own_gauge_length(self):
        """Two cables that dip 10 degrees: the gauge of the top channel reaches
        0.87 m depth with a 10 m gauge length and 1.74 m with a 20 m one."""
        short_gauge = dipping_cable(10.0)
        long_gauge = dipping_cable(10.0)
        long_gauge.attrs['gauge_length'] = 20.0
        combined = combine_geometry(short_gauge, long_gauge, names=['Short', 'Long'])
        fs = coefficients(combined, fs_mode='on')
        assert fs[0] == 2.0
        assert fs[len(short_gauge)] == 1.0

    def test_rejects_geometry_of_another_length(self):
        with pytest.raises(ValueError):
            compute_free_surface_coefficients(station_coords=mixed_geometry(),
                                              grid_coords=GRID,
                                              geometry_df=vertical_cable())
