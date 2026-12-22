"""Tests for the network detectability criterion.

The network threshold at a grid point is the N-th smallest per-station threshold,
so that the event is required to be detected on at least N receivers. For joint
P and S detection the stricter of the two thresholds applies.
"""
from pathlib import Path

import numpy as np
import pytest

from pynetdesign.modelling.classes import DetectionParameters
from pynetdesign.modelling.core import get_mag_sensitivity
from pynetdesign.modelling.io import read_geometry, read_velocity
from pynetdesign.modelling.utils import check_min_stations, mag_detectable

# The four surface stations of example 2
EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "homo" / "test_02"


def stations_grid(p_values, s_values):
    """Build a (2, n_grid, n_stations) array from per-station values."""
    p = np.asarray(p_values, dtype=float)
    s = np.asarray(s_values, dtype=float)
    if p.ndim == 1:
        p = p[np.newaxis, :]
    if s.ndim == 1:
        s = s[np.newaxis, :]
    return np.stack([p, s])


class TestNthSmallest:
    def test_p_mode_picks_nth_smallest(self):
        mw = stations_grid([0.5, -1.0, 0.2, -0.4], [9.0, 9.0, 9.0, 9.0])
        # sorted P: -1.0, -0.4, 0.2, 0.5
        assert mag_detectable(mw, min_stations_p=1, wave_mode='P')[0] == pytest.approx(-1.0)
        assert mag_detectable(mw, min_stations_p=2, wave_mode='P')[0] == pytest.approx(-0.4)
        assert mag_detectable(mw, min_stations_p=3, wave_mode='P')[0] == pytest.approx(0.2)
        assert mag_detectable(mw, min_stations_p=4, wave_mode='P')[0] == pytest.approx(0.5)

    def test_more_stations_required_means_higher_threshold(self):
        mw = stations_grid(np.linspace(-2.0, 1.0, 8), np.full(8, 9.0))
        thresholds = [mag_detectable(mw, min_stations_p=n, wave_mode='P')[0]
                      for n in range(1, 9)]
        assert np.all(np.diff(thresholds) > 0)

    @pytest.mark.parametrize("mode", ["S", "SV", "SH"])
    def test_s_family_modes_use_the_s_row(self, mode):
        mw = stations_grid([9.0, 9.0, 9.0], [0.3, -0.7, 0.1])
        assert mag_detectable(mw, min_stations_s=2, wave_mode=mode)[0] == pytest.approx(0.1)

    def test_default_is_three_stations(self):
        mw = stations_grid([0.5, -1.0, 0.2, -0.4], [0.5, -1.0, 0.2, -0.4])
        assert mag_detectable(mw, wave_mode='P')[0] == pytest.approx(0.2)


class TestJointDetection:
    def test_ps_takes_the_stricter_branch(self):
        mw = stations_grid([0.0, 0.0, 0.0], [-1.0, -1.0, -1.0])
        # P needs the larger magnitude, so P governs
        assert mag_detectable(mw, min_stations_p=3, min_stations_s=3,
                              wave_mode='PS')[0] == pytest.approx(0.0)

    def test_ps_is_never_easier_than_either_branch(self):
        rng = np.random.default_rng(0)
        p = rng.normal(0.0, 1.0, (20, 6))
        s = rng.normal(-0.5, 1.0, (20, 6))
        mw = np.stack([p, s])
        ps = mag_detectable(mw, min_stations_p=3, min_stations_s=3, wave_mode='PS')
        only_p = mag_detectable(mw, min_stations_p=3, wave_mode='P')
        only_s = mag_detectable(mw, min_stations_s=3, wave_mode='S')
        assert np.all(ps >= only_p - 1e-12)
        assert np.all(ps >= only_s - 1e-12)

    def test_independent_station_counts(self):
        mw = stations_grid([0.5, -1.0, 0.2, -0.4], [0.9, -1.2, 0.4, -0.2])
        # P with 2 stations -> -0.4 ; S with 4 stations -> 0.9 ; max -> 0.9
        assert mag_detectable(mw, min_stations_p=2, min_stations_s=4,
                              wave_mode='PS')[0] == pytest.approx(0.9)


class TestGuards:
    def test_rejects_more_stations_than_available(self):
        """Regression guard: the check must look at the station axis, not the grid
        axis. This array has 2 grid points and 3 stations."""
        mw = np.full((2, 2, 3), 0.0)
        with pytest.raises(ValueError):
            mag_detectable(mw, min_stations_p=4, wave_mode='P')

    def test_accepts_exactly_all_stations(self):
        mw = np.full((2, 2, 3), 0.0)
        assert mag_detectable(mw, min_stations_p=3, wave_mode='P').shape == (2,)

    def test_rejects_non_positive(self):
        mw = np.full((2, 2, 3), 0.0)
        with pytest.raises(ValueError):
            mag_detectable(mw, min_stations_p=0, wave_mode='P')

    def test_only_the_requested_branch_is_checked(self):
        """An impossible S count must not break a P-only request."""
        mw = np.full((2, 2, 3), 0.0)
        assert mag_detectable(mw, min_stations_p=2, min_stations_s=99,
                              wave_mode='P').shape == (2,)

    def test_rejects_invalid_wave_mode(self):
        mw = np.full((2, 2, 3), 0.0)
        with pytest.raises(ValueError):
            mag_detectable(mw, wave_mode='Q')

    def test_check_min_stations_directly(self):
        check_min_stations(min_stations_p=3, min_stations_s=3, n_stations=3, wave_mode='PS')
        with pytest.raises(ValueError):
            check_min_stations(min_stations_p=4, min_stations_s=1, n_stations=3, wave_mode='PS')
        # None means "unset" and is skipped
        check_min_stations(min_stations_p=None, min_stations_s=None, n_stations=1, wave_mode='PS')


class TestDetectionParameters:
    """Numbers of stations in the detection parameters"""

    @staticmethod
    def parameters(min_stations_p, min_stations_s):
        return DetectionParameters(min_SNR_p=2, min_SNR_s=2, min_stations_p=min_stations_p,
                                   min_stations_s=min_stations_s)

    @pytest.mark.parametrize("numbers", [(2, None), (None, 2), (1, 5)])
    def test_one_number_is_enough(self, numbers):
        """A run with one wave needs no number for the other one."""
        params = self.parameters(*numbers)
        params.validate()
        assert (params.min_stations_p, params.min_stations_s) == numbers

    def test_runs_with_one_number(self):
        """A run that needs the phase without a number uses 3 for it."""
        geometry_df = read_geometry(str(next(EXAMPLE_DIR.glob("TMPL_net_geometry*.txt"))))
        velocity_df = read_velocity(str(EXAMPLE_DIR / "TMPL_velocity_model.txt"))
        grid = np.array([[500.0, 300.0, 1000.0], [-1500.0, 800.0, 2500.0]])

        def run(numbers, wave_mode):
            return get_mag_sensitivity(grid, geometry_df, velocity_df, self.parameters(*numbers),
                                       wave_mode=wave_mode)

        np.testing.assert_array_equal(run((2, None), 'P'), run((2, 1), 'P'))
        np.testing.assert_array_equal(run((2, None), 'S'), run((2, 3), 'S'))
        np.testing.assert_array_equal(run((None, 2), 'P'), run((3, 2), 'P'))
        assert np.all(run((2, 1), 'S') < run((2, None), 'S'))

    @pytest.mark.parametrize("numbers", [(0, 2), (2, 0), (-1, None), (None, 0)])
    def test_rejects_non_positive(self, numbers):
        with pytest.raises(ValueError, match="must be positive"):
            self.parameters(*numbers).validate()

    def test_rejects_no_number(self):
        with pytest.raises(ValueError, match="can not be None"):
            self.parameters(None, None).validate()
