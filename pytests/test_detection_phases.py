"""Tests for the phases that decide the detection, option detection_phases (#18).

The detectable magnitude of a phase is that of its N-th most sensitive receiver.
'P and S' takes the larger of the two phases and 'P or S' the smaller. A phase that
fewer than N receivers can record has no detectable magnitude (NaN) and does not
detect the event: 'P or S' then takes the other phase, and 'P and S' gives none.
"""
from pathlib import Path

import numpy as np
import pytest

import pynetdesign.modelling.core as core
from pynetdesign.modelling.classes import DetectionParameters
from pynetdesign.modelling.homo import mag_sensitivity_grid
from pynetdesign.modelling.io import combine_geometry, read_geometry, read_velocity
from pynetdesign.modelling.utils import (
    VALID_DETECTION_PHASES,
    detection_thresholds,
    mag_detectable,
    normalize_detection_phases,
    retrieve_min_amps,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "homo"
NAN = np.nan
WAVE_MODES = ("P", "SV", "SH", "S", "PS")

# Thresholds of 4 receivers at 5 grid points, with N = 2 for both phases:
# point 0 - both phases recorded by every receiver
# point 1 - S recorded by 1 receiver only, fewer than N
# point 2 - S recorded by no receiver
# point 3 - P recorded by no receiver
# point 4 - no phase recorded
P_ROWS = [[0.4, -0.2, 0.9, 0.1],
          [0.5, 0.3, NAN, 0.8],
          [1.2, 1.0, 1.5, NAN],
          [NAN, NAN, NAN, NAN],
          [NAN, NAN, NAN, NAN]]
S_ROWS = [[-0.5, 0.2, -0.1, 0.6],
          [NAN, NAN, -1.0, NAN],
          [NAN, NAN, NAN, NAN],
          [0.7, 0.3, NAN, 0.9],
          [NAN, NAN, NAN, NAN]]
# The second smallest value of each phase, by hand
P_2 = [0.1, 0.5, 1.2, NAN, NAN]
S_2 = [-0.1, NAN, NAN, 0.7, NAN]

# Grid points on the axis of the vertical cable of example 3, below it, and beside it
POINTS = np.array([[0.0, 0.0, 1500.0], [0.0, 0.0, 3000.0], [1500.0, 0.0, 1500.0],
                   [300.0, 0.0, 3000.0], [3000.0, 250.0, 2000.0]])
ON_AXIS = (POINTS[:, 0] == 0) & (POINTS[:, 1] == 0)


def stations_grid(p_rows, s_rows):
    """Build a (2, n_grid, n_stations) array from the per-station values of each grid point."""
    return np.stack([np.asarray(p_rows, dtype=float), np.asarray(s_rows, dtype=float)])


def old_mag_detectable(mw, n_p, n_s, wave_mode):
    """mag_detectable as it was before the option detection_phases."""
    p = np.partition(mw[0], n_p - 1, axis=1)[:, n_p - 1]
    s = np.partition(mw[1], n_s - 1, axis=1)[:, n_s - 1]
    return {'P': p, 'S': s, 'SV': s, 'SH': s, 'PS': np.maximum(p, s)}[wave_mode]


def detection_parameters(detection_phases=None):
    return DetectionParameters(min_SNR_p=2, min_SNR_s=2, min_stations_p=3, min_stations_s=3,
                               detection_phases=detection_phases)


@pytest.fixture(scope="module")
def cable():
    geometry_df = read_geometry(str(DATA_DIR / "test_03" / "TMPL_net_geometryA.txt"))
    velocity_df = read_velocity(str(DATA_DIR / "test_03" / "TMPL_velocity_model.txt"))
    return geometry_df, velocity_df


class TestDefinitions:
    def test_each_choice_where_receivers_cannot_record_a_phase(self):
        thresholds = detection_thresholds(stations_grid(P_ROWS, S_ROWS), min_stations_p=2, min_stations_s=2,
                                          wave_mode='PS')
        assert sorted(thresholds) == sorted(VALID_DETECTION_PHASES)
        np.testing.assert_array_equal(thresholds['P'], P_2)
        np.testing.assert_array_equal(thresholds['S'], S_2)
        np.testing.assert_array_equal(thresholds['P and S'], [0.1, NAN, NAN, NAN, NAN])
        np.testing.assert_array_equal(thresholds['P or S'], [-0.1, 0.5, 1.2, 0.7, NAN])

    def test_p_or_s_takes_the_smaller_phase_and_p_and_s_the_larger(self):
        rng = np.random.default_rng(1)
        mw = rng.normal(0.0, 1.0, (2, 400, 7))
        mw[rng.random(mw.shape) < 0.5] = np.nan
        thresholds = detection_thresholds(mw, min_stations_p=3, min_stations_s=2, wave_mode='PS')
        p, s = thresholds['P'], thresholds['S']
        both = np.isfinite(p) & np.isfinite(s)
        only_p = np.isfinite(p) & np.isnan(s)
        only_s = np.isnan(p) & np.isfinite(s)
        none = np.isnan(p) & np.isnan(s)
        assert both.any() and only_p.any() and only_s.any() and none.any()
        np.testing.assert_array_equal(thresholds['P or S'][both], np.minimum(p, s)[both])
        np.testing.assert_array_equal(thresholds['P and S'][both], np.maximum(p, s)[both])
        np.testing.assert_array_equal(thresholds['P or S'][only_p], p[only_p])
        np.testing.assert_array_equal(thresholds['P or S'][only_s], s[only_s])
        assert np.all(np.isnan(thresholds['P or S'][none]))
        assert np.all(np.isnan(thresholds['P and S'][~both]))

    @pytest.mark.parametrize("wave_mode, keys", [("P", ["P"]), ("S", ["S"]), ("SV", ["S"]), ("SH", ["S"]),
                                                 ("PS", ["P", "P and S", "P or S", "S"])])
    def test_choices_of_each_wave_mode(self, wave_mode, keys):
        thresholds = detection_thresholds(stations_grid(P_ROWS, S_ROWS), 2, 2, wave_mode=wave_mode)
        assert sorted(thresholds) == keys

    def test_numbers_of_receivers_are_checked(self):
        with pytest.raises(ValueError):
            detection_thresholds(stations_grid(P_ROWS, S_ROWS), min_stations_p=5, min_stations_s=2)


class TestMagDetectable:
    @pytest.mark.parametrize("wave_mode", WAVE_MODES)
    def test_default_gives_the_results_of_before_bit_for_bit(self, wave_mode):
        rng = np.random.default_rng(2)
        mw = rng.normal(0.0, 1.0, (2, 300, 9))
        mw[rng.random(mw.shape) < 0.3] = np.nan
        new = mag_detectable(mw, min_stations_p=3, min_stations_s=4, wave_mode=wave_mode)
        assert new.tobytes() == old_mag_detectable(mw, 3, 4, wave_mode).tobytes()

    @pytest.mark.parametrize("wave_mode", WAVE_MODES)
    def test_agrees_with_detection_thresholds_for_every_choice(self, wave_mode):
        mw = stations_grid(P_ROWS, S_ROWS)
        thresholds = detection_thresholds(mw, 2, 2, wave_mode=wave_mode)
        for choice, expected in thresholds.items():
            np.testing.assert_array_equal(
                mag_detectable(mw, 2, 2, wave_mode=wave_mode, detection_phases=choice), expected)


class TestNormalize:
    @pytest.mark.parametrize("wave_mode, expected", [("P", "P"), ("S", "S"), ("SV", "S"), ("sh", "S"),
                                                     ("PS", "P and S")])
    def test_none_gives_the_phases_of_the_wave_mode(self, wave_mode, expected):
        assert normalize_detection_phases(None, wave_mode) == expected

    @pytest.mark.parametrize("value, expected", [("P", "P"), ("p", "P"), (" s ", "S"), ("PS", "P and S"),
                                                 ("ps", "P and S"), ("P and S", "P and S"),
                                                 ("p  AND\ts", "P and S"), ("P or S", "P or S"),
                                                 ("p OR s", "P or S")])
    def test_aliases(self, value, expected):
        assert normalize_detection_phases(value, "PS") == expected

    @pytest.mark.parametrize("value", ["Q", "P+S", "PorS", "P or", "", "SV"])
    def test_invalid_choice(self, value):
        with pytest.raises(ValueError, match="Invalid detection_phases"):
            normalize_detection_phases(value, "PS")

    @pytest.mark.parametrize("value, wave_mode", [("S", "P"), ("P", "S"), ("P", "SV"), ("P and S", "P"),
                                                  ("P or S", "SH")])
    def test_phase_that_the_wave_mode_does_not_compute(self, value, wave_mode):
        with pytest.raises(ValueError, match="does not compute"):
            normalize_detection_phases(value, wave_mode)
        with pytest.raises(ValueError, match="does not compute"):
            mag_detectable(stations_grid(P_ROWS, S_ROWS), 2, 2, wave_mode=wave_mode, detection_phases=value)


class TestDetectionParameters:
    def test_default_is_none(self):
        params = detection_parameters()
        params.validate()
        assert params.detection_phases is None

    def test_canonical_form(self):
        params = detection_parameters('p or s')
        params.validate()
        assert params.detection_phases == 'P or S'
        params.validate()
        assert params.detection_phases == 'P or S'

    def test_invalid_choice(self):
        with pytest.raises(ValueError, match="Invalid detection_phases"):
            detection_parameters('Q').validate()


class TestRun:
    def test_get_mag_sensitivity_passes_the_option(self, cable):
        geometry_df, velocity_df = cable
        stations = core.get_mag_sensitivity_local(POINTS, geometry_df, velocity_df, detection_parameters(),
                                                  wave_mode='PS')
        thresholds = detection_thresholds(stations, 3, 3, wave_mode='PS')
        for choice in (None, *VALID_DETECTION_PHASES):
            result = core.get_mag_sensitivity(POINTS, geometry_df, velocity_df, detection_parameters(choice),
                                              wave_mode='PS')
            assert result.tobytes() == thresholds[choice or 'P and S'].tobytes()

    def test_mag_sensitivity_grid_passes_the_option(self, cable):
        geometry_df, velocity_df = cable
        min_amps_p, min_amps_s = retrieve_min_amps(geometry_df=geometry_df, SNR_p=2, SNR_s=2,
                                                   sample_interval=geometry_df.attrs['gauge_length'])
        kwargs = dict(grid_coords=POINTS, velocity_df=velocity_df, geometry_df=geometry_df, min_amps_p=min_amps_p,
                      min_amps_s=min_amps_s, min_stations_p=3, min_stations_s=3, wave_mode='PS')
        thresholds = detection_thresholds(mag_sensitivity_grid(**kwargs, return_stations=True), 3, 3, wave_mode='PS')
        for choice in (None, *VALID_DETECTION_PHASES):
            result = mag_sensitivity_grid(**kwargs, detection_phases=choice)
            assert result.tobytes() == thresholds[choice or 'P and S'].tobytes()
        with pytest.raises(ValueError, match="does not compute"):
            mag_sensitivity_grid(**{**kwargs, 'wave_mode': 'P'}, detection_phases='S')

    def test_axis_of_a_vertical_cable(self, cable):
        """No channel records S on the axis of the vertical cable: 'P or S' takes P there,
        where 'P and S' gives no magnitude."""
        geometry_df, velocity_df = cable
        stations = core.get_mag_sensitivity_local(POINTS, geometry_df, velocity_df, detection_parameters(),
                                                  wave_mode='PS')
        thresholds = detection_thresholds(stations, 3, 3, wave_mode='PS')
        assert np.all(np.isnan(thresholds['S'][ON_AXIS]))
        assert np.all(np.isnan(thresholds['P and S'][ON_AXIS]))
        assert np.all(np.isfinite(thresholds['P'][ON_AXIS]))
        np.testing.assert_array_equal(thresholds['P or S'][ON_AXIS], thresholds['P'][ON_AXIS])
        assert np.all(np.isfinite(thresholds['P and S'][~ON_AXIS]))

    def test_combined_geometry_is_one_network(self, cable):
        geometry_df, velocity_df = cable
        stations_df = read_geometry(str(DATA_DIR / "test_01" / "TMPL_net_geometryA.txt"))
        combined_df = combine_geometry(stations_df, geometry_df, names=['Stations', 'DAS'])
        params = detection_parameters('P or S')
        pooled = np.concatenate([core.get_mag_sensitivity_local(POINTS, stations_df, velocity_df, params, 'PS'),
                                 core.get_mag_sensitivity_local(POINTS, geometry_df, velocity_df, params, 'PS')],
                                axis=2)
        np.testing.assert_array_equal(core.get_mag_sensitivity(POINTS, combined_df, velocity_df, params, 'PS'),
                                      detection_thresholds(pooled, 3, 3, wave_mode='PS')['P or S'])

    def test_wrong_choice_stops_the_run_before_the_computation(self, cable, monkeypatch):
        geometry_df, velocity_df = cable

        def computed(*args, **kwargs):
            raise AssertionError("the magnitudes were computed before the check")

        monkeypatch.setattr(core.homo, "mag_sensitivity_grid", computed)
        with pytest.raises(ValueError, match="does not compute"):
            core.get_mag_sensitivity(POINTS, geometry_df, velocity_df, detection_parameters('P or S'), wave_mode='P')
        with pytest.raises(ValueError, match="Invalid detection_phases"):
            core.get_mag_sensitivity(POINTS, geometry_df, velocity_df, detection_parameters('Q'), wave_mode='PS')


class TestNumbersOfStations:
    """Only the phases that decide the detection need a possible number of stations (#36)."""

    @pytest.mark.parametrize("min_stations_s", [None, 3])
    def test_two_stations_with_p_as_the_detection_phase(self, min_stations_s):
        """S keeps a number that two stations cannot reach (3 by default), so it has no detectable magnitude."""
        mw = stations_grid([[0.0, 1.0]], [[2.0, 3.0]])
        kwargs = dict(min_stations_p=2, min_stations_s=min_stations_s)
        assert mag_detectable(mw, detection_phases='P', **kwargs)[0] == 1.0
        thresholds = detection_thresholds(mw, detection_phases='P', **kwargs)
        assert thresholds['P'][0] == thresholds['P or S'][0] == 1.0
        assert np.isnan([thresholds['S'][0], thresholds['P and S'][0]]).all()
        for choice in ('S', 'P and S', 'P or S', None):
            with pytest.raises(ValueError, match="S waves must not exceed"):
                mag_detectable(mw, detection_phases=choice, **kwargs)
        with pytest.raises(ValueError, match="S waves must not exceed"):
            detection_thresholds(mw, **kwargs)

    def test_two_stations_with_s_as_the_detection_phase(self):
        mw = stations_grid([[0.0, 1.0]], [[2.0, 3.0]])
        assert mag_detectable(mw, 3, 2, detection_phases='S')[0] == 3.0
        with pytest.raises(ValueError, match="P waves must not exceed"):
            mag_detectable(mw, 3, 2)

    def test_a_geometry_of_a_combined_geometry(self):
        """Each geometry is checked with its own numbers of stations, for the same phases."""
        stations_df = read_geometry(str(DATA_DIR / "test_01" / "TMPL_net_geometryA.txt"))
        combined_df = combine_geometry(stations_df.iloc[:2], stations_df, names=['A', 'B'])
        mw = np.arange(10.0).reshape(2, 1, 5)
        kwargs = dict(min_stations_p=2, min_stations_s=3, geometry_df=combined_df, gd_mode='all')
        assert mag_detectable(mw, detection_phases='P', **kwargs)[0] == 3.0
        with pytest.raises(ValueError, match="Geometry 'A': .*S waves must not exceed"):
            mag_detectable(mw, **kwargs)

    def test_a_run_with_p_as_the_detection_phase(self):
        """The same magnitudes as with P waves alone, from two stations and without a number for S."""
        velocity_df = read_velocity(str(DATA_DIR / "test_01" / "TMPL_velocity_model.txt"))
        geometry_df = read_geometry(str(DATA_DIR / "test_01" / "TMPL_net_geometryA.txt")).iloc[:2]
        params = DetectionParameters(min_SNR_p=2, min_SNR_s=2, min_stations_p=2, min_stations_s=None,
                                     detection_phases='P')
        expected = core.get_mag_sensitivity(POINTS, geometry_df, velocity_df, params, wave_mode='P')
        assert np.isfinite(expected).all()
        np.testing.assert_array_equal(core.get_mag_sensitivity(POINTS, geometry_df, velocity_df, params), expected)
        min_amps_p, min_amps_s = retrieve_min_amps(geometry_df=geometry_df, SNR_p=2, SNR_s=2)
        np.testing.assert_array_equal(
            mag_sensitivity_grid(POINTS, velocity_df, geometry_df, min_amps_p=min_amps_p, min_amps_s=min_amps_s,
                                 min_stations_p=2, detection_phases='P', f_p_corner=100, f_s_corner=100), expected)
        params.detection_phases = None
        with pytest.raises(ValueError, match="S waves must not exceed"):
            core.get_mag_sensitivity(POINTS, geometry_df, velocity_df, params)
