"""Tests for the geometry detection modes of a combined geometry, option gd_mode (#19).

With gd_mode='single', the receivers of all geometries form one network. With 'any', at
least one geometry must detect the event, and with 'all', every geometry, each with its own
numbers of receivers (set_parameters_geometry) or else with those of DetectionParameters.
For the detectable magnitudes P_g and S_g of geometry g:

    'any': P = min_g P_g, S = min_g S_g, 'P and S' = max(min_g P_g, min_g S_g),
           'P or S' = min_g min(P_g, S_g)
    'all': P = max_g P_g, S = max_g S_g, 'P and S' = max_g max(P_g, S_g),
           'P or S' = max_g min(P_g, S_g)

A geometry without a detectable magnitude (NaN) does not detect the event: a minimum over
the geometries leaves it out, and a maximum over them gives no magnitude.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pynetdesign.modelling.core as core
from pynetdesign.modelling.classes import DetectionParameters
from pynetdesign.modelling.homo import mag_sensitivity_grid
from pynetdesign.modelling.io import (combine_geometry, get_station_indices_from_combined_geometry,
                                      read_geometry, read_velocity, set_parameters_geometry)
from pynetdesign.modelling.utils import (VALID_DETECTION_PHASES, VALID_GD_MODES, detection_thresholds,
                                         mag_detectable, normalize_gd_mode, retrieve_min_amps)

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "homo"
NAN = np.nan
WAVE_MODES = ("P", "SV", "SH", "S", "PS")

# Thresholds of 7 receivers at 5 grid points: geometry A (receivers 0-1, own number 1),
# B (receivers 2-4, own number 2) and C (receivers 5-6, no own number: 2 by default)
# point 0 - every receiver records both phases
# point 1 - some receivers of A and B do not record S, so B has no S
# point 2 - no receiver of B records P
# point 3 - no receiver of C records a phase
# point 4 - only A records S and only B records P
P_ROWS = [[0.5, 0.2, 1.0, 0.3, 0.6, 1.5, 1.1],
          [0.5, 0.2, 1.0, 0.3, 0.6, 1.5, 1.1],
          [0.5, 0.2, NAN, NAN, NAN, 1.5, 1.1],
          [0.5, 0.2, 1.0, 0.3, 0.6, NAN, NAN],
          [NAN, NAN, 1.0, 0.3, 0.6, NAN, NAN]]
S_ROWS = [[0.1, 0.4, 0.9, 0.7, 0.8, 0.2, 1.2],
          [NAN, 0.4, NAN, NAN, 0.8, 0.2, 1.2],
          [0.1, 0.4, 0.9, 0.7, 0.8, 0.2, 1.2],
          [0.1, 0.4, 0.9, 0.7, 0.8, NAN, NAN],
          [0.1, 0.4, NAN, NAN, NAN, NAN, NAN]]
# The rules of the table, by hand, from P_g = (0.2, 0.6, 1.5) and S_g = (0.1, 0.8, 1.2)
# at point 0 and the undefined thresholds of the other points
EXPECTED = {
    'any': {'P': [0.2, 0.2, 0.2, 0.2, 0.6],
            'S': [0.1, 0.4, 0.1, 0.1, 0.1],
            'P and S': [0.2, 0.4, 0.2, 0.2, 0.6],
            'P or S': [0.1, 0.2, 0.1, 0.1, 0.1]},
    'all': {'P': [1.5, 1.5, NAN, NAN, NAN],
            'S': [1.2, NAN, 1.2, NAN, NAN],
            'P and S': [1.5, NAN, NAN, NAN, NAN],
            'P or S': [1.2, 1.2, 1.2, NAN, NAN]},
}

# Grid points on the axis of the vertical cable of example 3, below it, and beside it
POINTS = np.array([[0.0, 0.0, 1500.0], [0.0, 0.0, 3000.0], [1500.0, 0.0, 1500.0],
                   [300.0, 0.0, 3000.0], [3000.0, 250.0, 2000.0]])


def stations_grid(p_rows, s_rows):
    """Build a (2, n_grid, n_stations) array from the per-station values of each grid point."""
    return np.stack([np.asarray(p_rows, dtype=float), np.asarray(s_rows, dtype=float)])


def synthetic_geometry(n_receivers, x0=0.0):
    return pd.DataFrame({'X': x0 + np.arange(n_receivers, dtype=float), 'Y': 0.0, 'Z': 0.0})


def synthetic_combined(own_numbers=True):
    a, b, c = synthetic_geometry(2), synthetic_geometry(3, 10.0), synthetic_geometry(2, 20.0)
    if own_numbers:
        set_parameters_geometry(a, min_stations_p=1, min_stations_s=1)
        set_parameters_geometry(b, min_stations_p=2, min_stations_s=2)
    return combine_geometry(a, b, c, names=['A', 'B', 'C'])


def old_thresholds(mw, n_p, n_s):
    """detection_thresholds as it was before the option gd_mode."""
    p = np.partition(mw[0], n_p - 1, axis=1)[:, n_p - 1]
    s = np.partition(mw[1], n_s - 1, axis=1)[:, n_s - 1]
    return {'P': p, 'S': s, 'P and S': np.maximum(p, s), 'P or S': np.fmin(p, s)}


def detection_parameters(gd_mode='single', detection_phases=None, min_stations=3):
    return DetectionParameters(min_SNR_p=2, min_SNR_s=2, min_stations_p=min_stations,
                               min_stations_s=min_stations, detection_phases=detection_phases, gd_mode=gd_mode)


@pytest.fixture(scope="module")
def velocity_df():
    return read_velocity(str(DATA_DIR / "test_03" / "TMPL_velocity_model.txt"))


def stations_and_cable():
    """The 3 surface stations of example 1 and the vertical cable of example 3, read anew so
    that the own numbers of one test do not reach another."""
    return (read_geometry(str(DATA_DIR / "test_01" / "TMPL_net_geometryA.txt")),
            read_geometry(str(DATA_DIR / "test_03" / "TMPL_net_geometryA.txt")))


class TestRules:
    @pytest.mark.parametrize("gd_mode", ["any", "all"])
    def test_each_choice_where_geometries_cannot_record_a_phase(self, gd_mode):
        thresholds = detection_thresholds(stations_grid(P_ROWS, S_ROWS), min_stations_p=2, min_stations_s=2,
                                          wave_mode='PS', geometry_df=synthetic_combined(), gd_mode=gd_mode)
        assert sorted(thresholds) == sorted(VALID_DETECTION_PHASES)
        for choice, expected in EXPECTED[gd_mode].items():
            np.testing.assert_array_equal(thresholds[choice], expected, err_msg=choice)

    def test_p_and_s_from_different_geometries_with_any(self):
        """Point 4: A records only S and B only P. With 'any', P comes from B and S from A."""
        thresholds = detection_thresholds(stations_grid(P_ROWS, S_ROWS), 2, 2, wave_mode='PS',
                                          geometry_df=synthetic_combined(), gd_mode='any')
        assert thresholds['P'][4] == 0.6 and thresholds['S'][4] == 0.1
        assert thresholds['P and S'][4] == 0.6

    @pytest.mark.parametrize("gd_mode", VALID_GD_MODES)
    @pytest.mark.parametrize("wave_mode", ["P", "S", "SV", "PS"])
    def test_single_phase_modes(self, gd_mode, wave_mode):
        mw = stations_grid(P_ROWS, S_ROWS)
        full = detection_thresholds(mw, 2, 2, wave_mode='PS', geometry_df=synthetic_combined(), gd_mode=gd_mode)
        part = detection_thresholds(mw, 2, 2, wave_mode=wave_mode, geometry_df=synthetic_combined(), gd_mode=gd_mode)
        for key, values in part.items():
            np.testing.assert_array_equal(values, full[key])

    def test_random_thresholds_follow_the_table(self):
        rng = np.random.default_rng(3)
        mw = rng.normal(0.0, 1.0, (2, 500, 7))
        mw[rng.random(mw.shape) < 0.4] = np.nan
        combined = synthetic_combined()
        per = {}
        for name, (start, stop, n) in {'A': (0, 2, 1), 'B': (2, 5, 2), 'C': (5, 7, 2)}.items():
            per[name] = old_thresholds(mw[:, :, start:stop], n, n)
        p_g = np.stack([per[g]['P'] for g in 'ABC'])
        s_g = np.stack([per[g]['S'] for g in 'ABC'])
        any_ = detection_thresholds(mw, 2, 2, geometry_df=combined, gd_mode='any')
        all_ = detection_thresholds(mw, 2, 2, geometry_df=combined, gd_mode='all')
        expected_any = {'P': np.fmin.reduce(p_g), 'S': np.fmin.reduce(s_g),
                        'P and S': np.maximum(np.fmin.reduce(p_g), np.fmin.reduce(s_g)),
                        'P or S': np.fmin.reduce(np.fmin(p_g, s_g))}
        expected_all = {'P': np.maximum.reduce(p_g), 'S': np.maximum.reduce(s_g),
                        'P and S': np.maximum.reduce(np.maximum(p_g, s_g)),
                        'P or S': np.maximum.reduce(np.fmin(p_g, s_g))}
        for choice in VALID_DETECTION_PHASES:
            np.testing.assert_array_equal(any_[choice], expected_any[choice], err_msg=choice)
            np.testing.assert_array_equal(all_[choice], expected_all[choice], err_msg=choice)
        # 'any' never gives a larger magnitude than a single geometry, 'all' never a smaller one
        for choice in VALID_DETECTION_PHASES:
            finite = np.isfinite(any_[choice]) & np.isfinite(all_[choice])
            assert np.all(any_[choice][finite] <= all_[choice][finite])


class TestSingle:
    @pytest.mark.parametrize("wave_mode", WAVE_MODES)
    def test_default_gives_the_results_of_before_bit_for_bit(self, wave_mode):
        rng = np.random.default_rng(4)
        mw = rng.normal(0.0, 1.0, (2, 300, 7))
        mw[rng.random(mw.shape) < 0.3] = np.nan
        old = old_thresholds(mw, 3, 2)
        for geometry_df in (None, synthetic_combined(), synthetic_combined(own_numbers=False)):
            for gd_mode in (None, 'single'):
                kwargs = {} if gd_mode is None else {'gd_mode': gd_mode}
                new = detection_thresholds(mw, 3, 2, wave_mode=wave_mode, geometry_df=geometry_df, **kwargs)
                for key, values in new.items():
                    assert values.tobytes() == old[key].tobytes(), key
                result = mag_detectable(mw, 3, 2, wave_mode=wave_mode, geometry_df=geometry_df, **kwargs)
                key = {'P': 'P', 'S': 'S', 'SV': 'S', 'SH': 'S', 'PS': 'P and S'}[wave_mode]
                assert result.tobytes() == old[key].tobytes()

    @pytest.mark.parametrize("gd_mode", VALID_GD_MODES)
    def test_one_geometry_gives_the_same_result_in_every_mode(self, gd_mode):
        rng = np.random.default_rng(5)
        mw = rng.normal(0.0, 1.0, (2, 200, 5))
        mw[rng.random(mw.shape) < 0.3] = np.nan
        old = old_thresholds(mw, 3, 3)
        for geometry_df in (None, synthetic_geometry(5)):
            new = detection_thresholds(mw, 3, 3, geometry_df=geometry_df, gd_mode=gd_mode)
            for key, values in new.items():
                assert values.tobytes() == old[key].tobytes(), key


class TestOwnNumbers:
    def test_set_parameters_geometry_stores_the_numbers(self):
        geometry_df = synthetic_geometry(4)
        assert set_parameters_geometry(geometry_df, min_stations_p=2, min_stations_s=np.int64(4)) is geometry_df
        assert geometry_df.attrs['min_stations_p'] == 2 and geometry_df.attrs['min_stations_s'] == 4
        assert type(geometry_df.attrs['min_stations_s']) is int
        set_parameters_geometry(geometry_df, min_stations_s=3)
        assert geometry_df.attrs['min_stations_p'] == 2 and geometry_df.attrs['min_stations_s'] == 3
        set_parameters_geometry(geometry_df)
        assert geometry_df.attrs['min_stations_p'] == 2 and geometry_df.attrs['min_stations_s'] == 3

    def test_combine_and_recover_keep_the_numbers(self):
        combined = synthetic_combined()
        assert combined.attrs['original_attributes']['A']['min_stations_p'] == 1
        assert combined.recover('B').attrs['min_stations_s'] == 2
        assert 'min_stations_p' not in combined.recover('C').attrs
        assert 'min_stations_p' not in combined.attrs

    @pytest.mark.parametrize("value", [0, -1, 5, 2.0, 2.5, True, "2"])
    def test_invalid_number(self, value):
        geometry_df = synthetic_geometry(4)
        set_parameters_geometry(geometry_df, min_stations_p=1)
        with pytest.raises(ValueError, match="integer from 1 to the number of receivers"):
            set_parameters_geometry(geometry_df, min_stations_p=3, min_stations_s=value)
        # A failed call changes nothing
        assert geometry_df.attrs == {'min_stations_p': 1}

    def test_combined_geometry_is_refused(self):
        with pytest.raises(ValueError, match="single geometry"):
            set_parameters_geometry(synthetic_combined(), min_stations_p=1)

    def test_geometry_alone_uses_its_own_numbers(self):
        rng = np.random.default_rng(6)
        mw = rng.normal(0.0, 1.0, (2, 100, 5))
        geometry_df = set_parameters_geometry(synthetic_geometry(5), min_stations_p=4, min_stations_s=2)
        for gd_mode in VALID_GD_MODES:
            new = detection_thresholds(mw, 3, 3, geometry_df=geometry_df, gd_mode=gd_mode)
            old = old_thresholds(mw, 4, 2)
            for key, values in new.items():
                np.testing.assert_array_equal(values, old[key])

    def test_single_mode_of_a_combined_geometry_uses_the_numbers_of_the_parameters(self):
        mw = stations_grid(P_ROWS, S_ROWS)
        new = detection_thresholds(mw, 3, 3, geometry_df=synthetic_combined(), gd_mode='single')
        for key, values in old_thresholds(mw, 3, 3).items():
            np.testing.assert_array_equal(new[key], values)

    def test_geometry_without_own_numbers_uses_those_of_the_parameters(self):
        """C has no own numbers: with 3 receivers required, it has only 2 receivers."""
        with pytest.raises(ValueError, match="Geometry 'C'.*must not exceed number of stations"):
            detection_thresholds(stations_grid(P_ROWS, S_ROWS), 3, 3, geometry_df=synthetic_combined(),
                                 gd_mode='all')
        # One network of 7 receivers has 3 of them
        detection_thresholds(stations_grid(P_ROWS, S_ROWS), 3, 3, geometry_df=synthetic_combined(),
                             gd_mode='single')


class TestChecks:
    @pytest.mark.parametrize("value, expected", [(None, 'single'), ('single', 'single'), (' Any ', 'any'),
                                                 ('ALL', 'all')])
    def test_normalize(self, value, expected):
        assert normalize_gd_mode(value) == expected

    @pytest.mark.parametrize("value", ['some', 'every', '', 'any geometry'])
    def test_invalid_mode(self, value):
        with pytest.raises(ValueError, match="Invalid gd_mode"):
            normalize_gd_mode(value)
        with pytest.raises(ValueError, match="Invalid gd_mode"):
            detection_thresholds(stations_grid(P_ROWS, S_ROWS), 2, 2, gd_mode=value)
        with pytest.raises(ValueError, match="Invalid gd_mode"):
            detection_parameters(value).validate()

    def test_detection_parameters(self):
        params = detection_parameters()
        params.validate()
        assert params.gd_mode == 'single'
        params = detection_parameters(' ALL ')
        params.validate()
        assert params.gd_mode == 'all'
        params.validate()
        assert params.gd_mode == 'all'

    def test_geometry_must_have_the_stations_of_the_magnitudes(self):
        with pytest.raises(ValueError, match="magnitudes are given for 7 stations"):
            detection_thresholds(stations_grid(P_ROWS, S_ROWS), 2, 2, geometry_df=synthetic_geometry(6))

    def test_station_indices(self):
        combined = synthetic_combined()
        np.testing.assert_array_equal(get_station_indices_from_combined_geometry(combined, 'A'), [0, 1])
        np.testing.assert_array_equal(get_station_indices_from_combined_geometry(combined, 'B'), [2, 3, 4])
        np.testing.assert_array_equal(get_station_indices_from_combined_geometry(combined, 'C'), [5, 6])
        with pytest.raises(ValueError, match="No geometry named 'D'"):
            get_station_indices_from_combined_geometry(combined, 'D')
        with pytest.raises(ValueError, match="not a combined geometry"):
            get_station_indices_from_combined_geometry(synthetic_geometry(3), 'A')


class TestRun:
    def test_get_mag_sensitivity_passes_the_option(self, velocity_df):
        stations_df, cable_df = stations_and_cable()
        set_parameters_geometry(cable_df, min_stations_p=10, min_stations_s=10)
        combined = combine_geometry(stations_df, cable_df, names=['Stations', 'DAS'])
        pooled = np.concatenate([core.get_mag_sensitivity_local(POINTS, stations_df, velocity_df,
                                                                detection_parameters(), 'PS'),
                                 core.get_mag_sensitivity_local(POINTS, cable_df, velocity_df,
                                                                detection_parameters(), 'PS')], axis=2)
        for gd_mode in VALID_GD_MODES:
            thresholds = detection_thresholds(pooled, 3, 3, wave_mode='PS', geometry_df=combined, gd_mode=gd_mode)
            for choice in VALID_DETECTION_PHASES:
                result = core.get_mag_sensitivity(POINTS, combined, velocity_df,
                                                  detection_parameters(gd_mode, choice), wave_mode='PS')
                assert result.tobytes() == thresholds[choice].tobytes(), (gd_mode, choice)
        # The cable needs 10 channels with 'any' and 'all', and the stations 3
        p_cable = np.partition(pooled[0][:, 3:], 9, axis=1)[:, 9]
        p_stations = np.partition(pooled[0][:, :3], 2, axis=1)[:, 2]
        np.testing.assert_array_equal(core.get_mag_sensitivity(POINTS, combined, velocity_df,
                                                               detection_parameters('all'), wave_mode='P'),
                                      np.maximum(p_cable, p_stations))

    def test_geometry_alone_uses_its_own_numbers(self, velocity_df):
        _, cable_df = stations_and_cable()
        stations = core.get_mag_sensitivity_local(POINTS, cable_df, velocity_df, detection_parameters(), 'PS')
        set_parameters_geometry(cable_df, min_stations_p=5, min_stations_s=7)
        expected = old_thresholds(stations, 5, 7)['P and S']
        result = core.get_mag_sensitivity(POINTS, cable_df, velocity_df, detection_parameters(), wave_mode='PS')
        assert result.tobytes() == expected.tobytes()
        min_amps_p, min_amps_s = retrieve_min_amps(geometry_df=cable_df, SNR_p=2, SNR_s=2,
                                                   sample_interval=cable_df.attrs['gauge_length'])
        kwargs = dict(grid_coords=POINTS, velocity_df=velocity_df, geometry_df=cable_df, min_amps_p=min_amps_p,
                      min_amps_s=min_amps_s, min_stations_p=3, min_stations_s=3, wave_mode='PS')
        expected = old_thresholds(mag_sensitivity_grid(**kwargs, return_stations=True), 5, 7)['P and S']
        assert mag_sensitivity_grid(**kwargs).tobytes() == expected.tobytes()

    def test_single_station_detects_alone_with_any(self):
        """The station of example 9 above its deep vertical cable. On the axis of the cable, no
        channel records S: the network of 3 receivers then gives no magnitude, but the station
        with its own number 1 detects the event."""
        station_df = read_geometry(str(DATA_DIR / "test_09" / "TMPL_net_geometry_Single.txt"))
        cable_df = read_geometry(str(DATA_DIR / "test_09" / "TMPL_net_geometry_Noise_Constant.txt"))
        velocity_df = read_velocity(str(DATA_DIR / "test_09" / "TMPL_velocity_model.txt"))
        set_parameters_geometry(station_df, min_stations_p=1, min_stations_s=1)
        combined = combine_geometry(station_df, cable_df, names=['Stations', 'DAS'])
        axis = np.array([[0.0, 0.0, 4000.0], [0.0, 0.0, 6000.0]])
        single = core.get_mag_sensitivity(axis, combined, velocity_df, detection_parameters('single'), 'PS')
        any_ = core.get_mag_sensitivity(axis, combined, velocity_df, detection_parameters('any'), 'PS')
        assert np.all(np.isnan(single))
        assert np.all(np.isfinite(any_))
        # Each geometry alone, the station with its own number 1: max(min_g P_g, min_g S_g)
        alone = {(name, wave): core.get_mag_sensitivity(axis, geometry_df, velocity_df, detection_parameters(), wave)
                 for name, geometry_df in (('Stations', station_df), ('DAS', cable_df)) for wave in ('P', 'S')}
        assert np.all(np.isnan(alone['DAS', 'S']))
        np.testing.assert_array_equal(any_, np.maximum(np.fmin(alone['Stations', 'P'], alone['DAS', 'P']),
                                                       np.fmin(alone['Stations', 'S'], alone['DAS', 'S'])))

    def test_wrong_numbers_stop_the_run_before_the_computation(self, velocity_df, monkeypatch):
        station_df = read_geometry(str(DATA_DIR / "test_09" / "TMPL_net_geometry_Single.txt"))
        cable_df = read_geometry(str(DATA_DIR / "test_09" / "TMPL_net_geometry_Noise_Constant.txt"))
        combined = combine_geometry(station_df, cable_df, names=['Stations', 'DAS'])

        def computed(*args, **kwargs):
            raise AssertionError("the magnitudes were computed before the check")

        monkeypatch.setattr(core, "get_mag_sensitivity_local", computed)
        for gd_mode in ('any', 'all'):
            with pytest.raises(ValueError, match="Geometry 'Stations'"):
                core.get_mag_sensitivity(POINTS, combined, velocity_df, detection_parameters(gd_mode), 'PS')
        with pytest.raises(ValueError, match="Invalid gd_mode"):
            core.get_mag_sensitivity(POINTS, combined, velocity_df, detection_parameters('every'), 'PS')
        # One network of 62 receivers has 3 of them, so the computation starts
        with pytest.raises(AssertionError, match="computed before the check"):
            core.get_mag_sensitivity(POINTS, combined, velocity_df, detection_parameters('single'), 'PS')
