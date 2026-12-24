"""Warnings for a free surface level that does not fit the receivers (#37).

A receiver above ``fs_level`` shows that the ground is higher than this level, as for a network at an elevation of
1000 m with the default level of 0. The grid points between them get no magnitude, and the receivers no free-surface
factor. A run warns about both, and if ``fs_mode='on'`` finds no receiver at the free surface.
"""
import warnings

import numpy as np
import pandas as pd
import pytest

from pynetdesign.modelling.classes import DetectionParameters
from pynetdesign.modelling.core import get_mag_sensitivity, get_mag_sensitivity_local
from pynetdesign.modelling.io import combine_geometry

VELOCITY = pd.DataFrame({'Vp': [4500.0], 'VpVsRatio': [1.73], 'Qp': [100.0], 'Qs': [50.0], 'Rho': [2300.0]})
VELOCITY.attrs['model_type'] = 'homo'
# In the air, at the elevation of the highest station, in the ground above sea level, and twice below it
DEPTHS = [-1200.0, -1000.0, -300.0, 0.0, 2000.0]
TOO_LOW = ("The highest receiver is at an elevation of 1000 m, above the free surface level (fs_level = {level} m): "
           "{effects}. Set fs_level to the elevation of the ground, at least 1000 m.")
POINTS = "{} of 5 grid points count as points in the air and get no magnitude"
RECEIVERS = "{} of 3 receivers get no free-surface factor"
NOT_FOUND = "fs_mode='on' changes nothing, because no receiver is at the free surface (fs_level = 0 m)."


def grid(depths=DEPTHS):
    return np.array([[1000.0, 500.0, z] for z in depths])


def stations(*elevations, **columns):
    geometry_df = pd.DataFrame({'X': [0.0, 0.0, 3000.0], 'Y': [0.0, 4000.0, 2000.0], 'Z': -np.array(elevations),
                                'NoiseLevel': 5e-9, **columns})
    geometry_df.attrs.update(noise_type='velocity', noise_unit='m/s', _is_combined=False)
    return geometry_df


def cable(top):
    geometry_df = pd.DataFrame({'X': 0.0, 'Y': 0.0, 'Z': top + np.arange(0.0, 500.0, 10.0), 'NoiseLevel': 1e-9})
    geometry_df.attrs.update(noise_type='strain rate', noise_unit='1/s', gauge_length=10.0, _is_combined=False)
    return geometry_df


MOUNTAIN = (1000.0, 1000.0, 1000.0)
SEA_LEVEL = (0.0, 0.0, 0.0)


def run(geometry_df, grid_coords=None, function=get_mag_sensitivity, **options):
    """Magnitudes for P waves and the warnings about the level."""
    params = DetectionParameters(min_SNR_p=2, min_SNR_s=2, min_stations_p=3, min_stations_s=3, **options)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = function(grid() if grid_coords is None else grid_coords, geometry_df, VELOCITY, params, wave_mode='P')
    return result, [str(warning.message) for warning in caught if 'fs_level' in str(warning.message)]


def too_low(*effects, level=0):
    return [TOO_LOW.format(level=level, effects=", and ".join(effects))]


@pytest.mark.parametrize('function', [get_mag_sensitivity, get_mag_sensitivity_local])
@pytest.mark.parametrize('fs_mode', ['auto', 'on'])
def test_a_network_above_the_level(function, fs_mode):
    """One warning names both effects. With the level of the ground, the magnitudes are smaller by the factor 2 of
    the free surface, and the points in the ground have one."""
    default, messages = run(stations(*MOUNTAIN), function=function, fs_mode=fs_mode)
    assert messages == too_low(POINTS.format(2), RECEIVERS.format(3))
    right, messages = run(stations(*MOUNTAIN), function=function, fs_mode=fs_mode, fs_level=1000.0)
    assert messages == []
    if function is get_mag_sensitivity_local:
        default, right = default[0].max(axis=1), right[0].max(axis=1)
    np.testing.assert_array_equal(np.isnan(default), [True, True, True, False, False])
    np.testing.assert_array_equal(np.isnan(right), [True, False, False, False, False])
    np.testing.assert_allclose(default[3:] - right[3:], 2.0 / 3.0 * np.log10(2.0), atol=1e-12)


@pytest.mark.parametrize('options, effects', [
    (dict(fs_mode='off'), [POINTS.format(2)]),               # no factor at all
    (dict(fs_factor='plane_wave'), [POINTS.format(2)]),      # a receiver above the level counts as at the level
])
def test_runs_without_the_effect_on_the_receivers(options, effects):
    assert run(stations(*MOUNTAIN), **options)[1] == too_low(*effects)
    assert run(stations(*MOUNTAIN), grid([0.0, 2000.0]), **options)[1] == []


def test_a_grid_below_sea_level():
    """All grid points have a magnitude, but without the free-surface factor."""
    assert run(stations(*MOUNTAIN), grid([0.0, 2000.0]))[1] == too_low(RECEIVERS.format(3))


def test_a_level_between_the_stations():
    """The level fits the lowest station within fs_deviation, and not the others."""
    network = stations(500.0, 800.0, 1000.0)
    assert run(network, fs_level=500.0)[1] == too_low(POINTS.format(1), RECEIVERS.format(2), level=500)
    assert run(network, grid([0.0, 2000.0]), fs_level=500.0, fs_deviation=500.0)[1] == []


def test_the_surface_column_gives_the_factor():
    """A receiver with a weight has its factor from this column, whatever its elevation, except with fs_mode='on'."""
    points = grid([0.0, 2000.0])
    assert run(stations(*MOUNTAIN, Surface=[1.0, 0.5, 0.0]), points)[1] == []
    assert run(stations(*MOUNTAIN, Surface=[1.0, np.nan, np.nan]), points)[1] == too_low(RECEIVERS.format(2))
    assert run(stations(*MOUNTAIN, Surface=1.0), points, fs_mode='on')[1] == too_low(RECEIVERS.format(3))


@pytest.mark.parametrize('elevations, options', [
    (SEA_LEVEL, {}), (SEA_LEVEL, dict(fs_mode='on')),
    ((0.5, 1.0, -1.0), dict(fs_mode='on')),                  # within fs_deviation
    ((-10.0, -500.0, -900.0), {}),                           # buried receivers
    ((-1000.0, -1000.0, -1000.0), dict(fs_mode='on', fs_level=-1000.0)),  # ground below the reference level
])
def test_a_network_at_or_below_the_level(elevations, options):
    """No warning, also for the grid points in the air."""
    magnitudes, messages = run(stations(*elevations), grid([-1200.0, -300.0, 2000.0]), **options)
    assert messages == []
    np.testing.assert_array_equal(np.isnan(magnitudes), [True, True, False])


def test_the_mode_on_without_a_receiver_at_the_surface():
    buried = stations(-10.0, -500.0, -900.0)
    default, messages = run(buried)
    assert messages == []
    for options, expected in ((dict(fs_mode='on'), [NOT_FOUND]), (dict(fs_mode='on', fs_factor='plane_wave'), [])):
        magnitudes, messages = run(buried, **options)
        assert messages == expected
        if expected:
            np.testing.assert_array_equal(magnitudes, default)
    # The cable leaves the surface, so none of its channels gets the factor
    assert run(cable(0.0), fs_mode='on')[1] == [NOT_FOUND]


def test_a_combined_geometry_is_one_network():
    """One warning for the network, and none for its deep cable if other receivers are at the surface."""
    assert run(combine_geometry(stations(*SEA_LEVEL), cable(100.0)), fs_mode='on')[1] == []
    network = combine_geometry(stations(*MOUNTAIN), stations(500.0, 600.0, 700.0), cable(100.0))
    assert run(network)[1] == too_low(POINTS.format(2), "6 of 56 receivers get no free-surface factor")


def test_the_level_keeps_the_input_unchanged():
    points, network = grid(), stations(*MOUNTAIN)
    run(network, points)
    np.testing.assert_array_equal(points, grid())
    pd.testing.assert_frame_equal(network, stations(*MOUNTAIN))
