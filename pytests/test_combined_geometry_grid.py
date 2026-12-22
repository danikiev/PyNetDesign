"""mag_sensitivity_grid rejects a combined geometry, and get_phase_station_directionality and
geometry_requires_receiver_projection take each geometry of a combined geometry on its own (#16).

A combined geometry has no noise type and no gauge length of its own, so one call of
mag_sensitivity_grid cannot describe its receivers. get_mag_sensitivity computes each geometry on
its own."""
import numpy as np
import pandas as pd
import pytest

from pynetdesign.modelling.classes import DetectionParameters
from pynetdesign.modelling.core import get_mag_sensitivity, get_mag_sensitivity_local
from pynetdesign.modelling.homo import mag_sensitivity_grid
from pynetdesign.modelling.io import combine_geometry
from pynetdesign.modelling.utils import (
    geometry_requires_receiver_projection,
    get_phase_station_directionality,
    mag_detectable,
)

VELOCITY = pd.DataFrame({
    'Depth': [0], 'Vp': [4300.0], 'VpVsRatio': [1.73], 'Qp': [100.0], 'Qs': [50.0],
    'Rho': [2300.0], 'Ep': [0.0], 'Dt': [0.0], 'Gm': [0.0],
})
VELOCITY.attrs['model_type'] = 'homo'
GRID = np.array([[300.0, 0.0, 250.0], [800.0, 400.0, 900.0], [1500.0, -200.0, 1700.0],
                 [50.0, 50.0, 2000.0]])
ALL = ['Z stations', '3C stations', 'Cable 10 m', 'Cable 20 m']


def stations(x0, components=None):
    """Three stations at the surface, with a Components column if given."""
    df = pd.DataFrame({
        'Name': [f"S{x0:.0f}_{i}" for i in range(3)],
        'X': x0 + np.array([0.0, 1000.0, 500.0]), 'Y': [0.0, 0.0, 866.0], 'Z': [0.0, 0.0, 0.0],
        'NoiseLevel': np.full(3, 1e-10),
    })
    if components is not None:
        df['Components'] = components
    df.attrs['noise_type'] = 'velocity'
    df.attrs['_is_combined'] = False
    return df


def cable(gauge_length, vertical):
    """DAS cable with strain-rate data: vertical from 50 m depth, or horizontal at 300 m depth."""
    n = 11
    along = np.arange(n) * 100.0
    df = pd.DataFrame({
        'Name': [f"C{gauge_length:.0f}_{i}" for i in range(n)],
        'X': np.zeros(n) if vertical else along - 500.0, 'Y': np.full(n, 200.0),
        'Z': 50.0 + along if vertical else np.full(n, 300.0),
        'NoiseLevel': np.full(n, 1e-9),
    })
    df.attrs['noise_type'] = 'strain rate'
    df.attrs['gauge_length'] = gauge_length
    df.attrs['_is_combined'] = False
    return df


def parts():
    return {'Z stations': stations(0.0, ['Z', '3C', 'Z']),
            '3C stations': stations(2000.0),
            '3C stations B': stations(-2000.0),
            'Cable 10 m': cable(10.0, vertical=True),
            'Cable 20 m': cable(20.0, vertical=False)}


def combined(names):
    geometries = parts()
    return combine_geometry(*[geometries[name] for name in names], names=list(names))


def coords(geometry_df):
    return geometry_df[['X', 'Y', 'Z']].to_numpy(dtype=float)


@pytest.mark.parametrize('frequency', [10.0, None])
def test_mag_sensitivity_grid_rejects_a_combined_geometry(frequency):
    geometry = combined(['3C stations', 'Cable 10 m'])
    amps = np.full(len(geometry), 1e-9)
    with pytest.raises(ValueError, match='get_mag_sensitivity'):
        mag_sensitivity_grid(grid_coords=GRID, velocity_df=VELOCITY, geometry_df=geometry, min_amps_p=amps,
                             min_amps_s=amps, f_p=frequency, f_s=frequency)


def test_get_mag_sensitivity_computes_each_geometry_on_its_own():
    names = ['Z stations', 'Cable 10 m', 'Cable 20 m']
    geometry = combined(names)
    params = DetectionParameters(f_p=10.0, f_s=10.0, min_SNR_p=2, min_SNR_s=2, min_stations_p=3, min_stations_s=3)
    per_geometry = np.concatenate([get_mag_sensitivity_local(GRID, geometry.recover(name), VELOCITY, params,
                                                             wave_mode='PS') for name in names], axis=2)
    expected = mag_detectable(per_geometry, min_stations_p=3, min_stations_s=3, wave_mode='PS')
    np.testing.assert_array_equal(get_mag_sensitivity(GRID, geometry, VELOCITY, params, wave_mode='PS'), expected)


@pytest.mark.parametrize('fs_factor', ['constant', 'plane_wave'])
@pytest.mark.parametrize('with_column', [['3C stations'], ['Cable 10 m'], ['3C stations', 'Cable 10 m']])
def test_surface_column_in_some_geometries_only(with_column, fs_factor):
    """The other geometries keep the magnitudes that they have alone: their receivers follow their depths."""
    names = ['3C stations', '3C stations B', 'Cable 10 m']
    geometries = parts()
    for name in with_column:
        geometries[name]['Surface'] = 0.5
    geometry = combine_geometry(*[geometries[name] for name in names], names=names)
    # One receiver more than those with the column
    n = 1 + sum(len(geometries[name]) for name in with_column)
    params = DetectionParameters(min_SNR_p=2, min_SNR_s=2, min_stations_p=n, min_stations_s=n, fs_factor=fs_factor)
    alone = [get_mag_sensitivity_local(GRID, geometries[name], VELOCITY, params, wave_mode='P') for name in names]
    for name, expected in zip(names, alone):
        result = get_mag_sensitivity_local(GRID, geometry.recover(name), VELOCITY, params, wave_mode='P')
        np.testing.assert_array_equal(result, expected)
    result = get_mag_sensitivity(GRID, geometry, VELOCITY, params, wave_mode='P')
    assert np.all(np.isfinite(result))
    np.testing.assert_array_equal(result, mag_detectable(np.concatenate(alone, axis=2), min_stations_p=n,
                                                         wave_mode='P'))


@pytest.mark.parametrize('force_tangent', [False, True])
def test_each_geometry_gets_the_coefficients_that_it_gets_alone(force_tangent):
    geometry = combined(ALL)
    coefficients, cosines = get_phase_station_directionality(coords(geometry), GRID, geometry_df=geometry,
                                                             force_tangent=force_tangent, return_fiber_cosines=True)
    geometries = parts()
    alone = [get_phase_station_directionality(coords(geometries[name]), GRID, geometry_df=geometries[name],
                                              force_tangent=force_tangent, return_fiber_cosines=True)
             for name in ALL]
    for phase in ('P', 'SV', 'SH'):
        np.testing.assert_array_equal(coefficients[phase], np.concatenate([a[0][phase] for a in alone], axis=1))
    np.testing.assert_array_equal(cosines, np.concatenate([a[1] for a in alone], axis=1))
    # Without the fiber cosines, the same coefficients
    only = get_phase_station_directionality(coords(geometry), GRID, geometry_df=geometry, force_tangent=force_tangent)
    for phase in ('P', 'SV', 'SH'):
        np.testing.assert_array_equal(only[phase], coefficients[phase])


def test_das_channels_of_a_combined_geometry_are_projected_onto_their_fiber():
    geometry = combined(['3C stations', 'Cable 10 m'])
    coefficients = get_phase_station_directionality(coords(geometry), GRID, phases=('P',), geometry_df=geometry)
    np.testing.assert_array_equal(coefficients['P'][:, :3], 1.0)
    assert np.nanmin(coefficients['P'][:, 3:]) > 1.0


@pytest.mark.parametrize('names, required', [
    (['3C stations', '3C stations B'], False),
    (['3C stations', 'Z stations'], True),
    (['3C stations', 'Cable 10 m'], True),
    (['Cable 10 m', 'Cable 20 m'], True),
])
def test_combined_geometry_requires_projection_if_one_of_its_geometries_does(names, required):
    assert geometry_requires_receiver_projection(combined(names)) is required
