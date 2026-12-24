"""DetectionParameters keeps the values of the user: a default that follows another parameter also follows its
later change (#36)."""
import copy
import pickle

import numpy as np
import pandas as pd
import pytest

from pynetdesign.modelling.classes import DetectionParameters
from pynetdesign.modelling.core import get_mag_sensitivity

VELOCITY = pd.DataFrame({'Vp': [4500.0], 'VpVsRatio': [1.73], 'Qp': [100.0], 'Qs': [50.0], 'Rho': [2300.0]})
VELOCITY.attrs['model_type'] = 'homo'
GRID = np.array([[1000.0, 500.0, 2500.0], [1500.0, 700.0, 2000.0]])


def parameters(**options):
    return DetectionParameters(min_SNR_p=2, min_SNR_s=2, min_stations_p=3, min_stations_s=3, **options)


def run(params):
    geometry_df = pd.DataFrame({'X': [0.0, 0.0, 3000.0], 'Y': [0.0, 4000.0, 2000.0], 'Z': 0.0, 'NoiseLevel': 5e-9})
    geometry_df.attrs.update(noise_type='velocity', noise_unit='m/s', _is_combined=False)
    return get_mag_sensitivity(GRID, geometry_df, VELOCITY, params)


@pytest.mark.parametrize('name, values', [('stress_drop', (None, 1e6, None)), ('free_surface', (True, False, None)),
                                          ('fs_mode', (None, 'off', 'on'))])
def test_a_parameter_can_change_after_a_run(name, values):
    """Each run is that of new parameters with the same value."""
    params, magnitudes = parameters(), []
    for value in values:
        setattr(params, name, value)
        magnitudes.append(run(params))
        np.testing.assert_array_equal(magnitudes[-1], run(parameters(**{name: value})))
    assert not np.allclose(magnitudes[0], magnitudes[1], atol=0.01)


def test_the_default_corner_frequencies_follow_the_stress_drop():
    params = parameters()
    for stress_drop, expected in ((None, 100), (1e6, None), (None, 100)):
        params.stress_drop = stress_drop
        params.validate()
        assert (params.f_p_corner, params.f_s_corner) == (expected, expected)


def test_corner_frequencies_of_the_user_still_exclude_a_stress_drop():
    params = parameters(f_p_corner=30.0)
    params.validate()
    assert (params.f_p_corner, params.f_s_corner) == (30.0, 100)
    params.stress_drop = 1e6
    with pytest.raises(ValueError, match='not both'):
        params.validate()
    params.f_p_corner = None
    params.validate()
    params.stress_drop, params.f_s_corner = None, -1.0
    with pytest.raises(ValueError, match='S-wave corner frequency must be positive'):
        params.validate()


def test_the_free_surface_flag_decides_the_default_mode_only():
    params = parameters()
    for free_surface, expected in ((None, 'auto'), (True, 'on'), (False, 'off'), (None, 'auto')):
        params.free_surface = free_surface
        params.validate()
        assert params.fs_mode == expected
    params.free_surface, params.fs_mode = True, 'on'
    params.validate()
    params.fs_mode = 'auto'
    with pytest.raises(ValueError, match='either free_surface or fs_mode'):
        params.validate()


@pytest.mark.parametrize('duplicate', [copy.copy, copy.deepcopy, lambda params: pickle.loads(pickle.dumps(params))],
                         ids=['copy', 'deepcopy', 'pickle'])
def test_a_copy_keeps_the_defaults(duplicate):
    params = parameters()
    params.validate()
    params = duplicate(params)
    assert (params.f_p_corner, params.fs_mode) == (100, 'auto')
    params.stress_drop, params.free_surface = 1e6, False
    params.validate()
    assert (params.f_p_corner, params.fs_mode) == (None, 'off')
