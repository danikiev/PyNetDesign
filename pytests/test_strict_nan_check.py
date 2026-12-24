"""strict_nan_check=True raises an error for an undefined magnitude in the result, not for a receiver that
cannot record a phase (#36)."""
import numpy as np
import pandas as pd
import pytest

from pynetdesign.modelling.classes import DetectionParameters
from pynetdesign.modelling.core import get_mag_sensitivity, get_mag_sensitivity_local
from pynetdesign.modelling.homo import mag_sensitivity_grid
from pynetdesign.modelling.io import combine_geometry
from pynetdesign.modelling.utils import retrieve_min_amps

VELOCITY = pd.DataFrame({'Vp': [4500.0], 'VpVsRatio': [1.73], 'Qp': [100.0], 'Qs': [50.0], 'Rho': [2300.0]})
VELOCITY.attrs['model_type'] = 'homo'
# Not on the axis of the cable, and not at the depth of a channel
GRID = np.array([[1000.0, 500.0, 2505.0], [1500.0, 700.0, 1995.0]])
WAVE_MODES = ('P', 'SV', 'SH', 'S', 'PS')


def stations():
    geometry_df = pd.DataFrame({'X': [0.0, 0.0, 3000.0], 'Y': [0.0, 4000.0, 2000.0], 'Z': 0.0, 'NoiseLevel': 5e-9})
    geometry_df.attrs.update(noise_type='velocity', noise_unit='m/s', _is_combined=False)
    return geometry_df


def vertical_cable():
    geometry_df = pd.DataFrame({'X': 0.0, 'Y': 0.0, 'Z': np.arange(10.0, 1001.0, 30.0), 'NoiseLevel': 1e-9})
    geometry_df.attrs.update(noise_type='strain rate', noise_unit='1/s', gauge_length=10.0, _is_combined=False)
    return geometry_df


def combined():
    return combine_geometry(stations(), vertical_cable())


def run(function, geometry_df, wave_mode, strict_nan_check, grid=GRID):
    params = DetectionParameters(min_SNR_p=2, min_SNR_s=2, min_stations_p=3, min_stations_s=3)
    return function(grid, geometry_df, VELOCITY, params, wave_mode=wave_mode, strict_nan_check=strict_nan_check)


@pytest.mark.parametrize('geometry', [stations, vertical_cable, combined])
@pytest.mark.parametrize('wave_mode', WAVE_MODES)
def test_a_map_without_nan_passes(wave_mode, geometry):
    """Also for one phase, although the other phase has no magnitudes then, and for a vertical cable, which never
    records SH. Only the map of SH on this cable is undefined."""
    expected = run(get_mag_sensitivity, geometry(), wave_mode, False)
    if geometry is vertical_cable and wave_mode == 'SH':
        assert np.isnan(expected).all()
        with pytest.raises(RuntimeError, match='NaN values detected'):
            run(get_mag_sensitivity, geometry(), wave_mode, True)
    else:
        assert np.isfinite(expected).all()
        np.testing.assert_array_equal(run(get_mag_sensitivity, geometry(), wave_mode, True), expected)


@pytest.mark.parametrize('wave_mode', WAVE_MODES)
def test_the_magnitudes_of_the_stations_are_checked_for_the_phases_of_the_run(wave_mode):
    rows = {'P': [0], 'PS': [0, 1]}.get(wave_mode, [1])
    for geometry in (stations, vertical_cable):
        expected = run(get_mag_sensitivity_local, geometry(), wave_mode, False)
        if geometry is vertical_cable and wave_mode == 'SH':
            with pytest.raises(RuntimeError, match='get_mag_sensitivity_local'):
                run(get_mag_sensitivity_local, geometry(), wave_mode, True)
        else:
            assert np.isfinite(expected[rows]).all()
            np.testing.assert_array_equal(run(get_mag_sensitivity_local, geometry(), wave_mode, True), expected)


def test_a_channel_that_records_nothing_raises_only_for_the_stations():
    """P from the side leaves no strain on the channel at the depth of the event. The map needs three other
    channels, but the magnitude of this channel is undefined."""
    grid, cable = np.array([[800.0, 0.0, 310.0]]), vertical_cable()
    assert np.isnan(run(get_mag_sensitivity_local, cable, 'P', False, grid)[0]).sum() == 1
    np.testing.assert_array_equal(run(get_mag_sensitivity, cable, 'P', True, grid),
                                  run(get_mag_sensitivity, cable, 'P', False, grid))
    with pytest.raises(RuntimeError, match='get_mag_sensitivity_local'):
        run(get_mag_sensitivity_local, cable, 'P', True, grid)


@pytest.mark.parametrize('wave_mode', WAVE_MODES)
def test_mag_sensitivity_grid(wave_mode):
    cable = vertical_cable()
    min_amps_p, min_amps_s = retrieve_min_amps(geometry_df=cable, SNR_p=2, SNR_s=2, sample_interval=10.0)
    arguments = dict(grid_coords=GRID, velocity_df=VELOCITY, geometry_df=cable, min_amps_p=min_amps_p,
                     min_amps_s=min_amps_s, min_stations_p=3, min_stations_s=3, wave_mode=wave_mode)
    if wave_mode == 'SH':
        with pytest.raises(RuntimeError, match='mag_sensitivity_grid'):
            mag_sensitivity_grid(**arguments, strict_nan_check=True)
    else:
        np.testing.assert_array_equal(mag_sensitivity_grid(**arguments, strict_nan_check=True),
                                      mag_sensitivity_grid(**arguments))
