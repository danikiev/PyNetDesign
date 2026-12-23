"""A receiver at the position of an event records nothing for this event, also if the coordinates differ only
by rounding (#29).

The other receivers then decide the detection. A receiver further away than 1e-6 m counts."""
import warnings

import numpy as np
import pandas as pd
import pytest

from pynetdesign.modelling.classes import DetectionParameters
from pynetdesign.modelling.core import get_mag_sensitivity, get_mag_sensitivity_local
from pynetdesign.modelling.io import combine_geometry

VELOCITY = pd.DataFrame({
    'Depth': [0], 'Vp': [4300.0], 'VpVsRatio': [1.73], 'Qp': [100.0], 'Qs': [50.0],
    'Rho': [2300.0], 'Ep': [0.0], 'Dt': [0.0], 'Gm': [0.0],
})
VELOCITY.attrs['model_type'] = 'homo'

# The first station, which is also a channel of the cable
RECEIVER = np.array([[0.3, 0.0, 100.0]])
# The same point with the next larger number of the computer for each coordinate, such as 0.1 + 0.2 in place of
# 0.3, and with the resolution of UTM coordinates
ROUNDED = [np.nextafter(RECEIVER, np.inf), RECEIVER + 1e-9]
at_the_receiver = pytest.mark.parametrize('event', [RECEIVER, *ROUNDED], ids=['exact', 'next number', 'UTM'])


def geometry(coords, noise_type, noise_level, **attrs):
    df = pd.DataFrame(coords, columns=['X', 'Y', 'Z'], dtype=float)
    df['Name'] = [f"R{i}" for i in range(len(df))]
    df['NoiseLevel'] = noise_level
    df.attrs.update(noise_type=noise_type, _is_combined=False, **attrs)
    return df


def stations():
    return geometry([[0.3, 0, 100], [400, 0, 150], [0, 300, 120], [250, 250, 90]], 'velocity', 1e-7)


def cable():
    """DAS cable with a vertical and a horizontal part, so that it records P and S waves."""
    z = np.arange(50.0, 200.0, 5.0)
    x = 0.3 + np.arange(5.0, 150.0, 5.0)
    return geometry(np.vstack([np.column_stack([np.full(z.size, 0.3), np.zeros(z.size), z]),
                               np.column_stack([x, np.zeros(x.size), np.full(x.size, z[-1])])]),
                    'strain rate', 5e-9, gauge_length=10.0)


def stations_and_cable():
    return combine_geometry(stations(), cable(), names=['Stations', 'Cable'])


def parameters(min_stations, **options):
    return DetectionParameters(min_SNR_p=2, min_SNR_s=2, min_stations_p=min_stations,
                               min_stations_s=min_stations, **options)


@pytest.mark.parametrize('wave_mode', ['P', 'S', 'PS'])
@pytest.mark.parametrize('stress_drop', [None, 1e6])
@pytest.mark.parametrize('fs_factor', ['constant', 'plane_wave'])
@pytest.mark.parametrize('network', [stations, cable, stations_and_cable])
def test_same_magnitude_as_exactly_at_the_receiver(network, fs_factor, stress_drop, wave_mode):
    for min_stations in (1, 3):
        params = parameters(min_stations, fs_factor=fs_factor, stress_drop=stress_drop)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            exact, *rounded = [get_mag_sensitivity(event, network(), VELOCITY, params, wave_mode=wave_mode)
                               for event in (RECEIVER, *ROUNDED)]
        assert np.isfinite(exact).all()
        for magnitude in rounded:
            assert magnitude == pytest.approx(exact, abs=1e-6)


@at_the_receiver
def test_the_other_receivers_decide(event):
    single = get_mag_sensitivity_local(event, stations(), VELOCITY, parameters(1))
    assert np.isnan(single[:, 0, 0]).all()
    assert np.isfinite(single[:, 0, 1:]).all()
    # The network has the magnitude that it has without this station
    for min_stations in (1, 3):
        assert (get_mag_sensitivity(event, stations(), VELOCITY, parameters(min_stations))
                == get_mag_sensitivity(event, stations()[1:], VELOCITY, parameters(min_stations)))


def test_channels_on_the_lines_of_the_grid():
    """Channels every 7 m, and grid points at the depths of channels, 12 of them only up to rounding."""
    channels = np.arange(0.0, 500.0, 7.0)
    depths = 0.7 * np.arange(20, 700, 10)
    exact = np.round(depths, 1)
    assert np.isin(exact, channels).all() and np.sum(depths != exact) == 12
    vertical_cable = geometry(np.column_stack([0 * channels, 0 * channels, channels]), 'strain rate', 5e-9,
                              gauge_length=10.0)
    magnitude, expected = [get_mag_sensitivity(np.column_stack([0 * z, 0 * z, z]), vertical_cable, VELOCITY,
                                               parameters(1), wave_mode='P') for z in (depths, exact)]
    assert np.isfinite(expected).all()
    np.testing.assert_allclose(magnitude, expected, atol=1e-6)


@pytest.mark.parametrize('distance', [1e-5, 1e-3, 1.0])
def test_a_receiver_close_to_the_event_counts(distance):
    magnitude, without = [get_mag_sensitivity(RECEIVER + [[distance, 0, 0]], network, VELOCITY, parameters(1),
                                              wave_mode='P') for network in (stations(), stations()[1:])]
    assert magnitude < without - 1


@at_the_receiver
def test_strict_nan_check_raises_an_error(event):
    with pytest.raises(ValueError, match="Zero distance"):
        get_mag_sensitivity(event, stations(), VELOCITY, parameters(1), strict_nan_check=True)
