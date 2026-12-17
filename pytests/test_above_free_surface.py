"""Grid points above the free surface get no magnitude, and the maps draw such cells gray (#14).

No event can occur above the free surface, so ``mag_sensitivity_grid`` gives the grid
points above the free surface level NaN for every receiver and phase, while the points at
or below the level keep their results. ``plot_sensitivity_slice`` draws the cells without
a magnitude in gray in both plot styles, warns about them, and leaves a colormap passed in
unchanged.
"""
import warnings

import matplotlib
matplotlib.use('Agg')

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pynetdesign.modelling.classes import DetectionParameters
from pynetdesign.modelling.core import get_mag_sensitivity
from pynetdesign.modelling.homo import mag_sensitivity_grid
from pynetdesign.visualization.sensitivity import plot_sensitivity_slice

VELOCITY = pd.DataFrame({
    'Depth': [0], 'Vp': [4300.0], 'VpVsRatio': [1.73], 'Qp': [100.0], 'Qs': [50.0],
    'Rho': [2300.0], 'Ep': [0.0], 'Dt': [0.0], 'Gm': [0.0],
})
VELOCITY.attrs['model_type'] = 'homo'

# A column of grid points from 500 m above to 1500 m below the reference level, Z downwards
DEPTHS = np.array([-500.0, -100.0, -50.0, -1.0, 0.0, 1.0, 100.0, 500.0, 1500.0])
GRID = np.column_stack([np.full(DEPTHS.size, 300.0), np.full(DEPTHS.size, 200.0), DEPTHS])
ABOVE = DEPTHS < 0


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


def vertical_cable():
    """Vertical DAS cable from 50 m to 1050 m depth."""
    n = 11
    df = pd.DataFrame({
        'Name': [f"C{i+1}" for i in range(n)],
        'X': np.zeros(n), 'Y': np.zeros(n), 'Z': 50.0 + 100.0 * np.arange(n),
        'NoiseLevel': np.full(n, 1e-9),
    })
    df.attrs['noise_type'] = 'strain rate'
    df.attrs['gauge_length'] = 10.0
    df.attrs['_is_combined'] = False
    return df


GEOMETRIES = {'stations': station_table, 'das': vertical_cable}


def run(geometry_df, grid=GRID, **kwargs):
    amps = np.full(len(geometry_df), 2e-8)
    return mag_sensitivity_grid(grid_coords=grid, velocity_df=VELOCITY, geometry_df=geometry_df,
                                min_amps_p=amps, min_amps_s=amps, min_stations_p=2, min_stations_s=2,
                                wave_mode='PS', **kwargs)


@pytest.mark.parametrize("geometry", GEOMETRIES)
class TestGrid:
    def test_receivers_give_no_magnitude_above_the_surface(self, geometry):
        result = run(GEOMETRIES[geometry](), return_stations=True)
        assert np.all(np.isnan(result[:, ABOVE, :]))
        assert np.all(np.isfinite(result[:, ~ABOVE, :]))

    def test_network_gives_no_magnitude_above_the_surface(self, geometry):
        result = run(GEOMETRIES[geometry]())
        assert np.all(np.isnan(result[ABOVE]))
        assert np.all(np.isfinite(result[~ABOVE]))

    def test_free_surface_level_is_measured_upwards(self, geometry):
        """With fs_level = 100 m, the points from -100 m to 0 m keep their magnitudes."""
        result = run(GEOMETRIES[geometry](), return_stations=True, fs_level=100.0)
        above = DEPTHS < -100.0
        assert np.all(np.isnan(result[:, above, :]))
        assert np.all(np.isfinite(result[:, ~above, :]))

    def test_points_at_or_below_the_surface_keep_their_results(self, geometry):
        geometry_df = GEOMETRIES[geometry]()
        np.testing.assert_array_equal(run(geometry_df, return_stations=True)[:, ~ABOVE, :],
                                      run(geometry_df, grid=GRID[~ABOVE], return_stations=True))
        np.testing.assert_array_equal(run(geometry_df)[~ABOVE], run(geometry_df, grid=GRID[~ABOVE]))


def test_strict_nan_check_rejects_points_above_the_surface():
    with pytest.raises(RuntimeError):
        run(station_table(), strict_nan_check=True)
    assert np.all(np.isfinite(run(station_table(), grid=GRID[~ABOVE], strict_nan_check=True)))


def test_get_mag_sensitivity_gives_no_magnitude_above_the_surface():
    params = DetectionParameters(min_SNR_p=2, min_SNR_s=2, min_stations_p=2, min_stations_s=2)
    result = get_mag_sensitivity(grid_coords=GRID, geometry_df=station_table(), velocity_df=VELOCITY,
                                 params=params)
    assert np.all(np.isnan(result[ABOVE]))
    assert np.all(np.isfinite(result[~ABOVE]))
    with pytest.raises(RuntimeError):
        get_mag_sensitivity(grid_coords=GRID, geometry_df=station_table(), velocity_df=VELOCITY,
                            params=params, strict_nan_check=True)


GX = np.arange(0.0, 1001.0, 100.0)
GZ = np.arange(0.0, 1001.0, 100.0)
VALUES = np.add.outer(GX, GZ) / 1000.0
NAN_NODE = (500.0, 500.0)
FAR_POINT = (320.0, 730.0)
GRAY = np.array([128, 128, 128])


@pytest.fixture
def no_show(monkeypatch):
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    yield
    plt.close('all')


def with_nan():
    values = VALUES.copy()
    values[np.searchsorted(GX, NAN_NODE[0]), np.searchsorted(GZ, NAN_NODE[1])] = np.nan
    return values


def plot(values, style, **kwargs):
    fig, ax, _, _ = plot_sensitivity_slice(values, xi=GX, zi=GZ, plt_style=style, plt_contours=False, **kwargs)
    return fig, ax


def rgb_at(fig, ax, point):
    """Colour of the drawn figure at a point given in data coordinates."""
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())
    col, row = ax.transData.transform(point)
    return image[int(round(image.shape[0] - row)), int(round(col)), :3].astype(int)


def nan_warnings(caught):
    return [w for w in caught if "NaN" in str(w.message)]


@pytest.mark.usefixtures("no_show")
@pytest.mark.parametrize("style", ['contourf', 'imshow'])
class TestPlot:
    def test_cells_without_a_magnitude_are_gray(self, style):
        with pytest.warns(UserWarning, match="NaN"):
            fig, ax = plot(with_nan(), style)
        np.testing.assert_allclose(rgb_at(fig, ax, NAN_NODE), GRAY, atol=2)
        # The other cells keep their colours
        reference_fig, reference_ax = plot(VALUES, style)
        np.testing.assert_array_equal(rgb_at(fig, ax, FAR_POINT), rgb_at(reference_fig, reference_ax, FAR_POINT))

    def test_warning_can_be_switched_off(self, style):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            fig, ax = plot(with_nan(), style, use_warnings=False)
        assert not nan_warnings(caught)
        np.testing.assert_allclose(rgb_at(fig, ax, NAN_NODE), GRAY, atol=2)

    def test_plot_without_nan_is_unchanged(self, style):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            _, ax = plot(VALUES, style)
        assert not nan_warnings(caught)
        assert ax.get_facecolor() == mcolors.to_rgba(plt.rcParams['axes.facecolor'])

    def test_colormap_passed_in_does_not_change(self, style):
        cmap = plt.get_cmap('cmc.bilbao')
        bad = np.array(cmap.get_bad())
        with pytest.warns(UserWarning, match="NaN"):
            fig, ax = plot(with_nan(), style, dcolormap=cmap)
        np.testing.assert_array_equal(cmap.get_bad(), bad)
        np.testing.assert_allclose(rgb_at(fig, ax, NAN_NODE), GRAY, atol=2)
