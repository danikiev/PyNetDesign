"""With clb_range, the sensitivity slice draws the magnitudes outside the range in the end colours of the
colormap in both plot styles, and its colorbar shows a triangle at each end (#15)."""
import warnings

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from pynetdesign.visualization.sensitivity import plot_sensitivity_slice

GX = GZ = np.arange(0.0, 1001.0, 100.0)
VALUES = np.add.outer(GX, GZ) / 1000.0  # magnitudes from 0 to 2, linear in x and z
CLB_RANGE = (0.5, 1.5)
BELOW = (70.0, 70.0)  # magnitude 0.14
INSIDE = (240.0, 730.0)  # magnitude 0.97
ABOVE = (930.0, 930.0)  # magnitude 1.86
NAN_NODE = (500.0, 500.0)
GRAY = np.array([128, 128, 128])
STYLES = ['contourf', 'imshow']


@pytest.fixture(autouse=True)
def _no_show(monkeypatch):
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    yield
    plt.close('all')


def with_nan():
    values = VALUES.copy()
    values[np.searchsorted(GX, NAN_NODE[0]), np.searchsorted(GZ, NAN_NODE[1])] = np.nan
    return values


def plot(values, style, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Data contains NaN')
        fig, ax, _, cbar = plot_sensitivity_slice(values, xi=GX, zi=GZ, plt_style=style, plt_contours=False, **kwargs)
    return fig, ax, cbar


def rgb_at(fig, ax, point):
    """Colour of the drawn figure at a point given in data coordinates."""
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())
    col, row = ax.transData.transform(point)
    return image[int(round(image.shape[0] - row)), int(round(col)), :3].astype(int)


def colormap_rgb(fraction):
    """Colour of the default colormap at a fraction of the colorbar range, in 0-255."""
    return np.array(plt.get_cmap('cmc.bilbao')(fraction)[:3]) * 255


@pytest.mark.parametrize('style', STYLES)
@pytest.mark.parametrize('nan_cell', [False, True])
def test_magnitudes_outside_the_range_get_the_end_colours(style, nan_cell):
    fig, ax, _ = plot(with_nan() if nan_cell else VALUES, style, clb_range=CLB_RANGE)
    np.testing.assert_allclose(rgb_at(fig, ax, BELOW), colormap_rgb(0.0), atol=2)
    np.testing.assert_allclose(rgb_at(fig, ax, ABOVE), colormap_rgb(1.0), atol=2)


@pytest.mark.parametrize('style', STYLES)
def test_cells_without_a_magnitude_stay_gray(style):
    fig, ax, _ = plot(with_nan(), style, clb_range=CLB_RANGE)
    np.testing.assert_allclose(rgb_at(fig, ax, NAN_NODE), GRAY, atol=2)


@pytest.mark.parametrize('style', STYLES)
def test_cells_inside_the_range_keep_their_colours(style):
    # contourf fills the interval from 0.95 to 1.00, which holds 0.97, with the colour of its midpoint,
    # and imshow fills the pixel of the node (200, 700) with the colour of its magnitude 0.9
    value = 0.975 if style == 'contourf' else 0.9
    fig, ax, _ = plot(VALUES, style, clb_range=CLB_RANGE)
    expected = colormap_rgb((value - CLB_RANGE[0]) / (CLB_RANGE[1] - CLB_RANGE[0]))
    np.testing.assert_allclose(rgb_at(fig, ax, INSIDE), expected, atol=2)


@pytest.mark.parametrize('style', STYLES)
def test_colorbar_keeps_the_range_and_shows_a_triangle_at_each_end(style):
    _, _, cbar = plot(VALUES, style, clb_range=CLB_RANGE)
    assert cbar.extend == 'both'
    assert cbar.ax.get_ylim() == pytest.approx(CLB_RANGE)


@pytest.mark.parametrize('style', STYLES)
def test_without_clb_range_nothing_is_extended(style):
    _, _, cbar = plot(VALUES, style)
    assert cbar.extend == 'neither'
    if style == 'contourf':
        assert cbar.mappable.extend == 'neither'


@pytest.mark.parametrize('style', STYLES)
def test_clb_range_with_numbers_of_numpy(style):
    """The integers of numpy, for example from the minimum and the maximum of an array, are numbers too (#36)."""
    _, _, cbar = plot(VALUES, style, clb_range=(np.int64(0), np.int32(1)))
    assert (cbar.vmin, cbar.vmax) == (0, 1)
    with pytest.raises(ValueError, match='clb_range'):
        plot(VALUES, style, clb_range=(0, '1'))
