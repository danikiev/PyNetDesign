"""The imshow sensitivity slice centres each pixel on its grid node (#9), also with uneven steps (#38)."""
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from pynetdesign.visualization.sensitivity import plot_sensitivity_comparison, plot_sensitivity_slice
from pynetdesign.visualization.utils import get_imshow_extent

GX = np.array([0.0, 80.0, 160.0, 240.0])
GZ = np.array([0.0, 40.0, 80.0])
VALUES = np.arange(GX.size * GZ.size, dtype=float).reshape(GX.size, GZ.size)


@pytest.fixture(autouse=True)
def _no_show(monkeypatch):
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    yield
    plt.close('all')


def _pixel_centres(image):
    """Pixel centres of an image drawn with origin='lower'."""
    n_rows, n_cols = image.get_array().shape
    left, right, bottom, top = image.get_extent()
    cols = left + (np.arange(n_cols) + 0.5) * (right - left) / n_cols
    rows = bottom + (np.arange(n_rows) + 0.5) * (top - bottom) / n_rows
    return cols, rows


def test_get_imshow_extent_reaches_half_a_step_beyond_the_nodes():
    assert get_imshow_extent(GX, GZ) == pytest.approx((-40.0, 280.0, -20.0, 100.0))
    assert get_imshow_extent(GX, GZ[::-1]) == pytest.approx((-40.0, 280.0, 100.0, -20.0))


def test_pixel_centres_on_grid_nodes():
    _, ax, _, _ = plot_sensitivity_slice(VALUES, xi=GX, zi=GZ,
                                         plt_style='imshow', plt_contours=False)
    image = ax.images[0]
    cols, rows = _pixel_centres(image)
    np.testing.assert_allclose(cols, GX)
    np.testing.assert_allclose(rows, GZ)
    assert ax.get_xlim() == pytest.approx((GX[0], GX[-1]))
    assert ax.get_ylim() == pytest.approx((GZ[-1], GZ[0]))
    # Row 0 of the image holds the values of the first node
    np.testing.assert_allclose(image.get_array()[0], VALUES[:, 0])


def test_descending_vector_keeps_rows_at_their_nodes():
    gz = GZ[::-1]
    values = VALUES[:, ::-1]
    _, ax, _, _ = plot_sensitivity_slice(values, xi=GX, zi=gz,
                                         plt_style='imshow', plt_contours=False)
    image = ax.images[0]
    _, rows = _pixel_centres(image)
    np.testing.assert_allclose(rows, gz)
    np.testing.assert_allclose(image.get_array()[0], values[:, 0])


UNEVEN = np.array([50.0, 100.0, 200.0, 400.0, 800.0, 1600.0])


def _colors_at(ax, points):
    """Colors of the drawn figure at points given in data coordinates."""
    ax.figure.canvas.draw()
    image = np.asarray(ax.figure.canvas.buffer_rgba())
    columns, rows = np.round(ax.transData.transform(points)).astype(int).T
    return image[image.shape[0] - 1 - rows, columns, :3].astype(int)


def _slice(values, **kwargs):
    _, ax, _, cbar = plot_sensitivity_slice(values, plt_style='imshow', plt_contours=False, **kwargs)
    return ax, cbar


def _comparison(values, **kwargs):
    _, axes, cbar = plot_sensitivity_comparison([values, values + 1.0], ['first', 'second'], plt_style='imshow',
                                                plt_contours=False, **kwargs)
    return axes[0], cbar


@pytest.mark.parametrize('plot', [_slice, _comparison])
@pytest.mark.parametrize('descending', [False, True])
def test_uneven_steps_show_each_value_at_its_node(plot, descending):
    """Each cell reaches halfway to the next nodes. The image of imshow has cells of the same size, so the value of
    the depth of 200 m was at 800 m."""
    gx, gz = np.arange(0.0, 1601.0, 200.0), UNEVEN[::-1] if descending else UNEVEN
    values = np.add.outer(gx / 1600.0, np.log2(gz / 50.0))
    values[3, 2] = np.nan
    ax, cbar = plot(values, xi=gx, zi=gz, clb_range=(0.0, 6.0), use_warnings=False)
    assert ax.get_ylim() == pytest.approx((1600.0, 50.0))
    expected = np.array(plt.get_cmap('cmc.bilbao')(values / 6.0))[..., :3] * 255
    expected[3, 2] = 128  # gray
    # Just inside the four corners of the cell of each node, where the axes show it
    halves = [np.pad(np.diff(nodes) / 2, 1, mode='edge') for nodes in (gx, gz)]
    for i, x in enumerate(gx):
        for j, z in enumerate(gz):
            corners = [(x + side * halves[0][i + (side > 0)] * 0.8, z + end * halves[1][j + (end > 0)] * 0.8)
                       for side in (-1, 1) for end in (-1, 1)]
            corners = [(a, b) for a, b in corners if 5 < a < 1595 and 55 < b < 1595]
            np.testing.assert_allclose(_colors_at(ax, corners), np.tile(expected[i, j], (len(corners), 1)), atol=3)


@pytest.mark.parametrize('factor', [1.0, 1.0 + 1e-9])
def test_even_steps_stay_an_image(factor):
    """Also if the steps differ only by rounding, as those of np.linspace."""
    gx = GX.copy()
    gx[1] *= factor
    ax, _ = _slice(VALUES, xi=gx, zi=GZ)
    assert len(ax.images) == 1 and ax.images[0].get_extent() == pytest.approx((-40.0, 280.0, -20.0, 100.0))
