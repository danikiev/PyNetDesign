"""``plot_sensitivity_comparison`` draws several sensitivity slices with the same colors and one colorbar, each
slice as ``plot_sensitivity_slice`` draws it (#19)."""
import warnings

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pynetdesign.visualization.sensitivity import plot_sensitivity_comparison, plot_sensitivity_slice

GX, GY, GZ = np.arange(-400.0, 1201.0, 100.0), np.arange(0.0, 901.0, 100.0), np.arange(100.0, 601.0, 100.0)
VIEWS = {'xy': dict(xi=GX, yi=GY), 'xz': dict(xi=GX, zi=GZ), 'yz': dict(yi=GY, zi=GZ)}
STATIONS = pd.DataFrame({'Name': ['ST1', 'ST2'], 'X': [100.0, 900.0], 'Y': [200.0, 700.0], 'Z': [150.0, 450.0]})
CABLE = pd.DataFrame({'X': 600.0, 'Y': 400.0, 'Z': np.arange(100.0, 600.0, 100.0)})
TITLES = ['first', 'second', 'third']
STYLES = ['contourf', 'imshow']


@pytest.fixture(autouse=True)
def _no_show(monkeypatch):
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    yield
    plt.close('all')


def slices(view='xz'):
    """Three slices with different ranges: -0.5 to 0.5, 0.5 to 2.5 and -0.4 to 0.4, the last one with a cell without a magnitude."""
    first, second = VIEWS[view].values()
    values = np.linspace(-0.5, 0.5, first.size * second.size).reshape(first.size, second.size)
    third = 0.8 * values
    third[3, 2] = np.nan
    return [values, 1.5 + 2 * values, third]


def comparison(data=None, view='xz', **options):
    data = slices(view) if data is None else data
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Data contains NaN')
        return plot_sensitivity_comparison(data, TITLES[:len(data)], **VIEWS[view], **options)


def image_of(ax, style):
    return ax.images[0] if style == 'imshow' else next(c for c in ax.collections if getattr(c, 'filled', False))


def rgb_at(ax, points):
    """Colors of the drawn figure at points given in data coordinates."""
    ax.figure.canvas.draw()
    image = np.asarray(ax.figure.canvas.buffer_rgba())
    columns, rows = np.round(ax.transData.transform(points)).astype(int).T
    return image[image.shape[0] - rows, columns, :3].astype(int)


@pytest.mark.parametrize('clb_range', [None, (0.0, 1.0)])
@pytest.mark.parametrize('style', STYLES)
def test_all_slices_have_the_same_colors(style, clb_range):
    fig, axes, cbar = comparison(plt_style=style, clb_range=clb_range)
    images = [image_of(ax, style) for ax in axes]
    limits = clb_range or (-0.5, 2.5)  # the range of all slices
    if style == 'contourf' and clb_range is None:
        # The levels are round numbers, from the last one below this range to the first one above it
        levels = images[0].levels
        assert levels[0] <= limits[0] < levels[1] and levels[-2] < limits[1] <= levels[-1]
        limits = (levels[0], levels[-1])
    for image in images:
        assert image.get_clim() == pytest.approx(limits)
        assert image.get_cmap() == images[0].get_cmap()
        if style == 'contourf':
            np.testing.assert_array_equal(image.levels, images[0].levels)
    assert cbar.ax.get_ylim() == pytest.approx(limits)
    assert cbar.extend == ('neither' if clb_range is None else 'both')
    # One colorbar for all slices
    assert len(fig.axes) == len(axes) + 1


@pytest.mark.parametrize('limits', [(-0.537, 2.213), (0.0, 0.031), (1.0, 4.0)])
@pytest.mark.parametrize('levels', [None, 6])
def test_levels_are_those_of_one_slice_with_the_range_of_all(limits, levels):
    values = np.linspace(*limits, GX.size * GZ.size)
    halves = [np.minimum(values, np.mean(limits)), np.maximum(values, np.mean(limits))]
    _, axes, _ = comparison(halves, plt_levels=levels, plt_contours=False)
    _, ax, _, _ = plot_sensitivity_slice(values, xi=GX, zi=GZ, plt_levels=levels, plt_contours=False)
    for panel in axes:
        np.testing.assert_allclose(image_of(panel, 'contourf').levels, image_of(ax, 'contourf').levels, rtol=1e-12)


@pytest.mark.parametrize('clb_range', [None, (-0.2, 0.3)])
@pytest.mark.parametrize('style', STYLES)
@pytest.mark.parametrize('view', VIEWS)
def test_each_slice_looks_like_the_slice_plot(view, style, clb_range):
    data = slices(view)[2]
    options = dict(plt_style=style, clb_range=clb_range, plt_contours=False)
    _, (panel,), _ = comparison([data], view, geometry_dfs=[STATIONS], **options)
    with pytest.warns(UserWarning, match='Data contains NaN'):
        _, ax, _, _ = plot_sensitivity_slice(data, geometry_df=STATIONS, **VIEWS[view], **options)

    # The colors at points beside the grid lines, one of them in the gray cell
    first, second = VIEWS[view].values()
    points = [(first[i] + 12.0, second[j] + 12.0) for i, j in ((0, 0), (3, 2), (5, 1), (8, 4))]
    np.testing.assert_allclose(rgb_at(panel, points), rgb_at(ax, points), atol=2)
    np.testing.assert_allclose(rgb_at(panel, points)[1], 128, atol=2)

    assert panel.get_xlim() == ax.get_xlim() and panel.get_ylim() == ax.get_ylim()
    assert (panel.get_xlabel(), panel.get_ylabel()) == (ax.get_xlabel(), ax.get_ylabel())
    np.testing.assert_array_equal(panel.collections[-1].get_offsets(), ax.collections[-1].get_offsets())
    assert [(t.get_text(), t.xy) for t in panel.texts] == [(t.get_text(), t.xy) for t in ax.texts]


def test_only_slices_with_missing_magnitudes_are_gray():
    _, axes, _ = comparison()
    gray = matplotlib.colors.to_rgba('gray')
    assert [ax.get_facecolor() == gray for ax in axes] == [False, False, True]


@pytest.mark.parametrize('style', STYLES)
def test_slices_with_the_same_constant_magnitude(style):
    _, axes, _ = comparison([np.full(GX.size * GZ.size, 1.3)] * 2, plt_style=style, plt_contours=False)
    colors = [rgb_at(ax, [(GX[4] + 12.0, GZ[2] + 12.0)]) for ax in axes]
    np.testing.assert_array_equal(colors[0], colors[1])
    # The middle of the colormap
    np.testing.assert_allclose(colors[0][0], 255 * np.array(plt.get_cmap('cmc.bilbao')(0.5)[:3]), atol=6)


@pytest.mark.parametrize('style', STYLES)
def test_slices_without_any_magnitude(style):
    empty = np.full((GX.size, GZ.size), np.nan)
    _, axes, cbar = comparison([slices()[0], empty], plt_style=style, plt_contours=False)
    assert cbar.ax.get_ylim() == pytest.approx((-0.5, 0.5))
    point = [(GX[4] + 12.0, GZ[2] + 12.0)]
    np.testing.assert_allclose(rgb_at(axes[1], point), 128, atol=2)
    _, axes, _ = comparison([empty, empty], plt_style=style, plt_contours=False)
    for ax in axes:
        np.testing.assert_allclose(rgb_at(ax, point), 128, atol=2)


def test_each_slice_has_its_own_stations():
    with pytest.warns(UserWarning, match="Can't plot station names"):
        _, axes, _ = comparison(geometry_dfs=[STATIONS, CABLE, None])
    for ax, geometry in zip(axes, (STATIONS, CABLE)):
        np.testing.assert_array_equal(ax.collections[-1].get_offsets(), geometry[['X', 'Z']])
    assert [t.get_text().strip() for t in axes[0].texts] == ['ST1', 'ST2']
    assert not axes[1].texts and not axes[2].texts
    # Only the filled contours and the contour lines
    assert len(axes[2].collections) == 2


def test_options_of_the_stations_and_contours_apply_to_each_slice():
    _, axes, _ = comparison(geometry_dfs=[STATIONS] * 3, plt_contours=False, plot_names=False, station_marker_size=7)
    for ax in axes:
        filled, stations = ax.collections
        assert filled.filled and list(stations.get_sizes()) == [7] and not ax.texts


@pytest.mark.parametrize('orientation', ['horizontal', 'vertical'])
def test_layout_and_titles(orientation):
    fig, axes, cbar = comparison(orientation=orientation, plot_title='All', clb_title='Label')
    fig.canvas.draw()
    boxes = [ax.get_position() for ax in axes]
    if orientation == 'horizontal':
        assert boxes[0].x1 < boxes[1].x0 < boxes[1].x1 < boxes[2].x0
        assert [ax.get_ylabel() for ax in axes] == ['Z Coordinate', '', '']
        assert [ax.get_xlabel() for ax in axes] == ['X Coordinate'] * 3
    else:
        assert boxes[0].y0 > boxes[1].y1 > boxes[1].y0 > boxes[2].y1
        assert [ax.get_ylabel() for ax in axes] == ['Z Coordinate'] * 3
        assert [ax.get_xlabel() for ax in axes] == ['', '', 'X Coordinate']
    assert [ax.get_title() for ax in axes] == TITLES
    assert fig.get_suptitle() == 'All' and cbar.ax.get_ylabel() == 'Label'
    # The colorbar is on the right of all slices, at the middle of their height
    box = cbar.ax.get_position()
    assert box.x0 > max(b.x1 for b in boxes)
    assert (box.y0 + box.y1) / 2 == pytest.approx((boxes[0].y1 + boxes[-1].y0) / 2, abs=0.05)


def test_default_titles_and_figure_size():
    fig, _, cbar = comparison()
    assert fig.get_suptitle() == 'Magnitude sensitivity comparison' and cbar.ax.get_ylabel() == '$M_w$'
    assert tuple(comparison(figsize=(9.0, 3.0))[0].get_size_inches()) == (9.0, 3.0)


def test_warnings_can_be_disabled():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        plot_sensitivity_comparison(slices(), TITLES, geometry_dfs=[CABLE] * 3, use_warnings=False, **VIEWS['xz'])


@pytest.mark.parametrize('options, message', [
    (dict(sensitivity_data=[], panel_titles=[]), 'at least one slice'),
    (dict(panel_titles=TITLES[:2]), 'one title'),
    (dict(geometry_dfs=[STATIONS]), 'one geometry'),
    (dict(orientation='diagonal'), 'Unknown orientation'),
    (dict(plt_style='pcolor'), 'Unknown plot style'),
    (dict(clb_range=[0.0, 1.0]), 'clb_range must be a tuple'),
    (dict(dcolormap=3), 'Colormap type is unknown'),
    (dict(sensitivity_data=[np.zeros((3, 3))] * 3), 'dimensions do not match'),
    (dict(zi=None), 'Two and only two coordinate vectors'),
    (dict(yi=GY), 'Two and only two coordinate vectors'),
])
def test_wrong_input_gives_an_error_and_no_figure(options, message):
    with pytest.raises(ValueError, match=message):
        plot_sensitivity_comparison(**{**dict(sensitivity_data=slices(), panel_titles=TITLES), **VIEWS['xz'], **options})
    assert not plt.get_fignums()


@pytest.mark.parametrize('vectors', [dict(), dict(xi=GX), dict(xi=GX, yi=GY, zi=GZ)], ids=['none', 'one', 'three'])
def test_the_slice_plot_needs_two_coordinate_vectors(vectors):
    with pytest.raises(ValueError, match='Two and only two coordinate vectors'):
        plot_sensitivity_slice(slices()[0], **vectors)
    assert not plt.get_fignums()
