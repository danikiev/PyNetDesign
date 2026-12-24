"""The axes of plot_stations_view have a width if all receivers have the same coordinate (#38)."""
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pynetdesign.visualization.geometry import plot_stations_view

DEPTHS = np.arange(0.0, 1001.0, 100.0)


@pytest.fixture(autouse=True)
def _no_show(monkeypatch):
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    yield
    plt.close('all')


def limits(view, x=0.0, y=0.0, z=0.0, **kwargs):
    geometry_df = pd.DataFrame({'X': x, 'Y': y, 'Z': z, 'NoiseLevel': 1e-9}, index=range(DEPTHS.size))
    fig, ax, _, _ = plot_stations_view(geometry_df, view=view, plot_names=False, **kwargs)
    fig.canvas.draw()
    assert min(ax.get_window_extent().bounds[2:]) > 20  # pixels
    return (*ax.get_xlim(), *ax.get_ylim())


@pytest.mark.parametrize('view', ['xz', 'yz'])
def test_a_vertical_cable(view):
    """The margin across the cable is that of its depths."""
    assert limits(view, z=DEPTHS) == pytest.approx((-100.0, 100.0, 1100.0, -100.0))
    # Also for a cable that is only almost vertical
    x_min, x_max = limits(view, x=DEPTHS / 1e3, y=DEPTHS / 1e3, z=DEPTHS)[:2]
    assert (x_min, x_max) == pytest.approx((-100.0, 101.0))


def test_a_line_of_stations():
    assert limits('xy', x=DEPTHS) == pytest.approx((-100.0, 1100.0, -100.0, 100.0))
    assert limits('xy', y=DEPTHS) == pytest.approx((-100.0, 100.0, -100.0, 1100.0))
    assert limits('xz', x=DEPTHS, z=5.0) == pytest.approx((-100.0, 1100.0, 105.0, -95.0))


def test_other_networks_and_given_offsets_do_not_change():
    y = 0.3 * DEPTHS
    assert limits('xy', x=DEPTHS, y=y) == pytest.approx((-100.0, 1100.0, -30.0, 330.0))
    # A flat network in a side view: 10 % of the smaller horizontal range
    assert limits('xz', x=DEPTHS, y=y) == pytest.approx((-100.0, 1100.0, 30.0, -30.0))
    assert limits('xz', z=DEPTHS, x_offset=80.0) == pytest.approx((-80.0, 80.0, 1100.0, -100.0))
    points = np.array([[-500.0, 0.0, 0.0], [500.0, 0.0, 2000.0]])
    assert limits('xz', z=DEPTHS, grid_points=points) == pytest.approx((-600.0, 600.0, 2200.0, -200.0))
