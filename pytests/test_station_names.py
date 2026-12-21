"""Both plots draw each station name at its station, whatever the order and the labels of the rows (#23).

The names were taken in the order of the rows, but the coordinates were looked up by the label of
the row. The names were therefore at the wrong stations for a sorted geometry, and the plots stopped
with a ``KeyError`` for a part of a geometry and, with pandas 3, for a combined geometry.
"""
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pynetdesign.modelling.io import combine_geometry
from pynetdesign.visualization.geometry import plot_stations_view
from pynetdesign.visualization.sensitivity import plot_sensitivity_slice

STATIONS = pd.DataFrame({'Name': ['ST1', 'ST2', 'ST3'],
                         'X': [100.0, 900.0, 500.0],
                         'Y': [200.0, 300.0, 800.0],
                         'Z': [150.0, 250.0, 350.0],
                         'NoiseLevel': 5e-9})
CABLE = pd.DataFrame({'X': 600.0, 'Y': 400.0, 'Z': np.arange(100.0, 500.0, 100.0), 'NoiseLevel': 5e-12})
GEOMETRIES = {
    'as read': STATIONS,
    'sorted': STATIONS.sort_values('X'),
    'part': STATIONS[STATIONS['X'] > 200.0],
    'combined': combine_geometry(STATIONS, CABLE, names=['Stations', 'DAS']),
}
GRID = np.linspace(0.0, 1000.0, 6)


@pytest.fixture(autouse=True)
def _no_show(monkeypatch):
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    yield
    plt.close('all')


def stations_view(geometry, view, **options):
    return plot_stations_view(geometry, view=view, **options)[:2]


def sensitivity_slice(geometry, view, grid=GRID, **options):
    values = np.add.outer(GRID, grid)
    axes = {f'{view[0]}i': GRID, f'{view[1]}i': grid}
    return plot_sensitivity_slice(values, geometry_df=geometry, **axes, **options)[:2]


def pixels(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()


@pytest.mark.parametrize('view', ['xy', 'xz', 'yz'])
@pytest.mark.parametrize('geometry', GEOMETRIES.values(), ids=GEOMETRIES.keys())
@pytest.mark.parametrize('plot', [stations_view, sensitivity_slice])
def test_each_name_is_at_its_station(plot, geometry, view):
    _, ax = plot(geometry, view)
    drawn = {text.get_text().strip(): text.get_position() for text in ax.texts}
    horizontal, vertical = view.upper()
    named = geometry[geometry['Name'].notna()]
    assert drawn == dict(zip(named['Name'], zip(named[horizontal], named[vertical])))


def test_slice_draws_no_names_of_receivers_outside_the_map():
    # The map begins at a depth of 300 m, so only ST3 is inside
    grid = np.linspace(300.0, 1000.0, 6)
    inside = STATIONS[STATIONS['Z'] > 300.0]
    all_stations = pixels(sensitivity_slice(STATIONS, 'xz', grid)[0])
    assert np.array_equal(all_stations, pixels(sensitivity_slice(inside, 'xz', grid)[0]))
    assert not np.array_equal(all_stations, pixels(sensitivity_slice(inside, 'xz', grid, plot_names=False)[0]))
