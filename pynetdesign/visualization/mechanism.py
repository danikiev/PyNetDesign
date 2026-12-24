from typing import Union

import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
import numpy as np
import pandas as pd

from pynetdesign.modelling.utils import das_gauge_lengths, source_moment_tensor

def plot_source_mechanism(source_mechanism: Union[str, dict],
                          event_coords: np.ndarray=None,
                          geometry_df: pd.DataFrame=None,
                          color: str='0.65',
                          plot_labels: bool=True,
                          ax=None):
    r"""
    Plots a source mechanism as a beach ball, and the directions in which the waves of an event leave towards the receivers.

    The beach ball is the lower half of a sphere around the event, seen from above, with the north at the top
    (equal-area projection). In the filled areas, the P wave pushes the ground away from the event, and in the white
    areas, it pulls the ground towards the event. On the lines between them, the nodal planes, the P wave is zero.
    A ray that leaves the event upwards is drawn at the opposite point of the sphere, where the P wave is the same.
    A receiver near a line thus needs a larger event than one in the middle of an area.

    Parameters
    ----------
    source_mechanism : :obj:`str` or :obj:`dict`
        Source mechanism, see :func:`~pynetdesign.modelling.utils.source_moment_tensor`. An unknown mechanism is a white
        circle with a question mark
    event_coords : :obj:`numpy.ndarray`, optional
        Coordinates [x, y, z] of an event
    geometry_df : :obj:`pandas.DataFrame`, optional
        Geometry data frame with the receivers for which to draw the directions, needed with ``event_coords``
    color : :obj:`str`, optional, default: '0.65' (gray)
        Color of the filled areas
    plot_labels : :obj:`bool`, optional, default: True
        Flag to plot the N of the north and the names of the stations or not (True or False)
    ax : :obj:`matplotlib.axes.Axes`, optional
        Axes to draw in, for example a small one inside a map (default: a new figure)

    Returns
    -------
    fig : :obj:`matplotlib.figure.Figure`
        The figure object containing the plot.
    ax : :obj:`matplotlib.axes.Axes`
        The axes object of the plot.

    Raises
    ------
    ValueError :
        if source_mechanism is not valid
    ValueError :
        if only one of event_coords and geometry_df is given

    """
    tensor = source_moment_tensor(source_mechanism)
    if (event_coords is None) != (geometry_df is None):
        raise ValueError("The directions to the receivers need both event_coords and geometry_df")

    # Create figure, or draw in the given axes
    new_figure = ax is None
    if new_figure:
        _, ax = plt.subplots(figsize=(6, 6))
    ax.set_aspect('equal', 'box')
    ax.axis('off')
    limit = 1.2 if plot_labels else 1.03
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)

    # Points of the lower half of the sphere: a direction n (X east, Y north, Z down) is at
    # (n_x, n_y) / sqrt(1 + n_z)
    radius, azimuth = np.meshgrid(np.linspace(0, 1, 101), np.radians(np.linspace(0, 360, 361)))
    east, north = radius * np.sin(azimuth), radius * np.cos(azimuth)
    ax.fill(east[:, -1], north[:, -1], facecolor='white', edgecolor='none', zorder=1)
    if tensor is None:
        path = TextPath((0, 0), '?', size=1.4)
        center = path.get_extents().get_points().mean(axis=0)
        ax.add_patch(PathPatch(path.transformed(Affine2D().translate(*-center)), facecolor=color, edgecolor='none',
                               zorder=2))
    else:
        scale = np.sqrt(2 - radius**2)
        directions = np.stack([scale * east, scale * north, 1 - radius**2], axis=-1)
        p_wave = np.sum((directions @ tensor) * directions, axis=-1)
        if p_wave.max() > 0:
            ax.contourf(east, north, p_wave, levels=[0, 2], colors=[color], zorder=2)
        if p_wave.min() < 0 < p_wave.max():
            ax.contour(east, north, p_wave, levels=[0], colors='black', linewidths=1, zorder=3)
    ax.plot(east[:, -1], north[:, -1], color='black', linewidth=1.2, zorder=3)
    if plot_labels:
        ax.text(0, 1.04, 'N', ha='center', va='bottom', fontsize=12)

    # Directions of the straight rays from the event to the receivers
    if event_coords is not None:
        directions = geometry_df[['X', 'Y', 'Z']].to_numpy(dtype=float) - np.asarray(event_coords, dtype=float)
        directions = directions / np.linalg.norm(directions, axis=1, keepdims=True)
        directions = np.where(directions[:, [2]] < 0, -directions, directions)
        east, north = (directions[:, :2] / np.sqrt(1 + directions[:, [2]])).T
        das = np.isfinite(das_gauge_lengths(geometry_df, len(geometry_df)))
        ax.scatter(east[das], north[das], s=12, marker='o', color='tab:blue', zorder=4)
        ax.scatter(east[~das], north[~das], s=100, marker='^', facecolors='tab:blue', edgecolors='white', zorder=5)
        if plot_labels and 'Name' in geometry_df.columns:
            for name, x, y in zip(geometry_df['Name'], east, north):
                if isinstance(name, str):
                    ax.annotate(name, (x, y), xytext=(8, 4), textcoords='offset points', fontsize=12, zorder=6)

    if new_figure:
        plt.show()

    return ax.figure, ax
