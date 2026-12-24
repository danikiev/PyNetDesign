from pynetdesign.modelling.utils import *
from pynetdesign.visualization.utils import get_imshow_extent
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable
import pandas as pd
import numpy as np
from typing import Union, Optional
import cmcrameri.cm as cmc
import warnings

def plot_sensitivity_slice(sens_data: np.ndarray, 
                           xi: np.ndarray=None, 
                           yi: np.ndarray=None,
                           zi: np.ndarray=None,
                           geometry_df: pd.DataFrame=None,
                           plot_title: str=None,
                           clb_title: str=None,
                           clb_range: tuple=None,
                           dcolormap: Optional[Union[str, mcolors.Colormap]] = 'cmc.bilbao',
                           plt_style: str='contourf',
                           plt_levels: int=None,
                           plt_contours: bool=True,
                           plot_names: bool=True,
                           station_marker_size: int = 100,
                           use_warnings: bool=True):
    r"""
    Plots magnitude sensitivity in map or side view with stations plotted as non-filled triangles with name labels.
    Cells without a magnitude (NaN) are drawn in gray.
    
    Parameters
    ----------
    sens_data : :obj:`numpy.ndarray`
        Data for sensitivity map: the magnitudes at the n1 * n2 grid nodes as an array of shape
        (n1, n2), where n1 and n2 are the lengths of the first and the second coordinate vector
        that are given, in the order xi, yi, zi. A one-dimensional array has the same order,
        that of :func:`~pynetdesign.modelling.utils.generate_grid`. With n1 = n2, exchanged
        axes can not be noticed.
    xi : :obj:`numpy.ndarray`, optional
        Vector of x coordinates for sensitivity
    yi : :obj:`numpy.ndarray`, optional
        Vector of y coordinates for sensitivity
    zi : :obj:`numpy.ndarray`, optional
        Vector of z coordinates for sensitivity        
    geometry_df : :obj:`pandas.dataframe`, optional
        Geometry data frame containing station names and coordinates
    plot_title : :obj:`str`, optional
        Plot title (default: 'Magnitude sensitivity slice')
    clb_title : :obj:`str`, optional
        Colorbar title (default: '$M_w$')
    clb_range : :obj:`tuple`, optional
        Colorbar range (default: automatic). Magnitudes outside the range get the end
        colors of the colormap, and the colorbar shows a triangle at each end.
    dcolormap : :obj:`str` or :obj:`matplotlib.colors.Colormap`, default: 'cmc.bilbao'
        Data colormap to use for the plot
    plt_style : :obj:`str`, {'contourf','imshow'}, optional, default: 'contourf'
        Plot style. 'imshow' draws one cell around each grid node. 'contourf' interpolates
        between the nodes, so its gray area around a node without a magnitude reaches the
        next nodes
    plt_levels : :obj:`int`, optional, default: 21 if None
        Number of levels to plot in contours within the colorbar range.
        Has no effect on imshow
    plt_contours : :obj:`bool`, optional, default: True
        Flag to plot contours
    plot_names : :obj:`bool`, optional, default: True
        Flag to plot the names of the stations inside the map or not (True or False)
    station_marker_size : :obj:`int`, optional, default: 100
        Size of the station markers in the scatter plot
    use_warnings: :obj:`bool`, optional, default: True
        If True, enable warnings, if False, disable them

    Returns
    -------
    fig : :obj:`matplotlib.figure.Figure`
        The figure object containing the plot.
    ax : :obj:`matplotlib.axes.Axes`
        The axes object of the plot.
    cax : :obj:`matplotlib.axes.Axes`
        The axes object for the colorbar.
    cbar : :obj:`matplotlib.colorbar.Colorbar`
        The colorbar object.

    Raises
    ------
    ValueError :
        if two or more coordinate vectors are None
    ValueError :
        if all three coordinate vectors are not None
    ValueError :
        if clb_range is not a tuple with two numeric values
    ValueError :
        if plt_style is not from the list of possible types
    
    """
    cmap, levels, vmin, vmax, extend = _slice_options(xi, yi, zi, clb_range, dcolormap, plt_style, plt_levels)

    # Check if plot title is set
    if plot_title is None:
        plot_title = 'Magnitude sensitivity slice'

    # Check if colorbar title is set
    if clb_title is None:
        clb_title = '$M_w$'

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 10))

    # Plot the slice with the stations
    im = _draw_slice(ax, sens_data, xi, yi, zi, geometry_df, plot_title, cmap, levels, vmin, vmax, extend,
                     plt_style, plt_contours, plot_names, station_marker_size, use_warnings)

    # Enable axis divider
    divider = make_axes_locatable(ax)
    # Create an axes on the right side of ax. The width of cax will be 5%
    # of ax and the padding between cax and ax will be fixed at 0.2 inch.
    cax = divider.append_axes("right", size="5%", pad=0.2)
    # Create colorbar on the new axes
    cbar = plt.colorbar(im, cax=cax, location='right', extend=extend)

    # Colorbar title
    cbar.set_label(clb_title)  

    plt.show()

    return fig, ax, cax, cbar

def _slice_options(xi, yi, zi, clb_range, dcolormap, plt_style, plt_levels):
    """
    Check the options that both plots share, and return the colormap, the contour levels, the
    limits of the colors and ``extend``. Without ``clb_range``, matplotlib sets the limits.
    """
    # Check the input:
    if sum(v is not None for v in [xi, yi, zi]) != 2:
        raise ValueError("Two and only two coordinate vectors must be present")
    
    # Define colormap
    if isinstance(dcolormap, str):
        cmap = plt.get_cmap(dcolormap)
    elif isinstance(dcolormap, mcolors.Colormap):
        cmap = dcolormap
    else:
        raise ValueError(f"Colormap type is unknown: {dcolormap}")

    # Gray for the cells without a magnitude (NaN). with_extremes returns a copy,
    # so a colormap passed in does not change
    cmap = cmap.with_extremes(bad='gray')

    # Check plot
    if plt_style not in ('contourf','imshow'):
        raise ValueError("Unknown plot style: " + plt_style)

    # Check plot levels
    if plt_levels is None:
        plt_levels = 21

    # Check and set colorbar range
    vmin = vmax = None
    extend = 'neither'
    if clb_range is not None:
        # Check if clb_range is a tuple with two values
        if (not isinstance(clb_range, tuple) or 
                len(clb_range) != 2 or 
                not contains_only_numeric(clb_range)):
            raise ValueError("clb_range must be a tuple with two numeric values")
        else:            
            vmin, vmax = clb_range
            levels = np.linspace(vmin, vmax, plt_levels)
            # The magnitudes outside the range get the end colors of the colormap also
            # in contourf, and the colorbar shows a triangle at each end
            extend = 'both'
    else:
        levels = plt_levels

    return cmap, levels, vmin, vmax, extend

def _draw_slice(ax, sens_data, xi, yi, zi, geometry_df, plot_title, cmap, levels, vmin, vmax, extend,
                plt_style, plt_contours, plot_names, station_marker_size, use_warnings):
    """Draw one slice with its stations in the axes ``ax``, without a colorbar, and return its image."""
    # Ensure equal scaling
    ax.set_aspect('equal', 'box')

    # Add grid and labels
    ax.grid(True)    
    ax.set_title(plot_title)

    # Get plot coordinates and set axes labels
    if zi is None:
        ci1 = xi
        ci2 = yi        
        ax.set_xlabel('X Coordinate')
        ax.set_ylabel('Y Coordinate')
    elif xi is None:
        ci1 = yi
        ci2 = zi        
        ax.set_xlabel('Y Coordinate')
        ax.set_ylabel('Z Coordinate')
    elif yi is None:
        ci1 = xi
        ci2 = zi        
        ax.set_xlabel('X Coordinate')
        ax.set_ylabel('Z Coordinate')

    # Set extent so that the imshow pixels are centred on the grid nodes
    extent = get_imshow_extent(ci1, ci2)

    # Check data dimensions and reshape if needed
    if sens_data.ndim==1:
        sens_data = reshape_data(sens_data,ci1,ci2)
    elif sens_data.shape != (len(ci1), len(ci2)):
        plt.close(ax.figure)
        raise ValueError("sens_data dimensions do not match coordinate vectors.")
    
    # Transpose data for plotting
    pdata = np.transpose(sens_data)

    # imshow draws the cells without a magnitude in the gray of the colormap, and contourf
    # leaves them unfilled, so that they show the gray background of the axes
    if np.isnan(pdata).any():
        if use_warnings:
            warnings.warn("Data contains NaN values. They will be plotted in gray.")
        ax.set_facecolor('gray')

    # Plot the sensitivity data as a heatmap in desired style    
    if plt_style == "contourf":
        im = ax.contourf(ci1,ci2,pdata, levels, cmap=cmap, extent=extent, extend=extend)
    elif plt_style == "imshow":
        steps = [np.diff(np.asarray(ci, dtype=float)) for ci in (ci1, ci2)]
        if all(np.allclose(step, step.mean(), rtol=1e-6, atol=0.0) for step in steps):
            im = ax.imshow(pdata,
                           origin='lower',
                           extent=extent,
                           cmap=cmap,
                           vmin=vmin,
                           vmax=vmax)
        else:
            # The cells of imshow have the same size. pcolormesh puts the edges halfway
            # between the nodes
            im = ax.pcolormesh(ci1, ci2, pdata, shading='nearest', cmap=cmap, vmin=vmin, vmax=vmax)
    else:
        raise ValueError("Unknown plot style: " + plt_style)

    # Plot contours
    if plt_contours:   
        ax.contour(ci1,ci2,pdata, levels, colors='k', origin='lower', extent=extent, linewidths=0.5)

    # Set axis limits
    ax.set_xlim(ci1.min(), ci1.max())
    if zi is None:        
        ax.set_ylim(ci2.min(), ci2.max())
    else: #reversed for side views
        ax.set_ylim(ci2.max(), ci2.min())
        
    # Plot stations
    if geometry_df is not None:
        
        # Extract data from the data frame
        if zi is None:        
            cs1 = geometry_df['X']
            cs2 = geometry_df['Y']
        elif yi is None:
            cs1 = geometry_df['X']
            cs2 = geometry_df['Z']            
        elif xi is None:
            cs1 = geometry_df['Y']
            cs2 = geometry_df['Z']                
        
        # Check if Name column can be used
        if plot_names:
            if 'Name' in geometry_df.columns:
                names = geometry_df['Name']
            else:
                plot_names = False
                if use_warnings:
                    warnings.warn("Can't plot station names: Name column is missing in the geometry data.")
        
        # Create a scatter plot with triangles        
        scatter = ax.scatter(cs1, cs2, s=station_marker_size, marker='^', facecolors='none', edgecolors='black')
   
        # Add labels to the points with vertical alignment to bottom
        if plot_names:
            for name, c1, c2 in zip(names, cs1, cs2):
                if isinstance(name, str):
                    name = name + " " # to make a gap between the name and the marker
                    # Unlike text, annotate draws nothing for a station outside the map
                    ax.annotate(name, (c1, c2), fontsize=12, ha='right', va='bottom')

    return im

def plot_sensitivity_comparison(sensitivity_data: list,
                                panel_titles: list,
                                xi: np.ndarray=None,
                                yi: np.ndarray=None,
                                zi: np.ndarray=None,
                                geometry_dfs: list=None,
                                plot_title: str=None,
                                clb_title: str=None,
                                clb_range: tuple=None,
                                orientation: str='horizontal',
                                dcolormap: Optional[Union[str, mcolors.Colormap]] = 'cmc.bilbao',
                                plt_style: str='contourf',
                                plt_levels: int=None,
                                plt_contours: bool=True,
                                plot_names: bool=True,
                                station_marker_size: int = 100,
                                figsize: tuple=None,
                                use_warnings: bool=True):
    r"""
    Plots several magnitude sensitivity slices next to each other, with the same colors and one colorbar.
    Each slice is drawn as in :func:`plot_sensitivity_slice`.

    Parameters
    ----------
    sensitivity_data : :obj:`list`
        Data of each slice, all for the same coordinate vectors, as for :func:`plot_sensitivity_slice`
    panel_titles : :obj:`list`
        Title of each slice
    xi : :obj:`numpy.ndarray`, optional
        Vector of x coordinates for sensitivity
    yi : :obj:`numpy.ndarray`, optional
        Vector of y coordinates for sensitivity
    zi : :obj:`numpy.ndarray`, optional
        Vector of z coordinates for sensitivity
    geometry_dfs : :obj:`list`, optional
        Geometry data frame of each slice, containing station names and coordinates,
        or None for a slice without stations (default: no stations)
    plot_title : :obj:`str`, optional
        Title of the figure (default: 'Magnitude sensitivity comparison')
    clb_title : :obj:`str`, optional
        Colorbar title (default: '$M_w$')
    clb_range : :obj:`tuple`, optional
        Colorbar range (default: automatic, for all slices together). Magnitudes outside the
        range get the end colors of the colormap, and the colorbar shows a triangle at each end.
    orientation : :obj:`str`, {'horizontal','vertical'}, optional, default: 'horizontal'
        Arrangement of the slices, side by side or one below the other
    dcolormap : :obj:`str` or :obj:`matplotlib.colors.Colormap`, default: 'cmc.bilbao'
        Data colormap to use for the plot
    plt_style : :obj:`str`, {'contourf','imshow'}, optional, default: 'contourf'
        Plot style. 'imshow' draws one cell around each grid node. 'contourf' interpolates
        between the nodes, so its gray area around a node without a magnitude reaches the
        next nodes
    plt_levels : :obj:`int`, optional, default: 21 if None
        Number of levels to plot in contours within the colorbar range.
        Has no effect on imshow
    plt_contours : :obj:`bool`, optional, default: True
        Flag to plot contours
    plot_names : :obj:`bool`, optional, default: True
        Flag to plot the names of the stations inside the map or not (True or False)
    station_marker_size : :obj:`int`, optional, default: 100
        Size of the station markers in the scatter plot
    figsize : :obj:`tuple`, optional
        Width and height of the figure in inches (default: from the number and the shape of the slices)
    use_warnings : :obj:`bool`, optional, default: True
        If True, enable warnings, if False, disable them

    Returns
    -------
    fig : :obj:`matplotlib.figure.Figure`
        The figure object containing the plot.
    axes : :obj:`numpy.ndarray`
        The axes objects of the slices.
    cbar : :obj:`matplotlib.colorbar.Colorbar`
        The colorbar object.

    Raises
    ------
    ValueError :
        if there is no slice, or not one title and one geometry for each slice
    ValueError :
        if not exactly two coordinate vectors are given
    ValueError :
        if clb_range is not a tuple with two numeric values
    ValueError :
        if orientation or plt_style is not from the list of possible types

    """
    cmap, levels, vmin, vmax, extend = _slice_options(xi, yi, zi, clb_range, dcolormap, plt_style, plt_levels)

    # Check the number of slices
    n_slices = len(sensitivity_data)
    if geometry_dfs is None:
        geometry_dfs = [None] * n_slices
    if n_slices == 0 or len(panel_titles) != n_slices or len(geometry_dfs) != n_slices:
        raise ValueError("There must be at least one slice, and one title and one geometry for each slice")

    # Check orientation
    if orientation not in ('horizontal','vertical'):
        raise ValueError("Unknown orientation: " + orientation)

    # Check if plot title is set
    if plot_title is None:
        plot_title = 'Magnitude sensitivity comparison'

    # Check if colorbar title is set
    if clb_title is None:
        clb_title = '$M_w$'

    # Without a given range, all slices share the range of all magnitudes and the levels that
    # contourf chooses for it
    if clb_range is None:
        magnitudes = np.concatenate([np.ravel(sens_data) for sens_data in sensitivity_data])
        magnitudes = magnitudes[np.isfinite(magnitudes)]
        vmin, vmax = (magnitudes.min(), magnitudes.max()) if magnitudes.size else (0.0, 1.0)
        if vmin == vmax:
            vmin, vmax = vmin - 0.1, vmax + 0.1
        levels = MaxNLocator(levels + 1, min_n_ticks=1).tick_values(vmin, vmax)

    # Create figure. By default, the longer side of a slice has about 5 inches
    width, height = [np.ptp(ci) for ci in (xi, yi, zi) if ci is not None]
    width, height = 5 * width / max(width, height), 5 * height / max(width, height)
    if orientation == 'horizontal':
        n_rows, n_columns, size = 1, n_slices, (n_slices * (width + 0.4) + 1.6, height + 1.1)
    else:
        n_rows, n_columns, size = n_slices, 1, (width + 2.2, n_slices * (height + 0.4) + 0.7)
    fig, axes = plt.subplots(n_rows, n_columns, figsize=figsize or size, sharex=True, sharey=True,
                             squeeze=False, layout='compressed')
    axes = axes.ravel()
    fig.suptitle(plot_title)

    # Plot the slices with the stations
    for ax, sens_data, panel_title, geometry_df in zip(axes, sensitivity_data, panel_titles, geometry_dfs):
        im = _draw_slice(ax, sens_data, xi, yi, zi, geometry_df, panel_title, cmap, levels, vmin, vmax, extend,
                         plt_style, plt_contours, plot_names, station_marker_size, use_warnings)
        ax.label_outer()

    # Create one colorbar for all slices
    cbar = fig.colorbar(im, ax=axes, location='right', pad=0.02, extend=extend)

    # Colorbar title
    cbar.set_label(clb_title)

    plt.show()

    return fig, axes, cbar
