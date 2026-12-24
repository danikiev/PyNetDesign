from pynetdesign.modelling.classes import *
from pynetdesign.modelling.utils import *
from pynetdesign.modelling.utils import _detection_groups
from pynetdesign.modelling.io import *

import pynetdesign.modelling.homo as homo

import numpy as np
import pandas as pd
import inspect

def get_mag_sensitivity_local(grid_coords: np.ndarray,
                              geometry_df: pd.DataFrame,
                              velocity_df: pd.DataFrame,
                              params: DetectionParameters,
                              wave_mode: str = 'PS',
                              strict_nan_check: bool = False):
    r"""
    Computes magnitude sensitivity using mag_sensitivity_grid for input local geometry,
    velocity and parameters. Checks if the input geometry is DAS, i.e. has a gauge length and
    uses directionality accordingly.

    Parameters
    ----------
    grid_coords : :obj:`numpy.ndarray`
        Array of grid coordinates [[xs1, ys1, zs1], [xs2, ys2, zs2], ...]
    geometry_df : :obj:`pandas.DataFrame`
        Geometry DataFrame
    velocity_df : :obj:`pandas.DataFrame`
        Velocity model DataFrame
    params : :obj:`pynetdesign.modelling.classes.DetectionParameters`
        Detection parameters
    wave_mode: :obj:`str`, optional, default: 'PS'
        Wave mode to use, can be 'P', 'SV', 'SH', 'S' or 'PS'
    strict_nan_check: :obj:`bool`, optional, default: False
        flag to check if NaN values appear in the result

    Returns
    -------
    Mw_min_stations : :obj:`numpy.ndarray`
        Array of computed minimum moment magnitudes for individual stations

    Raises
    ------
    ValueError :
        if input velocity model is not homogeneous, i.e. contains more than one layer
    RuntimeError :
        if strict_nan_check is True and a station has no magnitude (NaN) for a phase of
        ``wave_mode``; with 'S' and 'PS', a station needs only one of SV and SH
    """
    # Validate parameters
    params.validate()
    warn_free_surface_level(grid_coords, geometry_df, params.fs_mode, params.fs_level, params.fs_deviation,
                            params.fs_factor)

    Mw_min_stations = _mag_sensitivity_stations(grid_coords, geometry_df, velocity_df, params, wave_mode,
                                                strict_nan_check)

    # Check for NaNs in the rows of the phases of the run
    if strict_nan_check:
        rows = [row for row, has_phase in enumerate((wave_mode_has_p(wave_mode), wave_mode_has_s(wave_mode)))
                if has_phase]
        if np.any(np.isnan(Mw_min_stations[rows])):
            current_function = inspect.currentframe().f_code.co_name
            raise RuntimeError(f"Error in function {current_function}: NaN values detected while computing the magnitude sensitivity")

    return Mw_min_stations

def _mag_sensitivity_stations(grid_coords, geometry_df, velocity_df, params, wave_mode, strict_nan_check):
    r"""
    Minimum moment magnitudes of the individual stations, as :func:`get_mag_sensitivity_local`
    gives them for valid parameters, but without its check for NaN: a station that cannot
    record a phase has none, also where the network detects the event.
    """
    # Get gauge length if exists
    gauge_length = geometry_df.attrs.get('gauge_length', None)

    # Receiver projection is decided from the geometry itself: a DAS geometry is
    # projected onto the local cable tangent and a single-component station onto
    # the vertical axis, so no explicit flag is needed here.

    # Get minimum detectable amplitudes
    min_amps_p, min_amps_s = retrieve_min_amps(geometry_df=geometry_df,
                                               SNR_p=params.min_SNR_p,
                                               SNR_s=params.min_SNR_s,
                                               f_p=params.f_p,
                                               f_s=params.f_s,
                                               sample_interval=gauge_length)
    # Get model type
    model_type = velocity_df.attrs['model_type']

    # Make processing based on velocity model type
    if model_type=='homo':

        # Double-check velocity model
        if len(velocity_df)>1:
            raise ValueError("Velocity model is not homogeneous!")

        # Get magnitude sensitivity for all stations
        Mw_min_stations = homo.mag_sensitivity_grid(grid_coords=grid_coords,
                                                    velocity_df=velocity_df,
                                                    geometry_df=geometry_df,
                                                    min_amps_p=min_amps_p,
                                                    min_amps_s=min_amps_s,
                                                    min_stations_p=params.min_stations_p,
                                                    min_stations_s=params.min_stations_s,
                                                    f_p=params.f_p,
                                                    f_s=params.f_s,
                                                    f_p_corner=params.f_p_corner,
                                                    f_s_corner=params.f_s_corner,
                                                    stress_drop=params.stress_drop,
                                                    wave_mode=wave_mode,
                                                    fs_mode=params.fs_mode,
                                                    fs_level=params.fs_level,
                                                    fs_deviation=params.fs_deviation,
                                                    fs_factor=params.fs_factor,
                                                    source_mechanism=params.source_mechanism,
                                                    return_stations=True,
                                                    strict_nan_check=strict_nan_check)

    return Mw_min_stations

def get_mag_sensitivity(grid_coords: np.ndarray,
                        geometry_df: pd.DataFrame,
                        velocity_df: pd.DataFrame,
                        params: DetectionParameters,
                        wave_mode: str = 'PS',
                        strict_nan_check: bool = False):
    r"""
    Computes detectable magnitude sensitivity for input geometry, velocity and parameters.
    It also deals with combined geometries. With ``params.gd_mode = 'single'``, their
    stations form one network. With ``'any'`` or ``'all'``, at least one geometry or every
    geometry must detect the event, each with its own numbers of stations
    (:func:`~pynetdesign.modelling.io.set_parameters_geometry`) or else with those of
    ``params``. A geometry that is not combined uses its own numbers of stations, if it
    has them. The phases that decide the detection are those of ``params.detection_phases``.

    Parameters
    ----------
    grid_coords : :obj:`numpy.ndarray`
        Array of grid coordinates [[xs1, ys1, zs1], [xs2, ys2, zs2], ...]
    geometry_df : :obj:`pandas.DataFrame`
        Geometry DataFrame
    velocity_df : :obj:`pandas.DataFrame`
        Velocity model DataFrame
    params : :obj:`pynetdesign.modelling.classes.DetectionParameters`
        Detection parameters
    wave_mode: :obj:`str`, optional, default: 'PS'
        Wave mode to use, can be 'P', 'SV', 'SH', 'S' or 'PS'
    strict_nan_check: :obj:`bool`, optional, default: False
        flag to check if NaN values appear in the result

    Returns
    -------
    Mw_min_grid : :obj:`numpy.ndarray`
        Array of computed detectable minimum moment magnitudes on the grid

    Raises
    ------
    ValueError :
        if params.detection_phases is not valid or needs a phase that wave_mode does not compute
    ValueError :
        if params.gd_mode is not valid, or if a number of stations of a phase that decides the
        detection is less than 1 or exceeds the number of stations of the network or of a
        geometry that must detect the event
    RuntimeError :
        if strict_nan_check is True and a grid point has no magnitude (NaN)
    """
    # Check the phases that decide the detection, the geometry detection mode and the
    # numbers of stations of each geometry before the computation
    detection_phases = normalize_detection_phases(params.detection_phases, wave_mode)
    gd_mode = normalize_gd_mode(params.gd_mode)
    _detection_groups(n_stations=len(geometry_df),
                      min_stations_p=params.min_stations_p,
                      min_stations_s=params.min_stations_s,
                      wave_mode=wave_mode,
                      geometry_df=geometry_df,
                      gd_mode=gd_mode,
                      detection_phases=detection_phases)

    # Validate parameters
    params.validate()
    warn_free_surface_level(grid_coords, geometry_df, params.fs_mode, params.fs_level, params.fs_deviation,
                            params.fs_factor)

    # Check if it is a combined geometry or not
    if is_combined_geometry(geometry_df):
        Mw_min_stations = None

        # Loop over geometries
        for geometry in get_geometry_names(geometry_df):
            Mw_min_stations_local = _mag_sensitivity_stations(grid_coords, recover_geometry(geometry_df, geometry),
                                                              velocity_df, params, wave_mode, strict_nan_check)
            # Each geometry at its rows of the combined geometry, which can be mixed
            indices = get_station_indices_from_combined_geometry(geometry_df, geometry)
            if Mw_min_stations is None:
                Mw_min_stations = np.empty((*Mw_min_stations_local.shape[:2], len(geometry_df)))
            Mw_min_stations[:, :, indices] = Mw_min_stations_local
    else:
        Mw_min_stations = _mag_sensitivity_stations(grid_coords, geometry_df, velocity_df, params, wave_mode,
                                                    strict_nan_check)

    # Get detectable minimum magnitudes
    Mw_min_grid = mag_detectable(Mw_min_stations=Mw_min_stations,
                                 min_stations_p=params.min_stations_p,
                                 min_stations_s=params.min_stations_s,
                                 wave_mode=wave_mode,
                                 detection_phases=detection_phases,
                                 geometry_df=geometry_df,
                                 gd_mode=gd_mode)

    # Check for NaNs
    if strict_nan_check:
        if np.any(np.isnan(Mw_min_grid)):
            current_function = inspect.currentframe().f_code.co_name
            raise RuntimeError(f"Error in function {current_function}: NaN values detected while computing the magnitude sensitivity")

    return Mw_min_grid
