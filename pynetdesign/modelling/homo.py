from typing import Union, Optional
from pynetdesign.modelling.classes import *
from pynetdesign.modelling.utils import *
from pynetdesign.modelling.io import *

import numpy as np
import pandas as pd
import inspect

def mag_sensitivity_grid(grid_coords: np.ndarray,
                         velocity_df: pd.DataFrame,
                         geometry_df: pd.DataFrame = None,
                         station_coords: np.ndarray = None,
                         min_amps_p: np.ndarray = None,
                         min_amps_s: np.ndarray = None,
                         min_stations_p: int = None,
                         min_stations_s: int = None,
                         rad_pattern_p: float = None,
                         rad_pattern_s: float = None,
                         rad_patterns: dict = None,
                         f_p: float = None,
                         f_s: float = None,
                         f_p_corner: float = None,
                         f_s_corner: float = None,
                         wave_mode: str = 'PS',
                         fs_mode: str = 'auto',
                         fs_level: float = None,
                         fs_deviation: float = None,
                         use_station_directionality: bool = False,
                         return_stations: bool = False,
                         strict_nan_check: bool = False,
                         amps_type: str = None,
                         stress_drop: float = None,
                         detection_phases: str = None,
                         fs_factor: str = 'constant'):

    r"""
    Computes magnitude sensitivity - the minimum moment magnitude (Mw) of a microseismic event
    which will theoretically produce particle velocity amplitudes (of P and/or S waves)
    on stations necessary for event detection assuming 3D elastic homogeneous medium with attenuation.
    It takes into account minimum number of stations on which the event should be detected.
    By request it is possible to output only minimum moment magnitude for each station.

    The minimum amplitude of a DAS channel is also divided by its gauge response
    (:func:`~pynetdesign.modelling.utils.das_record_response`), which needs the gauge
    length of ``geometry_df``. With ``station_coords``, the gauge response is 1.

    A receiver closer than 1e-6 m to a grid point counts as a receiver at the event: it
    records nothing and gets no magnitude there (NaN), or raises a ValueError with
    ``strict_nan_check``.

    Parameters
    ----------
    grid_coords : :obj:`numpy.ndarray`
        Array of grid coordinates [[xs1, ys1, zs1], [xs2, ys2, zs2], ...]
    velocity_df : :obj:`pandas.DataFrame`
        Velocity model DataFrame
    geometry_df : :obj:`pandas.DataFrame`, optional
        Geometry DataFrame of a single geometry, use if station_coords is None.
        For a combined geometry, use :func:`~pynetdesign.modelling.core.get_mag_sensitivity`,
        which computes each geometry on its own.
    station_coords : :obj:`numpy.ndarray`, optional
        Array of station coordinates [[xr1, yr1, zr1], [xr2, yr2, zr2], ...], use if geometry_df is None
    min_amps_p : :obj:`numpy.ndarray`, optional
        Minimal measurable displacement amplitudes of on stations [a1, a2, ...] for P waves
    min_amps_s : :obj:`numpy.ndarray`, optional
        Minimal measurable displacement amplitudes on stations [a1, a2, ...] for S waves
    min_stations_p : :obj:`int`, optional, default: None (3)
        Minimum number of stations on which event must be detected with P waves.
        The own number of ``geometry_df``, if it has one
        (:func:`~pynetdesign.modelling.io.set_parameters_geometry`), replaces it
    min_stations_s : :obj:`int`, optional, default: None (3)
        Minimum number of stations on which event must be detected with S waves.
        The own number of ``geometry_df``, if it has one, replaces it
    rad_pattern_p : :obj:`float`, optional
        Override of the radiation pattern factor for P waves.
        If ``None``, the root-mean-square value :math:`\sqrt{4/15} \approx 0.52` is used.
    rad_pattern_s : :obj:`float`, optional
        Override of the radiation pattern factor applied to both S phases.
        If ``None``, the root-mean-square values :math:`\sqrt{7/30} \approx 0.48` for SV
        and :math:`\sqrt{1/6} \approx 0.41` for SH are used. Pass 0.63 to reproduce
        results computed with the combined S-wave value.
    rad_patterns : :obj:`dict`, optional
        Per-phase overrides of the radiation pattern factor, e.g. ``{'SV': 0.63}``.
        Takes precedence over ``rad_pattern_p`` and ``rad_pattern_s``.
    f_p : :obj:`float`, optional
        Frequency of the P wave (Hz)
    f_s : :obj:`float`, optional
        Frequency of the S wave (Hz)
    f_p_corner : :obj:`float`, optional
        Corner frequency of the P wave (Hz), 100 Hz if None and ``stress_drop`` is None
    f_s_corner : :obj:`float`, optional
        Corner frequency of the S wave (Hz), 100 Hz if None and ``stress_drop`` is None
    wave_mode: :obj:`str`, optional, default: 'PS'
        Wave mode to use, can be 'P', 'SV', 'SH', 'S' or 'PS'
    fs_mode : :obj:`str`, optional, default: 'auto'
        Free surface correction mode, can be 'auto', 'on' or 'off'.
        The correction accounts for the amplification of amplitudes recorded at the
        daily surface due to the free surface boundary condition, and is applied per
        station so that geometries mixing surface and downhole receivers are handled
        correctly. See :func:`~pynetdesign.modelling.utils.compute_free_surface_coefficients`.
    fs_level : :obj:`float`, optional, default: None (0.0)
        Level of the free surface in metres above the reference level.
        Grid points above it get no magnitude (NaN).
    fs_deviation : :obj:`float`, optional, default: None (1.0)
        Permitted deviation from the free surface level in metres. A DAS channel
        must stay within it over its whole gauge length.
    use_station_directionality : :obj:`bool`, optional, default: False
        Force projection of the arriving polarization onto the local tangent defined by
        the adjacent stations. Projection is applied automatically for DAS geometries
        and for stations recording a single vertical component, so this is only needed
        to force tangent projection for a station geometry.
    return_stations : :obj:`bool`, optional, default: False
        Return magnitude sensitivity for each station, don't take into account detectability
    strict_nan_check: :obj:`bool`, optional, default: False
        flag to check if NaN values appear in the result. With return_stations = True, NaN
        is not checked, because a station that cannot record a phase has no magnitude for it;
        see :func:`~pynetdesign.modelling.core.get_mag_sensitivity_local`
    amps_type : :obj:`str`, optional, default: None
        Type of amplitudes, can be 'displacement', 'velocity', 'acceleration', 'strain rate', 'strain'.
    stress_drop : :obj:`float`, optional, default: None
        Stress drop of the source (Pa). If given, the corner frequencies follow the
        magnitude of the event with the source model of Madariaga (1976), in place of
        ``f_p_corner`` and ``f_s_corner``, which must then be None, as must ``f_p``
        and ``f_s``. The source spectrum at the representative frequency is then that
        of the omega-squared model, and the minimum moment magnitude of each station
        is that of the event whose own corner frequency gives it the detection
        amplitude; see :func:`~pynetdesign.modelling.utils.solve_threshold_moment`
        and Section :ref:`corner_frequency` of the methodology. If None, the corner
        frequencies are fixed.
    detection_phases : :obj:`str`, optional, default: None (the phases of ``wave_mode``)
        Phases that decide the detection, can be 'P', 'S', 'P and S' or 'P or S'.
        With 'P or S', the event must be detected with at least one of the phases;
        see :func:`~pynetdesign.modelling.utils.normalize_detection_phases` and Section
        :ref:`network_detectability` of the methodology. Not used if return_stations = True.
    fs_factor : :obj:`str`, optional, default: 'constant'
        Free-surface factor, can be 'constant' or 'plane_wave'. With 'constant', a
        receiver at the free surface records twice the incident wave. With
        'plane_wave', every receiver gets the factor of a plane wave with the pulse of
        the event, for its depth and the angle of incidence, and ``fs_deviation`` is not
        used; see Section :ref:`free_surface_boundary_condition` of the methodology.
        This option is experimental and may change in a later release.

    Returns
    -------
    Mw_min_grid : :obj:`numpy.ndarray`
        Array of computed detectable minimum moment magnitudes on the grid, if return_stations = False
    Mw_min_stations : :obj:`numpy.ndarray`
        Array of computed minimum moment magnitudes for individual stations, if return_stations = True
        Mw_min_stations is of shape (2, npairs) where npairs is a number of of source-grid pairs
        determined from station_coords and grid_coords. First dimension corresponds to P and S waves.

    Raises
    ------
    ValueError :
        if both station_coords and geometry_df are not None or None
    ValueError :
        if geometry_df is a combined geometry
    ValueError :
        if there is inconsistency in P/S wave parameters
    ValueError :
        if number of minimal measurable amplitudes do not match number of stations
    ValueError :
        if density, wave velocity or attenuation factor is not positive
    ValueError :
        if radiation pattern factor for P or S wave is less or equal to 0 or higher than 1
    ValueError :
        if number of minimal measurable amplitudes does not match number of stations
    ValueError :
        if stress_drop is not a finite positive number, or if it is given together with
        corner frequencies or frequencies of the phases
    ValueError :
        if detection_phases is not valid or needs a phase that wave_mode does not compute
    RuntimeError :
        if strict_nan_check is True and a grid point has no magnitude (NaN)

    Notes
    -----
    This is a refactored vectorized version of the code
    """

    if (station_coords is not None and geometry_df is not None) or (station_coords is None and geometry_df is None):
        raise ValueError("You must provide either `station_coords` or `geometry_df`, but not both.")

    # A combined geometry has no amplitude type and no gauge length of its own
    if geometry_df is not None and is_combined_geometry(geometry_df):
        raise ValueError("mag_sensitivity_grid takes a single geometry. For a combined geometry, use "
                         "get_mag_sensitivity, which computes each geometry on its own.")

    # Get station coordinates from geometry
    if station_coords is None:
        station_coords = geometry_df[['X', 'Y', 'Z']].to_numpy()

    # Get the free surface information from geometry, if provided
    if geometry_df is not None and 'Surface' in geometry_df.columns:
        station_coords_on_surface = geometry_df['Surface'].to_numpy()
    else:
        station_coords_on_surface = None

    # Handle the case if station_coords has only one point (3 elements)
    if station_coords.ndim == 1 and station_coords.size == 3:
        station_coords = station_coords[np.newaxis, :]  # reshape to (1, 3)

    # Handle the case if grid_coords has only one point (3 elements)
    if grid_coords.ndim == 1 and grid_coords.size == 3:
        grid_coords = grid_coords[np.newaxis, :]  # reshape to (1, 3)

    # Check if amplitudes type is provided
    if geometry_df is None:
        if amps_type is None:
            raise ValueError("You must provide amplitude type if geometry is not provided")
    else:
        amps_type = geometry_df.attrs.get('noise_type')

    # Check velocity model
    if len(velocity_df) != 1:
        raise ValueError("Velocity model is not homogeneous!")

    # Expand the wave mode into the phases that have to be evaluated
    wave_mode = normalize_wave_mode(wave_mode)
    phases = wave_mode_phases(wave_mode)
    s_phases = wave_mode_s_phases(wave_mode)

    # With a stress drop, the corner frequencies follow the magnitude of the event
    check_stress_drop(stress_drop, f_p_corner=f_p_corner, f_s_corner=f_s_corner, f_p=f_p, f_s=f_s)

    # Check the free surface parameters
    if fs_level is None:
        fs_level = 0.0
    if fs_deviation is None:
        fs_deviation = 1.0
    elif fs_deviation < 0:
        raise ValueError("Free surface level deviation must be non-negative")
    if fs_mode not in ('auto', 'on', 'off'):
        raise ValueError("Free surface mode must be 'auto', 'on' or 'off'")
    fs_factor = normalize_fs_factor(fs_factor)

    # Retrieve medium parameters
    density = velocity_df.at[0,'Rho']
    v_p = velocity_df.at[0,'Vp']
    Q_p = velocity_df.at[0,'Qp']
    v_s = velocity_df.at[0,'Vp']/velocity_df.at[0,'VpVsRatio']
    Q_s = velocity_df.at[0,'Qs']

    # Validate parameters
    validate_parameters(density=density,
                        v_p=v_p,                        
                        v_s=v_s,
                        Q_s=Q_s,
                        Q_p=Q_p,
                        min_amps_p=min_amps_p,
                        min_amps_s=min_amps_s,
                        wave_mode=wave_mode,
                        station_coords=station_coords)

    # Check the minimum number of stations and the phases required for detection. A
    # geometry with its own numbers of stations uses them
    if not return_stations:
        if geometry_df is not None:
            min_stations_p = geometry_df.attrs.get('min_stations_p', min_stations_p)
            min_stations_s = geometry_df.attrs.get('min_stations_s', min_stations_s)
        detection_phases = normalize_detection_phases(detection_phases, wave_mode)
        check_min_stations(min_stations_p=min_stations_p,
                           min_stations_s=min_stations_s,
                           n_stations=len(station_coords),
                           wave_mode=detection_wave_mode(detection_phases, wave_mode))

    # Precompute distances between all grid points and all stations
    # Shape: (n_grid_points, n_stations)
    distances = np.linalg.norm(grid_coords[:, np.newaxis] - station_coords, axis=2)
    # A receiver at the event records nothing, also if the coordinates differ by rounding
    distances[distances < 1e-6] = 0.0
    if strict_nan_check:
        if np.any(distances == 0):
            raise ValueError("Zero distance: source and receiver must have different coordinates")

    # Free surface correction coefficients of each phase, applied per station. The
    # plane-wave factor also depends on the corner frequency
    fs_coef = compute_free_surface_coefficients(station_coords=station_coords,
                                                grid_coords=grid_coords,
                                                station_coords_on_surface=station_coords_on_surface,
                                                fs_mode=fs_mode,
                                                fs_level=fs_level,
                                                fs_deviation=fs_deviation,
                                                geometry_df=geometry_df,
                                                fs_factor=fs_factor,
                                                phases=phases,
                                                v_p=v_p,
                                                v_s=v_s,
                                                t_star={phase: distances / (v_p * Q_p if phase == 'P' else v_s * Q_s)
                                                        for phase in phases},
                                                amps_type=amps_type,
                                                return_function=True)

    # Gauge length of every DAS channel, NaN for the stations
    gauge_lengths = das_gauge_lengths(geometry_df, len(station_coords))
    das_channels = bool(np.isfinite(gauge_lengths).any())

    # Calculate receiver projection coefficients if needed, and the angles between
    # the rays and the fibers of the DAS channels for their gauge response.
    # Projection applies automatically to DAS geometries and to single-component stations.
    geometry_projection_required = geometry_requires_receiver_projection(geometry_df)
    fiber_cosines = None
    if use_station_directionality or geometry_projection_required or das_channels:
        directionality = get_phase_station_directionality(station_coords=station_coords,
                                                          grid_coords=grid_coords,
                                                          phases=phases,
                                                          geometry_df=geometry_df,
                                                          force_tangent=use_station_directionality and not geometry_projection_required,
                                                          return_fiber_cosines=das_channels)
        if das_channels:
            directionality, fiber_cosines = directionality
    else:
        # If not using projection, use ones (no effect on calculations)
        directionality = {phase: np.ones_like(distances) for phase in phases}

    # Helper function to calculate Mw_min for a given phase
    def calculate_Mw_min(f, fcorner, v, Q, phase, min_amps):
        def moment_at_corner(fcorner):
            return calculate_M0(density=density,
                                v=v,
                                Q=Q,
                                rad_pattern=resolve_radiation_pattern(phase,
                                                                      rad_pattern_p=rad_pattern_p,
                                                                      rad_pattern_s=rad_pattern_s,
                                                                      rad_patterns=rad_patterns),
                                r=distances,
                                amps = min_amps * directionality[phase] / fs_coef(phase, fcorner),
                                f=f,
                                fcorner=fcorner,
                                amps_type=amps_type,
                                gauge_length=gauge_lengths if das_channels else None,
                                apparent_slowness=fiber_cosines / v if das_channels else None,
                                omega_squared=stress_drop is not None)
        if stress_drop is None:
            return calculate_Mw(moment_at_corner(fcorner))
        # The corner frequency of the event at the threshold follows the threshold itself
        return calculate_Mw(solve_threshold_moment(
            moment_at_corner, lambda m0: calculate_corner_frequency(m0, v_s, stress_drop, phase),
            guard=fs_factor == 'plane_wave' and fs_mode != 'off', strict=strict_nan_check))

    # Preallocate array for Mw_min calculations
    # Shape: (2, n_grid_points, n_stations) where index 0 is for P waves, 1 for S waves
    Mw_min_stations = np.full((2, *distances.shape), np.nan)

    # Calculate Mw_min for P waves if applicable
    if wave_mode_has_p(wave_mode):
        Mw_min_stations[0] = calculate_Mw_min(f=f_p,
                                              fcorner=f_p_corner,
                                              v=v_p,
                                              Q=Q_p,
                                              phase='P',
                                              min_amps=min_amps_p)

    # Calculate Mw_min for S waves if applicable. For the composite S mode the
    # more detectable of the SV and SH branches is kept, i.e. the smaller magnitude.
    if s_phases:
        mw_s = [calculate_Mw_min(f=f_s,
                                 fcorner=f_s_corner,
                                 v=v_s,
                                 Q=Q_s,
                                 phase=phase,
                                 min_amps=min_amps_s)
                for phase in s_phases]
        Mw_min_stations[1] = mw_s[0] if len(mw_s) == 1 else np.fmin(mw_s[0], mw_s[1])

    # No event can occur above the free surface, so the grid points there get no magnitude
    Mw_min_stations[:, grid_coords[:, 2] < -fs_level, :] = np.nan

    # Return depending on the request
    if return_stations:
        return Mw_min_stations
    else:
        Mw_min_grid = mag_detectable(Mw_min_stations=Mw_min_stations,
                                     min_stations_p=min_stations_p,
                                     min_stations_s=min_stations_s,
                                     wave_mode=wave_mode,
                                     detection_phases=detection_phases)
        # Check for NaNs
        if strict_nan_check:
            if np.any(np.isnan(Mw_min_grid)):
                current_function = inspect.currentframe().f_code.co_name
                raise RuntimeError(f"Error in function {current_function}: NaN values detected while computing the magnitude sensitivity")

        return Mw_min_grid

def calculate_fpeak(v: float,
                    Q: float,
                    r: float,
                    fcorner: float=None):
    r"""
    Calculates the peak frequency :math:`f_{peak}` for particle velocity
    in a homogeneous medium
    given the wave velocity :math:`v`,
    the attenuation factor :math:`Q`,
    and the distance from a source :math:`r` using:

    .. math::
        f_{peak} = \frac{vQ}{\pi r}.

    The peak frequency estimate is only valid for frequencies below the corner frequency :cite:p:`EisnerGeiEtAl2013`.

    Parameters
    ----------
    v : :obj:`float`
        wave velocity
    Q : :obj:`float`
        attenuation factor
    r : :obj:`float`
        distance from the source
    fcorner : :obj:`float`, optional, default: ``None``
        Corner frequency that limits the peak frequency.
        If ``None``, defaults to 100 Hz.

    References
    ----------
    Eisner, L., Gei, D., Hallo, M., Opršal, I., & Ali, M. Y. (2013).
    The peak frequency of direct waves for microseismic events.
    Geophysics, 78(6), A45–A49.
    https://doi.org/10.1190/geo2013-0197.1

    Returns
    -------
    fpeak : :obj:`float`
        Peak frequency for particle velocity
    """
    # Compute the peak frequency for particle velocity
    fpeak = v*Q/(np.pi*r)

    # Default corner frequency
    if fcorner is None:
        fcorner = 100

    # Limit to corner frequency
    fpeak = np.minimum(fpeak,fcorner)

    return fpeak

def calculate_M0(density: float,
                 v: float,
                 Q: float,
                 rad_pattern: float,
                 r: Optional[Union[float, np.ndarray]],
                 amps: Optional[Union[float, np.ndarray]],
                 f: float = None,
                 fcorner: float = None,
                 amps_type: str='displacement',
                 gauge_length: Optional[np.ndarray] = None,
                 apparent_slowness: Optional[np.ndarray] = None,
                 omega_squared: bool = False):
    r"""
    Calculates the seismic moment :math:`M_0` in a homogeneous medium given the density :math:`\rho`, wave velocity :math:`v`, distance from the source :math:`r` and the displacement amplitude spectrum :math:`\left|U(f)\right|` using:

    .. math::
        M_0 = \frac{4 \pi \rho v^3 r}{\left|R\right|}\,\left|U(f)\right|\,e^{\pi f t^*},

    where :math:`R` is the provided radiation pattern factor and the exponential term corrects
    for the intrinsic attenuation accumulated along the ray path. For a DAS channel, the
    seismic moment is also divided by its gauge response :math:`G` (see ``gauge_length``).
    With ``omega_squared``, it is also multiplied by :math:`1 + (f/f_c)^2`, the inverse of the
    source spectrum of the omega-squared model at :math:`f` relative to its plateau.

    The amplitudes passed in ``amps`` are the displacement amplitude spectrum
    :math:`\left|U(f)\right|`. Amplitudes of another type are converted to it with the
    coefficients of :func:`~pynetdesign.modelling.utils.get_scaling_displacement`, which
    follow from :math:`\left|V(f)\right| = 2 \pi f \left|U(f)\right|`.

    The term :math:`t^*` is the integral along the ray path of the inverse value of attenuation factor :math:`Q` multiplied by the inverse of the wave velocity :math:`v`:

    .. math::
        t^* = \int_R \frac{dr}{v(r) Q(r)},

    which in a homogenous medium reads as

    .. math::
        t^* = \frac{r}{vQ}.

    Frequency :math:`f` is the representative frequency of the wave.
    If it is not provided, it defaults to the peak frequency computed from the model,
    and limited by the corner frequency.

    Parameters
    ----------
    density : :obj:`float`
        Density (kg/m^3)
    v : :obj:`float`
        Wave velocity (m/s)
    Q : :obj:`float`
        Attenuation factor
    rad_pattern : :obj:`float`
        Radiation pattern factor
    r : :obj:`float` or :obj:`numpy.ndarray`
        Distance(s) from the source (m)
    amps : :obj:`float` or :obj:`numpy.ndarray`
        Displacement amplitude spectrum :math:`\left|U(f)\right|`, single value or array of
        amplitudes, one for each ray.
        If ``r`` is a single float, ``amps`` must be a single float
        If ``r`` is an array, ``amps`` must be an array of the same shape.
    f : :obj:`float`, optional, default: ``None``
        Frequency. If ``None``, peak frequency is computed from the model
    fcorner : :obj:`float` or :obj:`numpy.ndarray`, optional, default: ``None``
        Corner frequency, limit for peak frequency. An array must broadcast to the
        shape of ``r``.
    amps_type : :obj:`str`, optional, default: ``displacement``
        Type of amplitudes in ``amps``, can be 'displacement', 'velocity', 'acceleration', 'strain rate', 'strain'.
        Used for scaling of amplitudes in case ``f`` is ``None``.
    gauge_length : :obj:`numpy.ndarray`, optional, default: ``None``
        Gauge length of every receiver (m), NaN for a station
        (:func:`~pynetdesign.modelling.utils.das_gauge_lengths`). With
        ``apparent_slowness``, the seismic moment of a DAS channel is divided by its
        gauge response :math:`G` for the pulse of the event with the corner frequency
        ``fcorner``, also when ``f`` is given
        (:func:`~pynetdesign.modelling.utils.das_record_response`, Section
        :ref:`das_strain_response` of the methodology). :math:`G` compares records of
        the displacement for ``amps_type='strain'`` and records of the particle
        velocity otherwise. If ``None``, :math:`G = 1` for every receiver.
    apparent_slowness : :obj:`numpy.ndarray`, optional, default: ``None``
        Apparent slowness along the fiber, :math:`|\mathbf n\cdot\boldsymbol\tau|/v`
        (s/m), of the shape of ``r``. Required with ``gauge_length``.
    omega_squared : :obj:`bool`, optional, default: ``False``
        Take the source spectrum of the omega-squared model at the representative
        frequency :math:`f`, :math:`1/(1 + (f/f_c)^2)` of its plateau, so that
        :math:`M_0` is :math:`1 + (f/f_c)^2` times larger, as with a corner frequency
        from the magnitude of the event (Section :ref:`corner_frequency` of the
        methodology). If ``False``, the source spectrum is flat.

    Returns
    -------
    M0 : :obj:`float` or array_like
        Seismic moment (N m)
    """
    # Check validity of 'r' and 'amps'
    if amps is None:
        raise ValueError("Missing amplitude values: 'amps' cannot be None.")

    if r is None:
        raise ValueError("Missing distances: 'r' cannot be None.")

    # Check shape and type consistency between 'r' and 'amps'
    r_is_array = isinstance(r, np.ndarray)
    amps_is_array = isinstance(amps, np.ndarray)

    if r_is_array and not amps_is_array:
        raise ValueError("If 'r' is an array, 'amps' must also be an array.")
    if not r_is_array and amps_is_array:
        raise ValueError("If 'r' is a float, 'amps' must also be a float.")
    if r_is_array and amps_is_array:
        if r.shape != amps.shape:
            raise ValueError("If 'r' is an array, 'amps' must have the same shape as 'r'.")

    # Default corner frequency
    if fcorner is None:
        fcorner = 100

    # Compute t*
    t_star = r / (v * Q)

    # Get peak frequency and amplitude scaling
    if f is None:
        # Get fpeak. A grid point that coincides with a receiver gives r = 0, hence
        # t* = 0 and an infinite peak frequency, which the clamp below turns into the
        # corner frequency. That is the intended answer, so the division is allowed to
        # reach infinity quietly rather than warning about it. Coincidence is easy to
        # hit with a dense DAS cable, where every channel sits on a grid line.
        with np.errstate(divide='ignore'):
            fpeak = 1/(np.pi*t_star)
        # Limit to corner frequency
        fpeak = np.minimum(fpeak,fcorner)
        # Final scaling coefficient(s)
        scaling = get_scaling_displacement(amps_type=amps_type,f=fpeak)
    else:
        fpeak = f
        scaling = 1.0

    # Precompute constants
    pif = np.pi * fpeak
    constant = 4 * np.pi * density * v**3 / rad_pattern

    # Compute exp(pi * f * t*)
    exp_term = np.exp(pif * t_star)

    # Compute seismic moment: M0 = (4 pi rho v^3 r / |R|) * |U(f)| * exp(pi f t*)
    M0 = constant * r * scaling * amps * exp_term

    # A DAS channel records the difference of the motion along the fiber between
    # the two ends of its gauge: divide by its gauge response
    if gauge_length is not None:
        record = 'displacement' if amps_type == 'strain' else 'velocity'
        M0 = M0 / das_record_response(fcorner, t_star, gauge_length, apparent_slowness, record=record)

    # Source spectrum of the omega-squared model at the representative frequency,
    # relative to its plateau
    if omega_squared:
        M0 = M0 * (1 + (fpeak / fcorner)**2)

    return M0

def validate_parameters(density, v_p, v_s, Q_p, Q_s, min_amps_p, min_amps_s, wave_mode, station_coords):
    r"""
    Validates the input parameters.

    Parameters
    ----------
    density : :obj:`float`
        Density of the medium
    v_p : :obj:`float`
        P wave velocity
    v_s : :obj:`float`  
        S wave velocity
    Q_p : :obj:`float`
        P wave attenuation factor
    Q_s : :obj:`float`
        S wave attenuation factor
    min_amps_p : :obj:`numpy.ndarray`
        Minimal measurable displacement amplitudes of on stations [a1, a2, ...] for P waves
    min_amps_s : :obj:`numpy.ndarray`
        Minimal measurable displacement amplitudes on stations [a1, a2, ...] for S waves
    wave_mode: :obj:`str`
        Wave mode to use, can be 'P', 'SV', 'SH', 'S' or 'PS'    
    station_coords : :obj:`numpy.ndarray`
        Array of station coordinates [[xr1, yr1, zr1], [xr2, yr2, zr2], ...]    

    Raises
    ------
    ValueError :
        if density, wave velocity or attenuation factor is not positive
    ValueError :
        if number of minimal measurable amplitudes does not match number of stations
    ValueError :
        if there is inconsistency in P/S wave parameters
    
    """
    # Check density
    if density <= 0:
        raise ValueError("Density must be positive.")
    if v_p is None and v_s is None:
        raise ValueError("Both P wave and S wave velocities can not be None.")
    if Q_p is None and Q_s is None:
        raise ValueError("Both P wave and S wave attenuation factors can not be None.")

    # Validate P wave parameters if applicable
    if wave_mode_has_p(wave_mode):
        if any(x <= 0 for x in (v_p, Q_p)):
            raise ValueError("P wave parameters must be positive.")
        if min_amps_p is None:
            raise ValueError("Invalid minimal measurable amplitudes for P waves.")
        if np.isscalar(min_amps_p):
            if len(station_coords)!=1:
                raise ValueError("Invalid minimal measurable amplitudes for P waves.")
        elif len(min_amps_p) != len(station_coords):
            raise ValueError("Invalid minimal measurable amplitudes for P waves.")

    # Validate S wave parameters if applicable
    if wave_mode_has_s(wave_mode):
        if any(x <= 0 for x in (v_s, Q_s)):
            raise ValueError("S wave parameters must be positive.")
        if min_amps_s is None:
            raise ValueError("Invalid minimal measurable amplitudes for S waves.")
        if np.isscalar(min_amps_s):
            if len(station_coords)!=1:
                raise ValueError("Invalid minimal measurable amplitudes for S waves.")
        elif len(min_amps_s) != len(station_coords):
            raise ValueError("Invalid minimal measurable amplitudes for S waves.")
