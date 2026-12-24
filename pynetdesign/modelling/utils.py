import numpy as np
import pandas as pd
import inspect
from fractions import Fraction
from functools import lru_cache
from math import gcd
from numbers import Number, Real
from pathlib import Path
from typing import Callable, Union, Optional
import warnings

from pynetdesign.modelling.io import (is_combined_geometry, get_geometry_names, recover_geometry,
                                      get_station_indices_from_combined_geometry)

VALID_WAVE_MODES = ("P", "SV", "SH", "S", "PS")
S_WAVE_PHASES = ("SV", "SH")
VALID_DETECTION_PHASES = ("P", "S", "P and S", "P or S")
VALID_GD_MODES = ("single", "any", "all")
VALID_FS_FACTORS = ("constant", "plane_wave")

# Root-mean-square radiation-pattern magnitudes of a double-couple source over all
# orientations of the fault, the averages of an unknown source mechanism. Note that the
# frequently quoted value sqrt(2/5) ~ 0.63 is the combined S-wave magnitude, since
# <R_SV^2> + <R_SH^2> = 2/5, and therefore does not apply to SV or SH individually.
RAD_PATTERN_P_DEFAULT = float(np.sqrt(4.0 / 15.0))    # approx 0.516
RAD_PATTERN_SV_DEFAULT = float(np.sqrt(1.0 / 5.0))    # approx 0.447
RAD_PATTERN_SH_DEFAULT = float(np.sqrt(1.0 / 5.0))    # approx 0.447

# Rakes (degrees) of a fault that source_mechanism also accepts by their names, and the
# names of the numbers of a source mechanism: the angles of a fault, or the components of
# a moment tensor in the axes north, east and down, or up (r), south (t) and east (p), see
# source_moment_tensor
RAKES = {"normal": -90.0, "reverse": 90.0, "left-lateral": 0.0, "right-lateral": 180.0}
_FAULT_ANGLES = ("strike", "dip", "rake")
_TENSOR_NORTH_EAST_DOWN = ("Mnn", "Mee", "Mdd", "Mne", "Mnd", "Med")
_TENSOR_UP_SOUTH_EAST = ("Mrr", "Mtt", "Mpp", "Mrt", "Mrp", "Mtp")

# Grid of the table of the gauge response of a DAS channel, x = f_c t* and
# y = L_g s / t*, and the file of the table, see das_record_response. The file also
# has the peaks of the pulse, see pulse_peak
DAS_RECORD_X = np.geomspace(1e-4, 30.0, 113)
DAS_RECORD_Y = np.geomspace(1e-3, 30.0, 91)
DAS_RECORD_TABLE_FILE = Path(__file__).with_name("das_record_table.npz")

# Record of each type of data, as the number of time derivatives of the displacement,
# see pulse_peak
RECORD_DERIVATIVES = {"displacement": 0, "strain": 0, "velocity": 1, "strain rate": 1, "acceleration": 2}

# Constants k of the corner frequency f_c = k beta / r_0 of the source model of
# Madariaga (1976), for the P and the S wave, see calculate_corner_frequency
MADARIAGA_CORNER_CONSTANTS = {"P": 0.32, "S": 0.21}

# Plane-wave free-surface factor, see free_surface_pulse_factors: the records of the
# receivers, and the frequency (Hz) at which the velocities of the model hold
FS_RECORDS = ("displacement", "velocity", "acceleration")
FS_REFERENCE_FREQUENCY = 50.0
# Means of SV over the angles of incidence, see compute_free_surface_coefficients: the
# largest half-width (degrees) and the number of angles
FS_SV_MEAN_LIMIT = 20.0
FS_SV_MEAN_NODES = 8


def normalize_wave_mode(wave_mode: str) -> str:
    r"""
    Return the canonical form of a wave mode.

    ``'S'`` is a composite mode representing the better recorded of the two
    isotropic S polarizations, SV and SH.

    Parameters
    ----------
    wave_mode : :obj:`str`
        Wave mode, one of ``'P'``, ``'SV'``, ``'SH'``, ``'S'`` or ``'PS'``,
        in any letter case and with surrounding whitespace ignored.

    Returns
    -------
    mode : :obj:`str`
        Canonical upper-case wave mode.

    Raises
    ------
    ValueError
        If ``wave_mode`` is not one of the supported modes.
    """
    mode = str(wave_mode).strip().upper()
    if mode not in VALID_WAVE_MODES:
        raise ValueError(
            f"Invalid wave_mode '{wave_mode}'. Must be one of {VALID_WAVE_MODES}."
        )
    return mode


def wave_mode_phases(wave_mode: str) -> tuple:
    r"""
    Expand a wave mode into the physical phases that must be evaluated.

    Parameters
    ----------
    wave_mode : :obj:`str`
        Wave mode, see :func:`normalize_wave_mode`.

    Returns
    -------
    phases : :obj:`tuple` of :obj:`str`
        Phases to evaluate, drawn from ``'P'``, ``'SV'`` and ``'SH'``.
    """
    mode = normalize_wave_mode(wave_mode)
    if mode == "P":
        return ("P",)
    if mode in S_WAVE_PHASES:
        return (mode,)
    if mode == "S":
        return S_WAVE_PHASES
    return ("P", *S_WAVE_PHASES)


def wave_mode_has_p(wave_mode: str) -> bool:
    r"""Return whether ``wave_mode`` includes the P branch."""
    return "P" in wave_mode_phases(wave_mode)


def wave_mode_s_phases(wave_mode: str) -> tuple:
    r"""Return the S-family phases included in ``wave_mode``."""
    return tuple(phase for phase in wave_mode_phases(wave_mode) if phase in S_WAVE_PHASES)


def wave_mode_has_s(wave_mode: str) -> bool:
    r"""Return whether ``wave_mode`` includes any S-family branch."""
    return bool(wave_mode_s_phases(wave_mode))


def normalize_detection_phases(detection_phases: str = None, wave_mode: str = "PS") -> str:
    r"""
    Return the canonical form of the phases that decide whether an event is detected.

    ``'P'`` or ``'S'`` require the detection of the event with this phase, ``'P and S'``
    with both phases and ``'P or S'`` with at least one of them; see Section
    :ref:`network_detectability` of the methodology.

    Parameters
    ----------
    detection_phases : :obj:`str`, optional, default: None
        Phases that decide the detection, one of ``'P'``, ``'S'``, ``'P and S'``
        (also ``'PS'``) or ``'P or S'``, in any letter case and with any whitespace
        between the words. If ``None``, the phases of ``wave_mode``: ``'P'``, ``'S'``
        (also for ``'SV'`` and ``'SH'``) or ``'P and S'`` (for ``'PS'``).
    wave_mode : :obj:`str`, optional, default: ``'PS'``
        Wave mode of the run, see :func:`normalize_wave_mode`.

    Returns
    -------
    detection_phases : :obj:`str`
        Canonical phases that decide the detection, one of ``'P'``, ``'S'``,
        ``'P and S'`` or ``'P or S'``.

    Raises
    ------
    ValueError
        If ``detection_phases`` is not one of the supported choices, or if it needs a
        phase that ``wave_mode`` does not compute.
    """
    has_p, has_s = wave_mode_has_p(wave_mode), wave_mode_has_s(wave_mode)
    if detection_phases is None:
        return "P and S" if has_p and has_s else ("P" if has_p else "S")
    aliases = {"p": "P", "s": "S", "ps": "P and S", "p and s": "P and S", "p or s": "P or S"}
    mode = aliases.get(" ".join(str(detection_phases).split()).lower())
    if mode is None:
        raise ValueError(
            f"Invalid detection_phases '{detection_phases}'. Must be one of {VALID_DETECTION_PHASES}."
        )
    if (mode != "S" and not has_p) or (mode != "P" and not has_s):
        raise ValueError(
            f"detection_phases '{mode}' needs a phase that wave_mode '{wave_mode}' does not compute."
        )
    return mode


def normalize_gd_mode(gd_mode: str = None) -> str:
    r"""
    Return the canonical form of a geometry detection mode.

    The geometry detection mode sets which geometries of a combined geometry must detect
    an event. With ``'single'``, the receivers of all geometries form one network. With
    ``'any'``, at least one geometry must detect the event, and with ``'all'``, every
    geometry, each with its own numbers of receivers; see Section
    :ref:`network_detectability` of the methodology.

    Parameters
    ----------
    gd_mode : :obj:`str`, optional, default: None
        Geometry detection mode, one of ``'single'``, ``'any'`` or ``'all'``, in any
        letter case and with surrounding whitespace ignored. If ``None``, ``'single'``.

    Returns
    -------
    gd_mode : :obj:`str`
        Canonical geometry detection mode, one of ``'single'``, ``'any'`` or ``'all'``.

    Raises
    ------
    ValueError
        If ``gd_mode`` is not one of the supported modes.
    """
    if gd_mode is None:
        return "single"
    mode = str(gd_mode).strip().lower()
    if mode not in VALID_GD_MODES:
        raise ValueError(f"Invalid gd_mode '{gd_mode}'. Must be one of {VALID_GD_MODES}.")
    return mode


def normalize_fs_factor(fs_factor: str = None) -> str:
    r"""
    Return the canonical form of the free-surface factor.

    With ``'constant'``, a receiver at the free surface records twice the incident
    wave. With ``'plane_wave'``, every receiver gets the factor of a plane wave with the
    pulse of the event, at its depth; see Section
    :ref:`free_surface_boundary_condition` of the methodology.

    Parameters
    ----------
    fs_factor : :obj:`str`, optional, default: None
        Free-surface factor, ``'constant'`` or ``'plane_wave'``, in any letter case and
        with surrounding whitespace ignored. If ``None``, ``'constant'``.

    Returns
    -------
    fs_factor : :obj:`str`
        Canonical free-surface factor, ``'constant'`` or ``'plane_wave'``.

    Raises
    ------
    ValueError
        If ``fs_factor`` is not one of the supported factors.
    """
    if fs_factor is None:
        return "constant"
    factor = str(fs_factor).strip().lower()
    if factor not in VALID_FS_FACTORS:
        raise ValueError(f"Invalid fs_factor '{fs_factor}'. Must be one of {VALID_FS_FACTORS}.")
    return factor


def phase_radiation_pattern(phase: str) -> float:
    r"""
    Return the root-mean-square radiation-pattern magnitude of a phase for an unknown
    source mechanism.

    The values are averages of a double-couple source over all orientations of the fault
    (Section :ref:`derivation_radiation_pattern` of the methodology):

    .. math::
        R_P = \sqrt{4/15} \approx 0.516, \quad
        R_{SV} = R_{SH} = \sqrt{1/5} \approx 0.447.

    Parameters
    ----------
    phase : :obj:`str`
        Phase, one of ``'P'``, ``'SV'`` or ``'SH'``.

    Returns
    -------
    rad_pattern : :obj:`float`
        Radiation-pattern magnitude of the phase.

    Raises
    ------
    ValueError
        If ``phase`` is a composite mode rather than a single phase.

    Notes
    -----
    The value :math:`\sqrt{2/5} \approx 0.63` often quoted for S-waves is the
    magnitude of the *combined* S-wave amplitude, since
    :math:`\langle R_{SV}^2 \rangle + \langle R_{SH}^2 \rangle = 2/5`, and is
    therefore not applicable to SV or SH individually.
    """
    phase = normalize_wave_mode(phase)
    if phase == "P":
        return RAD_PATTERN_P_DEFAULT
    if phase == "SV":
        return RAD_PATTERN_SV_DEFAULT
    if phase == "SH":
        return RAD_PATTERN_SH_DEFAULT
    raise ValueError("Radiation pattern is only defined for P, SV, and SH.")


def resolve_radiation_pattern(phase: str,
                              rad_pattern_p: float = None,
                              rad_pattern_s: float = None,
                              rad_patterns: dict = None) -> float:
    r"""
    Resolve the radiation-pattern magnitude to use for a phase.

    Overrides take precedence over the root-mean-square defaults of
    :func:`phase_radiation_pattern`, which makes it possible to reproduce results
    published with other conventions, for instance the combined S-wave value
    :math:`R_S = 0.63`.

    Parameters
    ----------
    phase : :obj:`str`
        Phase, one of ``'P'``, ``'SV'`` or ``'SH'``.
    rad_pattern_p : :obj:`float`, optional
        Override for the P phase. If ``None``, the default is used.
    rad_pattern_s : :obj:`float`, optional
        Override applied to both S phases. If ``None``, the defaults are used.
    rad_patterns : :obj:`dict`, optional
        Per-phase overrides, e.g. ``{'SV': 0.63}``. Takes precedence over
        ``rad_pattern_p`` and ``rad_pattern_s``.

    Returns
    -------
    rad_pattern : :obj:`float`
        Radiation-pattern magnitude to use.

    Raises
    ------
    ValueError
        If a resolved value is not in the interval (0, 1].
    """
    phase = normalize_wave_mode(phase)
    value = None
    if rad_patterns:
        normalized = {normalize_wave_mode(key): val for key, val in rad_patterns.items()}
        value = normalized.get(phase)
    if value is None:
        if phase == 'P':
            value = rad_pattern_p
        else:
            value = rad_pattern_s
    if value is None:
        return phase_radiation_pattern(phase)
    value = float(value)
    if not 0 < value <= 1:
        raise ValueError(f"Invalid radiation pattern factor for {phase}: {value}.")
    return value


def source_moment_tensor(source_mechanism: Union[str, dict] = "unknown") -> Optional[np.ndarray]:
    r"""
    Moment tensor of a source mechanism, divided by its scalar moment.

    Parameters
    ----------
    source_mechanism : :obj:`str` or :obj:`dict`, optional, default: 'unknown'
        ``'unknown'`` or ``None`` for an unknown mechanism, or a dictionary with the numbers
        of a known one, in any order. Their names say what they are:

        - ``strike``, ``dip`` and ``rake``: angles of a fault in degrees, as in
          :cite:t:`AkiRichards2002` (Figure 4.13). The strike is measured clockwise from the
          north, so that the fault dips to the right of it. The rake is the angle in the
          fault from the strike to the slip of the upper side. It can also be a name:
          ``'normal'`` (-90), ``'reverse'`` (90), ``'left-lateral'`` (0) or
          ``'right-lateral'`` (180).
        - ``Mrr``, ``Mtt``, ``Mpp``, ``Mrt``, ``Mrp`` and ``Mtp``: components of a moment
          tensor in the axes up, south and east, as in the Global CMT catalogue.
        - ``Mnn``, ``Mee``, ``Mdd``, ``Mne``, ``Mnd`` and ``Med``: components of a moment
          tensor in the axes north, east and down.

        Only the ratios of the tensor components count, so their unit is free. The tensor need
        not be that of a fault: it can also be an explosion or an opening crack.

    Returns
    -------
    tensor : :obj:`numpy.ndarray` or None
        Moment tensor in the axes X (east), Y (north) and Z (down), of shape (3, 3), divided
        by its scalar moment :math:`M_0 = \sqrt{\sum_{ij} M_{ij}^2 / 2}`
        :cite:p:`SilverJordan1982`. None for an unknown mechanism.

    Raises
    ------
    ValueError
        If names are missing or unknown, a number is not finite, the dip is not from 0 to 90
        degrees, or all components of the tensor are zero.
    """
    if source_mechanism is None:
        return None
    if isinstance(source_mechanism, str) and source_mechanism.strip().lower() == "unknown":
        return None
    names = set(source_mechanism) if isinstance(source_mechanism, dict) else None
    if names not in (set(_FAULT_ANGLES), set(_TENSOR_NORTH_EAST_DOWN), set(_TENSOR_UP_SOUTH_EAST)):
        raise ValueError(
            f"Invalid source_mechanism {source_mechanism!r}. It must be 'unknown' or a dictionary with all the names "
            f"of one of these groups: {', '.join(_FAULT_ANGLES)} (angles of a fault in degrees); "
            f"{', '.join(_TENSOR_UP_SOUTH_EAST)} (moment tensor in the axes up, south and east); "
            f"{', '.join(_TENSOR_NORTH_EAST_DOWN)} (moment tensor in the axes north, east and down).")

    values = dict(source_mechanism)
    if isinstance(values.get("rake"), str):
        if values["rake"].strip().lower() not in RAKES:
            raise ValueError(f"Invalid rake {values['rake']!r} of source_mechanism. It must be an angle in degrees or "
                             f"one of {tuple(RAKES)}.")
        values["rake"] = RAKES[values["rake"].strip().lower()]
    for name, value in values.items():
        if not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(f"Invalid {name} {value!r} of source_mechanism. It must be a finite number.")

    if "strike" in values:
        if not 0 <= values["dip"] <= 90:
            raise ValueError(f"Invalid dip {values['dip']!r} of source_mechanism. It must be from 0 to 90 degrees.")
        # Unit vectors of the slip of the upper side and of the normal of the fault (Aki and
        # Richards, 2002, Eq. 4.88)
        strike, dip, rake = np.radians([values[name] for name in _FAULT_ANGLES])
        slip = np.array([np.cos(rake) * np.sin(strike) - np.cos(dip) * np.sin(rake) * np.cos(strike),
                         np.cos(rake) * np.cos(strike) + np.cos(dip) * np.sin(rake) * np.sin(strike),
                         -np.sin(dip) * np.sin(rake)])
        normal = np.array([np.sin(dip) * np.cos(strike), -np.sin(dip) * np.sin(strike), -np.cos(dip)])
        tensor = np.outer(slip, normal) + np.outer(normal, slip)
    else:
        if "Mrr" in values:
            # Axes up, south and east to north, east and down (Aki and Richards, 2002, Box 4.4)
            values = {"Mnn": values["Mtt"], "Mee": values["Mpp"], "Mdd": values["Mrr"],
                      "Mne": -values["Mtp"], "Mnd": values["Mrt"], "Med": -values["Mrp"]}
        tensor = np.array([[values["Mee"], values["Mne"], values["Med"]],
                           [values["Mne"], values["Mnn"], values["Mnd"]],
                           [values["Med"], values["Mnd"], values["Mdd"]]], dtype=float)
        if not tensor.any():
            raise ValueError("Invalid source_mechanism: all components of the moment tensor are zero.")
        tensor = tensor / np.abs(tensor).max()
    return tensor / np.sqrt(0.5 * np.sum(tensor**2))


def source_radiation(source_mechanism: Union[str, dict],
                     station_coords: np.ndarray,
                     grid_coords: np.ndarray,
                     phases=("P", "SV", "SH")) -> dict:
    r"""
    Radiation-pattern magnitudes :math:`|R|` of a source mechanism for events at the grid
    points and every receiver (Section :ref:`radiation_pattern` of the methodology).

    Parameters
    ----------
    source_mechanism : :obj:`str` or :obj:`dict`
        Source mechanism, see :func:`source_moment_tensor`.
    station_coords : :obj:`numpy.ndarray`
        Array of station coordinates [[xr1, yr1, zr1], [xr2, yr2, zr2], ...]
    grid_coords : :obj:`numpy.ndarray`
        Array of grid coordinates [[xs1, ys1, zs1], [xs2, ys2, zs2], ...]
    phases : sequence of :obj:`str`, optional, default: ``("P", "SV", "SH")``
        Phases, drawn from 'P', 'SV' and 'SH'.

    Returns
    -------
    radiation : :obj:`dict`
        Radiation-pattern magnitude of each phase. For a known mechanism, an array of shape
        (n_grid_points, n_stations) with the value in the direction of the straight ray from
        the event to the receiver, NaN for a receiver on a nodal plane, which cannot record
        the phase. For an unknown mechanism, the average of the phase over all orientations of
        the fault (:func:`phase_radiation_pattern`).
    """
    tensor = source_moment_tensor(source_mechanism)
    if tensor is None:
        return {phase: phase_radiation_pattern(phase) for phase in phases}

    rays = np.atleast_2d(station_coords)[np.newaxis, :, :] - np.atleast_2d(grid_coords)[:, np.newaxis, :]
    rays = _unit_vectors(rays)
    radiation = {}
    for phase in phases:
        factor = np.abs(np.sum((_polarization_vectors(rays, phase) @ tensor) * rays, axis=-1))
        factor[np.isclose(factor, 0.0)] = np.nan
        radiation[phase] = factor
    return radiation

def calculate_Mw(M0):
    r"""
    Calculates the moment magnitude :math:`M_w` according to :ref:`Kanamori (1977) <Kanamori1977_calculate_Mw>` using formula

    .. math::

        M_w = \frac{2}{3}\left(\log_{10}(M_0)-9.1\right)

    where :math:`M_0` is the seismic moment.

    Parameters
    ----------
    M0 : array_like
        seismic moment

    References
    ----------
    .. _Kanamori1977_calculate_Mw:

    Kanamori, H. (1977). The energy release in great earthquakes.
    Journal of Geophysical Research, 82(20), 2981–2987.
    https://doi.org/10.1029/jb082i020p02981

    Returns
    -------
    Mw : array_like
        moment magnitude

    Notes
    -----
    Replaces all non-positive values of M0 by nan

    """

    # Ensure input is a NumPy array
    M0 = np.asarray(M0)

    # Replace all non-positive values with NaN
    M0 = np.where(M0 <= 0, np.nan, M0)

    return 2/3 * (np.log10(M0) - 9.1)

def calculate_seismic_moment(Mw):
    r"""
    Calculates the seismic moment :math:`M_0` from moment magnitude :math:`M_w` according to :ref:`Kanamori (1977) <Kanamori1977_calculate_M0>`

    .. math::

        M_0 = 10^{\frac{3}{2} M_w + 9.1}

    where :math:`M_w` is the moment magnitude.

    Parameters
    ----------
    Mw : array_like
        moment magnitude

    References
    ----------
    .. _Kanamori1977_calculate_M0:

    Kanamori, H. (1977). The energy release in great earthquakes.
    Journal of Geophysical Research, 82(20), 2981–2987.
    https://doi.org/10.1029/jb082i020p02981

    Returns
    -------
    M0 : array_like
        seismic moment
    """

    # Ensure input is a NumPy array
    Mw = np.asarray(Mw)

    # Compute moment
    M0 = 10**((3/2)*Mw + 9.1)

    return M0

def calculate_corner_frequency(seismic_moment, shear_velocity, stress_drop: float, phase: str):
    r"""
    Calculates the corner frequency of an event from its seismic moment with the
    source model of :cite:t:`Madariaga1976`:

    .. math::

        f_c = k\,\frac{\beta}{r_0}, \qquad
        r_0 = \left(\frac{7 M_0}{16\,\Delta\sigma}\right)^{1/3},

    where :math:`\beta` is the S-wave velocity at the source, :math:`\Delta\sigma`
    is the stress drop, :math:`r_0` is the radius of a circular crack
    :cite:p:`Eshelby1957`, and :math:`k = 0.32` for the P wave and :math:`0.21`
    for the S wave. See Section :ref:`corner_frequency` of the methodology.

    Parameters
    ----------
    seismic_moment : array_like
        Seismic moment :math:`M_0` (N m).
    shear_velocity : array_like
        S-wave velocity at the source (m/s), for the P and the S wave alike.
    stress_drop : :obj:`float`
        Stress drop :math:`\Delta\sigma` (Pa).
    phase : :obj:`str`
        ``'P'``, or ``'S'``, ``'SV'`` or ``'SH'`` for the S wave.

    Returns
    -------
    fc : array_like
        Corner frequency (Hz).

    Raises
    ------
    ValueError
        If ``phase`` is not ``'P'``, ``'S'``, ``'SV'`` or ``'SH'``.
    """
    phase = normalize_wave_mode(phase)
    if phase == "PS":
        raise ValueError("The corner frequency is defined for P, S, SV and SH.")
    k = MADARIAGA_CORNER_CONSTANTS["P" if phase == "P" else "S"]
    radius = np.cbrt(7.0 * np.asarray(seismic_moment, dtype=float) / (16.0 * stress_drop))
    return k * shear_velocity / radius

def check_stress_drop(stress_drop, f_p_corner=None, f_s_corner=None, f_p=None, f_s=None):
    r"""
    Checks the stress drop of the source model. With a stress drop, the corner
    frequencies follow the magnitude of the event (:func:`calculate_corner_frequency`),
    so it cannot be given together with fixed corner frequencies or with fixed
    frequencies of the phases.

    Parameters
    ----------
    stress_drop : :obj:`float` or None
        Stress drop (Pa), or ``None`` for the fixed corner frequencies.
    f_p_corner, f_s_corner : :obj:`float`, optional
        Fixed corner frequencies of the P and S waves (Hz).
    f_p, f_s : :obj:`float`, optional
        Fixed frequencies of the P and S waves (Hz).

    Raises
    ------
    ValueError
        If the stress drop is not a finite positive number, or if it is given
        together with corner frequencies or frequencies of the phases.
    """
    if stress_drop is None:
        return
    if (isinstance(stress_drop, (bool, np.bool_)) or not isinstance(stress_drop, (int, float, np.integer, np.floating))
            or not (np.isfinite(stress_drop) and stress_drop > 0)):
        raise ValueError("Stress drop must be a finite positive number (Pa)")
    if f_p_corner is not None or f_s_corner is not None:
        raise ValueError("Give either the corner frequencies (f_p_corner, f_s_corner) or stress_drop, not both: "
                         "with stress_drop, the corner frequencies follow the magnitude of the event")
    if f_p is not None or f_s is not None:
        raise ValueError("stress_drop cannot be used with fixed frequencies of the phases (f_p, f_s)")


def _guarded_threshold_moment(residual: Callable, m0: np.ndarray, tolerance: float,
                              max_iterations: int, strict: bool) -> np.ndarray:
    r"""
    The iteration of :func:`solve_threshold_moment` with ``guard``, for the residual
    :math:`h(u)` and from the thresholds ``m0``.
    """
    # A secant step inside a bracket is taken if it is shorter than this part of the step
    # before the last one, as in Brent's method
    shrink = 0.5
    # The longest secant step toward the open side of a bracket, in plain steps
    open_steps = 8.0
    # The steps stay below the seismic moment of Mw 12, larger than that of any earthquake
    largest = np.log(10.0) * (1.5 * 12.0 + 9.1)

    start = np.isfinite(m0) & (m0 > 0)
    active = start.copy()
    failed = np.zeros(m0.shape, dtype=bool)
    plain = np.ones(m0.shape, dtype=bool)
    u = np.log(np.where(start, m0, 1.0))
    evaluated = u.copy()
    lower, upper = np.full(m0.shape, -np.inf), np.full(m0.shape, np.inf)
    limit = np.full(m0.shape, np.inf)
    u_prev, h_prev, last_step, older_step, result = np.full((5, *m0.shape), np.nan)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        for _ in range(max_iterations):
            if not active.any():
                break
            # A receiver that has stopped keeps its last point
            evaluated = np.where(active, u, evaluated)
            h = np.where(active, residual(evaluated), np.nan)
            # The threshold lies above a point that the receiver does not record and below
            # a point that it records. An undefined threshold below a point that it records
            # counts as one that it does not record
            upper = np.where(active & (h < 0), np.minimum(upper, u), upper)
            below = active & ((h > 0) | (np.isnan(h) & np.isfinite(upper) & (u < upper)))
            lower = np.where(below, np.maximum(lower, u), lower)
            closed = np.isfinite(lower) & np.isfinite(upper)
            secant = np.where(np.isfinite(h) & np.isfinite(h_prev), u - h * (u - u_prev) / (h - h_prev), np.nan)
            # An undefined threshold outside a closed bracket: the plain step from the point
            # before it instead, and no threshold if this was the plain step. There is no
            # threshold above Mw 12 either
            undefined = active & ~np.isfinite(h) & ~closed
            retry = undefined & ~plain & np.isfinite(h_prev)
            lost = (undefined & ~retry) | (active & (u >= largest) & (h > 0))
            done = active & ~undefined & ~lost & ((np.abs(h) <= tolerance) | (upper - lower <= tolerance)
                                                  | (np.abs(secant - u) <= tolerance))
            # A bracket that closes at an undefined threshold gives its end that the receiver records
            result = np.where(done, np.where(np.isfinite(h), u, upper), result)
            failed |= lost & np.isfinite(upper)
            active &= ~(done | lost)
            # The step after a retry stays below half the distance to the undefined threshold
            retry_point = u_prev + h_prev
            limit = np.where(retry, 0.5 * np.abs(u - retry_point), limit)
            stuck = retry & ~(limit > tolerance)
            failed |= stuck & np.isfinite(upper)
            active &= ~stuck
            retry &= ~stuck
            u = np.where(retry, retry_point, u)
            plain |= retry
            last_step = np.where(retry, np.abs(h_prev), last_step)
            # Inside a closed bracket, the secant step if the steps shrink fast enough, else
            # the middle. Toward the open side of a bracket, the secant step with a limited
            # length, else the plain step, or twice the last step if this is longer
            move = active & ~retry
            inside = (secant > lower) & (secant < upper)
            stalled = np.isfinite(older_step) & ~(np.abs(secant - u) < shrink * older_step)
            use_middle = move & closed & (~inside | stalled | ~np.isfinite(h))
            use_secant = move & inside & ~use_middle & (closed | (np.sign(secant - u) == np.sign(h)))
            longest = np.minimum(np.fmax(open_steps * np.abs(h), 2.0 * last_step), limit)
            toward = np.where(closed, secant, u + np.sign(secant - u) * np.minimum(np.abs(secant - u), longest))
            expand = u + np.sign(h) * np.minimum(np.fmax(np.abs(h), 2.0 * last_step), limit)
            target = np.minimum(np.where(use_secant, toward, np.where(use_middle, 0.5 * (lower + upper), expand)),
                                largest)
            limit = np.where(move, np.inf, limit)
            u_prev, h_prev = np.where(move, u, u_prev), np.where(move, h, h_prev)
            older_step = np.where(move, last_step, older_step)
            last_step = np.where(move, np.abs(target - u), last_step)
            plain = np.where(move, target == u + h, plain)
            u = np.where(move, target, u)
        failed |= active
        if strict and failed.any():
            raise RuntimeError("The smallest detectable seismic moment did not converge")
        # A receiver whose iteration does not converge: the smallest moment of its steps that
        # it records, NaN if it records none of them
        result = np.where(failed, np.where(np.isfinite(upper), upper, np.nan), result)
        return np.where(start, np.exp(result), m0)


def solve_threshold_moment(moment_at_corner: Callable,
                           corner_of_moment: Callable,
                           tolerance: float = 1e-12,
                           max_iterations: int = 200,
                           guard: bool = False,
                           strict: bool = False) -> np.ndarray:
    r"""
    Calculates the smallest detectable seismic moment of every receiver when the
    corner frequency follows the seismic moment of the event.

    ``moment_at_corner(fc)`` gives the smallest seismic moment
    :math:`M_0^{\min}(f_c)` whose phase reaches the detection amplitude on the
    receiver with the corner frequency ``fc``, and ``corner_of_moment(M0)`` gives
    the corner frequency of an event of seismic moment ``M0``
    (:func:`calculate_corner_frequency`). The threshold is the fixed point
    :math:`M_0 = M_0^{\min}(f_c(M_0))`, the root of the residual
    :math:`h(u) = \ln M_0^{\min}(f_c(e^u)) - u` of :math:`u = \ln M_0`. A change of
    :math:`u` changes :math:`\ln M_0^{\min}(f_c(e^u))` by at most 0.81 of it, so the
    root is unique and :math:`h` decreases (Section :ref:`corner_frequency` of the
    methodology).

    The iteration starts from the threshold with a corner frequency of 100 Hz. Its
    first step is the plain step :math:`u + h(u)`, and the next steps are secant
    steps :math:`u_{n+1} = u_n - h_n (u_n - u_{n-1}) / (h_n - h_{n-1})`, which need
    fewer evaluations of ``moment_at_corner``. Where the secant slope
    :math:`(h_n - h_{n-1}) / (u_n - u_{n-1})` is not between -2 and 0, the step is
    the plain step. Where a secant step gives an undefined threshold, the receiver
    takes the plain step from the point before it instead.

    A threshold that becomes undefined (NaN, zero or infinite) at a plain step is
    undefined (NaN): the receiver cannot record the event at its own threshold,
    and the convergence test leaves it out. This is the case of a DAS channel
    nearly perpendicular to the ray: its threshold is very large, and the small
    corner frequency of that threshold brings its gauge response below
    :math:`10^{-8}` (:func:`das_record_response`). Undefined, zero and infinite
    thresholds at the start stay as they are.

    The plane-wave free-surface factor (:func:`compute_free_surface_coefficients`) also
    follows the corner frequency, and can change faster with it than the rest of the
    threshold. The steps above can then converge slowly or oscillate, and :math:`h` can
    have more than one root. With ``guard=True``, the steps stay between a
    :math:`u` that the receiver does not record (:math:`h > 0`) and one that it records
    (:math:`h < 0`), once both are known: the step is the secant step if it lies between
    them and the steps shrink fast enough, as in the method of :cite:t:`Brent1973`, and else the
    middle. Where :math:`h` has more than one root, the result is the one that the steps
    reach from the start. A receiver that does not record an event of :math:`M_w` 12 has
    no threshold (NaN).

    Where the iteration of a receiver does not converge, it gets an approximate
    threshold: the last step, or with ``guard=True`` the smallest seismic moment of its
    steps that it records. With ``strict=True``, this is an error instead.

    Parameters
    ----------
    moment_at_corner : callable
        Smallest detectable seismic moment of every receiver for a corner
        frequency, or for an array of corner frequencies of the shape of the result.
    corner_of_moment : callable
        Corner frequency for an array of seismic moments.
    tolerance : :obj:`float`, optional, default: 1e-12
        Largest change of :math:`\ln M_0` of any receiver at the last step.
    max_iterations : :obj:`int`, optional, default: 200
        Largest number of steps.
    guard : :obj:`bool`, optional, default: ``False``
        Keep the steps between a seismic moment that the receiver does not record and one
        that it records, for a free-surface factor that follows the corner frequency.
    strict : :obj:`bool`, optional, default: ``False``
        Raise an error if the iteration of a receiver does not converge, instead of
        giving it an approximate threshold.

    Returns
    -------
    M0 : :obj:`numpy.ndarray`
        Smallest detectable seismic moment of every receiver.

    Raises
    ------
    RuntimeError
        If ``strict`` is True and the iteration does not converge.
    """
    m0 = np.asarray(moment_at_corner(100.0), dtype=float)

    def residual(u):
        return np.log(np.asarray(moment_at_corner(corner_of_moment(np.exp(u))), dtype=float)) - u

    if guard:
        return _guarded_threshold_moment(residual, m0, tolerance, max_iterations, strict)

    active = np.isfinite(m0) & (m0 > 0)
    lost = np.zeros(m0.shape, dtype=bool)
    secant = np.zeros(m0.shape, dtype=bool)
    u = np.log(np.where(active, m0, 1.0))
    u_prev = h_prev = None
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        for _ in range(max_iterations):
            h = residual(u)
            # A secant step to an undefined threshold: the plain step from the
            # point before it instead
            retry = active & secant & ~np.isfinite(h)
            if retry.any():
                u = np.where(retry, u_prev + h_prev, u)
                h = np.where(retry, residual(u), h)
            # A threshold that becomes undefined at a plain step stays undefined
            undefined = active & ~np.isfinite(h)
            lost |= undefined
            active &= ~undefined
            if u_prev is None:
                step = h
            else:
                slope = (h - h_prev) / (u - u_prev)
                secant = active & (slope > -2.0) & (slope < 0.0)
                step = np.where(secant, -h / slope, h)
            step = np.where(active, step, 0.0)
            u_prev, h_prev = u, h
            u = u + step
            if np.all(np.abs(step[active]) <= tolerance):
                break
        else:
            if strict:
                raise RuntimeError("The smallest detectable seismic moment did not converge")
        return np.where(active, np.exp(np.where(active, u, 0.0)), np.where(lost, np.nan, m0))

def reshape_data(data: np.ndarray,
                 x: np.ndarray,
                 y: np.ndarray):
    r"""
    Reshape data to 2D array using axes vectors.

    Parameters
    ----------
    data : :obj:`numpy.ndarray`
        1D data array to be reshaped
    x : :obj:`numpy.ndarray`
        x axis vector
    y : :obj:`numpy.ndarray`
        y axis vector

    Returns
    -------
    reshaped_data : :obj:`numpy.ndarray`
        2D reshaped data array

    Raises
    ------
    ValueError
        when data array is not 1D
    """
    if data.ndim!=1:
        raise ValueError("Input data array must be 1D!")
    else:
        return np.reshape(data, (len(x), len(y)))

def generate_grid(x: np.ndarray,
                  y: np.ndarray,
                  z: np.ndarray):
    r"""
    From the grid vectors x,y,z generates an array of grid point coordinates of size (nx*ny*nz,3).

    Parameters
    ----------
    x : :obj:`numpy.ndarray`
        x axis grid vector
    y : :obj:`numpy.ndarray`
        y axis grid vector
    z : :obj:`numpy.ndarray`
        z axis grid vector

    Returns
    -------
    grid_points : :obj:`numpy.ndarray`
        2D grid coordinates array
    """
    # Generate the grid points
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

    # Flatten the grid points into an array of coordinates
    grid_points = np.vstack([X.ravel(), Y.ravel(), Z.ravel()]).T

    return grid_points

def reshape_grid(grid_array: np.ndarray,
                 nx: int,
                 ny: int,
                 nz: int):
    r"""
    Reshape a flat grid array into a multidimensional array based on the provided grid vectors.

    Parameters
    ----------
    grid_array : :obj:`numpy.ndarray`
        The flat grid array to reshape. The first dimension should match the total number of grid points.
    nx : :obj:`numpy.int`
        Number of grid points along the x axis.
    ny : :obj:`numpy.int`
        Number of grid points along the y axis.
    nz : :obj:`numpy.int`
        Number of grid points along the z axis.

    Raises
    ------
    ValueError :
        If the number of grid points does not match the product of nx, ny, and nz.

    Returns
    -------
    reshaped_array : :obj:`numpy.ndarray`
        The reshaped array with shape (nx, ny, nz, ...), where "..." corresponds to the remaining dimensions of the input array.
    """
    # Calculate the target shape
    target_shape = (nx, ny, nz) + grid_array.shape[1:]

    # Reshape the array
    try:
        reshaped_array = grid_array.reshape(target_shape)
    except ValueError:
        raise ValueError(
            f"Cannot reshape grid_array with shape {grid_array.shape} to target shape {target_shape}. "
            "Ensure the number of grid points matches the product of nx, ny, and nz."
        )

    return reshaped_array

def are_points_inside(grid_coords1, grid_coords2):
    r"""Check if all points in ``grid_coords1`` are inside ``grid_coords2``.

    This function checks whether all points in the array ``grid_coords1`` are also present in the array ``grid_coords2``.
    Both arrays should have a shape of ``(n, 3)``, where each row represents a 3D coordinate.

    Parameters
    ----------
    grid_coords1 : :obj:`numpy.ndarray`
        A 2D array of shape (n_grid1, 3) representing the points to check.
    grid_coords2 : :obj:`numpy.ndarray`
        A 2D array of shape (n_grid2, 3) representing the reference points.

    Returns
    -------
    :obj:`bool`
        ``True`` if all points in ``grid_coords1`` are found in ``grid_coords2``, ``False`` otherwise.

    Raises
    ------
    ValueError
        If ``grid_coords1`` or ``grid_coords2`` does not have the required shape of ``(n, 3)``.

    Examples
    --------
    >>> grid_coords1 = np.array([[1, 2, 3], [4, 5, 6]])
    >>> grid_coords2 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    >>> are_points_inside(grid_coords1, grid_coords2)
    True

    >>> grid_coords1 = np.array([[1, 2, 3], [10, 11, 12]])
    >>> grid_coords2 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    >>> are_points_inside(grid_coords1, grid_coords2)
    False
    """
    # Validate input shapes
    if grid_coords1.shape[1] != 3 or grid_coords2.shape[1] != 3:
        raise ValueError("Both input arrays must have a shape of (n, 3).")

    # Convert grid_coords2 to a set of tuples for efficient lookup
    grid_coords2_set = set(map(tuple, grid_coords2))

    # Check if all points in grid_coords1 are in grid_coords2
    return all(tuple(point) in grid_coords2_set for point in grid_coords1)

def find_indices_of_points(grid_coords1, grid_coords2):
    r"""Find indices of points in ``grid_coords1`` that are inside ``grid_coords2``.

    This function finds the indices of points in ``grid_coords1`` that are also present in ``grid_coords2``.

    Parameters
    ----------
    grid_coords1 : :obj:`numpy.ndarray`
        A 2D array of shape ``(n_grid1, 3)`` representing the points to check.
    grid_coords2 : :obj:`numpy.ndarray`
        A 2D array of shape ``(n_grid2, 3)`` representing the reference points.

    Returns
    -------
    indices : :obj:`numpy.ndarray`
        An array of indices corresponding to the points in ``grid_coords1`` that are found in ``grid_coords2``.

    Raises
    ------
    ValueError
        If ``grid_coords1`` or ``grid_coords2`` does not have the required shape of ``(n, 3)``.

    Examples
    --------
    >>> grid_coords1 = np.array([[1, 2, 3], [4, 5, 6], [10, 11, 12]])
    >>> grid_coords2 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    >>> find_indices_of_points(grid_coords1, grid_coords2)
    array([0, 1])
    """
    # Validate input shapes
    if grid_coords1.shape[1] != 3 or grid_coords2.shape[1] != 3:
        raise ValueError("Both input arrays must have a shape of (n, 3).")

    # Convert grid_coords2 to a set of tuples for efficient lookup
    grid_coords2_set = set(map(tuple, grid_coords2))

    # Find indices of points in grid_coords1 that are in grid_coords2
    indices = [i for i, point in enumerate(grid_coords1) if tuple(point) in grid_coords2_set]

    return np.array(indices, dtype=int)


def get_slice_coordinates(grid_points: np.ndarray,
                          slice_dimension: int,
                          slice_coordinate: float):
    r"""
    From the array of grid point coordinates of size (nx*ny*nz,3) retrieve coordinates
    of the slice plane at a given slice coordinate in a given slice dimension.

    Parameters
    ----------
    grid_points : :obj:`numpy.ndarray`
        2D grid coordinates array
    dimension : :obj:`int`
        integer defining the desired slice dimension (0,1 or 2)
    slice_coordinate : :obj:`numpy.ndarray`
        coordinate of the slice to extract in the desired dimension

    Returns
    -------
    plane_points : :obj:`numpy.ndarray`
        2D slice plane coordinates array
    indices : :obj:`numpy.ndarray`
        Indices of plane_points in grid_points

    Raises
    ------
    ValueError
        when slice_dimension is not 0, 1 or 2
    RuntimeError
        when slice can't be extracted (slice coordinate does not coincide with the grid)
    """
    if slice_dimension not in range(3):
        raise ValueError("Slice dimension must be 0,1 or 2. Wrong dimension: " + str(slice_dimension))

    # Find indices where the slice condition is true
    indices = np.where(grid_points[:, slice_dimension] == slice_coordinate)[0]

    # Get coordinates of the slice plane using the indices
    plane_points = grid_points[indices]

    # Check output
    if plane_points.size == 0:
        raise RuntimeError("Slice could not be extracted, check slice coordinate: " + str(slice_coordinate))

    return plane_points, indices

def nth_minimum(arr: np.ndarray, n: int) -> np.ndarray:
    r"""
    Find the n-th minimum value in each row of a given 2D numpy array.

    Parameters
    ----------
    arr : :obj:`numpy.ndarray`
        A 2D numpy array of shape (i, j) where i is the number of rows (features)
        and j is the number of columns (samples).
    n : :obj:`int`
        The order of the minimum value to find (1-based index). For example, if n=2,
        the function finds the 2nd minimum value in each row.

    Returns
    -------
    nth_min_values : :obj:`numpy.ndarray`
        A 1D numpy array of shape (i,) containing the n-th minimum value from each row.

    Raises
    ------
    ValueError
        If n is less than 1 or greater than the number of columns in the array.
    """
    if n < 1 or n > arr.shape[1]:
        raise ValueError("n must be between 1 and the number of columns in the array.")

    # Partially sort each row to get the n-th minimum value
    partitioned_arr = np.partition(arr, n-1, axis=1)

    # Extract the n-th minimum value (zero-based index, so n-1)
    nth_min_values = partitioned_arr[:, n-1]

    return nth_min_values

def check_zero_values(a: float, ErrorMessage: str=None):
    r"""
    Check if the input value is close to zero and raise an error if true.

    Parameters
    ----------
    a : :obj:`float` or array_like
        The input value or values to be checked.
    ErrorMessage : :obj:`str` , optional
        Custom error message to be raised if the value is close to zero.
        Default is "Array values are close to zero".

    Returns
    -------
    bool
        Returns True if the value is not close to zero.

    Raises
    ------
    RuntimeError
        If the value is close to zero, raises a RuntimeError with the provided or default error message.

    Examples
    --------
    >>> check_zero_values(0.0000001)
    RuntimeError: Array values are close to zero

    >>> check_zero_values(1.0)
    True
    """
    if ErrorMessage is None:
        ErrorMessage = "Array values are close to zero"
    if np.any(np.isclose(a,0)):
        raise RuntimeError(ErrorMessage)
    else:
        return True

def contains_only_numeric(seq):
    r"""
    Check if a sequence (tuple, list, or numpy array) contains only numeric values.

    Parameters
    ----------
    seq : :obj:`tuple`, :obj:`list`, or :obj:`numpy.ndarray`
        The sequence to be checked.

    Returns
    -------
    bool
        True if all elements in the sequence are numeric (int, float, or complex), False otherwise.

    Examples
    --------
    >>> t1 = (1, 2.5, 3+4j)
    >>> contains_only_numeric(t1)
    True

    >>> l1 = [1, 2.5, 3]
    >>> contains_only_numeric(l1)
    True

    >>> a1 = np.array([1, 2.5, 3+4j])
    >>> contains_only_numeric(a1)
    True

    >>> t2 = (1, 'a', 2.5)
    >>> contains_only_numeric(t2)
    False
    """
    if isinstance(seq, (tuple, list, np.ndarray)):
        return all(isinstance(i, Number) for i in seq)
    else:
        raise TypeError("Input must be a tuple, list, or numpy.ndarray")

def compute_gcd_of_floats(rx, ry, rz):
    r"""
    Computes the greatest common divisor (GCD) of three positive float values.

    Parameters
    ----------
    rx : :obj:`float`
        First float value.
    ry : :obj:`float`
        Second float value.
    rz : :obj:`float`
        Third float value.

    Returns
    -------
    :obj:`float`
        The GCD of the three float values.

    """
    # Convert floats to Fractions for exact arithmetic
    frac_rx = Fraction(rx).limit_denominator()
    frac_ry = Fraction(ry).limit_denominator()
    frac_rz = Fraction(rz).limit_denominator()

    # Extract numerators and denominators
    num_rx, den_rx = frac_rx.numerator, frac_rx.denominator
    num_ry, den_ry = frac_ry.numerator, frac_ry.denominator
    num_rz, den_rz = frac_rz.numerator, frac_rz.denominator

    # Compute GCD of numerators
    gcd_num = gcd(gcd(num_rx, num_ry), num_rz)

    # Compute LCM of denominators
    def lcm(a, b):
        return abs(a * b) // gcd(a, b)

    lcm_den = lcm(den_rx, lcm(den_ry, den_rz))

    # Compute GCD as a Fraction
    gcd_fraction = Fraction(gcd_num, lcm_den)

    # Return the GCD as a float
    return float(gcd_fraction)

def get_scaling_displacement(amps_type: str,
                             f: Optional[Union[float, np.ndarray]]):
    r"""
    Get scaling coefficient(s) to convert the amplitudes of a harmonic wave to displacement
    provided the type of original amplitudes and the frequency (or array of frequencies).
    If f is an array and is used for computation of scaling, output is also an array of the same size.

    Parameters
    ----------
    amps_type : :obj:`str`
        Type of amplitudes, can be 'displacement', 'velocity', 'acceleration', 'strain rate', 'strain'.
    f : :obj:`float` or :obj:`np.ndarray`
        Frequency or array of frequencies.

    Raises
    ------
    ValueError
        If ``amps_type`` is not one of the supported types.

    Returns
    -------
    scaling : :obj:`float` or :obj:`np.ndarray`
        Resulting scaling coefficient.
    """
    fscaling = 2 * np.pi * f
    if amps_type == 'displacement':
        scaling = 1
    elif amps_type == 'velocity':
        scaling = 1 / fscaling
    elif amps_type == 'acceleration':
        scaling = 1 / fscaling**2
    elif amps_type == 'strain rate':
        scaling = 1 / fscaling
    elif amps_type == 'strain':
        scaling = 1
    else:
        raise ValueError(f"Unsupported amplitude type: {amps_type}")

    return scaling

def retrieve_min_amps(geometry_df: pd.DataFrame,
                      SNR_p: float,
                      SNR_s: float,
                      f_p: float=None,
                      f_s: float=None,
                      sample_interval: float=None):
    r"""
    Retrieve minimum amplitudes for P and S waves from geometry data: the smallest peaks
    of the waves that the receivers detect.

    This function takes geometry data frame with noise levels, multiplies those of DAS
    channels by the gauge length, and applies SNR scaling for P and S waves. The
    amplitudes keep the unit of the data, whose peaks :func:`pulse_peak` gives. With the
    fixed frequencies ``f_p`` and ``f_s``, they are scaled based on the noise type to the
    displacement of a harmonic wave.

    Parameters
    ----------
    geometry_df : :obj:`pandas.DataFrame`
        The path to the input CSV (ASCII) file containing the geometry data.
    SNR_p : :obj:`float`
        Signal-to-Noise Ratio for P waves
    SNR_s : :obj:`float`
        Signal-to-Noise Ratio for S waves
    f_p: :obj:`float`, optional, default: ``None``
        Fixed frequency of the P-wave.
        If ``None``, the amplitudes keep the unit of the data
    f_s: :obj:`float`, optional, default: ``None``
        Fixed frequency of the S-wave.
        If ``None``, the amplitudes keep the unit of the data
    sample_interval : :obj:`float`
        Interval along the cable at which strain measurements are made: the gauge length

    Returns
    -------
    min_amps_p : :obj:`numpy.ndarray`
        Minimum amplitudes for P waves, of the displacement with ``f_p``
    min_amps_s : :obj:`numpy.ndarray`
        Minimum amplitudes for S waves, of the displacement with ``f_s``

    Raises
    ------
    ValueError
        If an unsupported noise type is encountered.
    ValueError
        If the 'NoiseLevel' column is missing in geometry_df.
    ValueError
        If the sample_interval is None for strain and strain rate noise types
    """
    # Check if 'NoiseLevel' column exists
    if 'NoiseLevel' not in geometry_df.columns:
        raise ValueError("The 'NoiseLevel' column is missing from the geometry data.")

    # Get the noise levels and type
    noise_levels = geometry_df['NoiseLevel'].to_numpy()
    noise_type = geometry_df.attrs.get('noise_type')

    # Check sample_interval
    if (noise_type == 'strain rate' or noise_type == 'strain') and sample_interval is None:
        raise ValueError(f"Sample interval must be provided for {noise_type} data type." )

    # With a fixed frequency, scale noise levels to displacement based on noise type
    if f_p is None:
        scaling_p = 1
    else:
        scaling_p = get_scaling_displacement(amps_type=noise_type,f=f_p)

    if f_s is None:
        scaling_s = 1
    else:
        scaling_s = get_scaling_displacement(amps_type=noise_type,f=f_s)

    # Apply sample interval for strain and strain rate
    if noise_type == 'strain rate' or noise_type == 'strain':
        scaling_p *= sample_interval
        scaling_s *= sample_interval

    # Calculate final minimum amplitudes for P and S waves by applying scaling and SNR
    min_amps_p = noise_levels * scaling_p * SNR_p
    min_amps_s = noise_levels * scaling_s * SNR_s

    return min_amps_p, min_amps_s

def _detection_groups(n_stations: int,
                      min_stations_p: int = None,
                      min_stations_s: int = None,
                      wave_mode: str = 'PS',
                      geometry_df: pd.DataFrame = None,
                      gd_mode: str = 'single',
                      detection_phases: str = None) -> list:
    r"""
    Stations and numbers of stations of each geometry that must detect an event. The numbers
    of the phases that decide the detection (``detection_phases``) are checked.

    With ``gd_mode`` ``'any'`` or ``'all'``, each geometry of a combined geometry is one
    group, with its own numbers of stations (attributes ``min_stations_p`` and
    ``min_stations_s``, see :func:`~pynetdesign.modelling.io.set_parameters_geometry`) or
    else with ``min_stations_p`` and ``min_stations_s``. Otherwise all stations form one
    group, with the own numbers of a geometry that is not combined.

    Returns
    -------
    groups : :obj:`list` of :obj:`tuple`
        ``(indices, min_stations_p, min_stations_s)`` of each group, where ``indices``
        gives the positions of its stations, ``None`` for all stations.

    Raises
    ------
    ValueError :
        if ``geometry_df`` has not ``n_stations`` stations, or if a number of stations that is
        checked is less than 1 or exceeds the number of stations of its group
    """
    gd_mode = normalize_gd_mode(gd_mode)
    wave_mode = detection_wave_mode(detection_phases, wave_mode)
    if min_stations_p is None:
        min_stations_p = 3
    if min_stations_s is None:
        min_stations_s = 3

    if geometry_df is not None:
        if len(geometry_df) != n_stations:
            raise ValueError(f"The geometry has {len(geometry_df)} stations, but the magnitudes are given "
                             f"for {n_stations} stations.")
        if is_combined_geometry(geometry_df):
            if gd_mode != 'single':
                groups = []
                for name in pd.unique(geometry_df.index.get_level_values('source')):
                    indices = get_station_indices_from_combined_geometry(geometry_df, name)
                    attrs = geometry_df.attrs.get('original_attributes', {}).get(name, {})
                    own_p = attrs.get('min_stations_p', min_stations_p)
                    own_s = attrs.get('min_stations_s', min_stations_s)
                    try:
                        check_min_stations(min_stations_p=own_p, min_stations_s=own_s,
                                           n_stations=len(indices), wave_mode=wave_mode)
                    except ValueError as error:
                        raise ValueError(f"Geometry '{name}': {error}") from None
                    groups.append((indices, own_p, own_s))
                return groups
        else:
            min_stations_p = geometry_df.attrs.get('min_stations_p', min_stations_p)
            min_stations_s = geometry_df.attrs.get('min_stations_s', min_stations_s)

    check_min_stations(min_stations_p=min_stations_p,
                       min_stations_s=min_stations_s,
                       n_stations=n_stations,
                       wave_mode=wave_mode)
    return [(None, min_stations_p, min_stations_s)]

def detection_thresholds(Mw_min_stations: np.ndarray,
                         min_stations_p: int = None,
                         min_stations_s: int = None,
                         wave_mode: str = 'PS',
                         geometry_df: pd.DataFrame = None,
                         gd_mode: str = 'single',
                         detection_phases: str = None) -> dict:
    r"""
    Computes detectable minimum magnitudes from magnitude sensitivities for individual stations
    for every choice of the phases that decide the detection that ``wave_mode`` allows.

    The detectable magnitude of a phase is that of its ``min_stations_p``-th
    (``min_stations_s``-th) most sensitive station, :math:`M_w^{\min,P}` and
    :math:`M_w^{\min,S}`. ``'P and S'`` takes the larger of the two,
    :math:`\max(M_w^{\min,P}, M_w^{\min,S})`, and ``'P or S'`` the smaller,
    :math:`\min(M_w^{\min,P}, M_w^{\min,S})`. A station that cannot record a phase has no
    magnitude of it (NaN), and a phase that fewer stations than required can record has no
    detectable magnitude (NaN): it does not detect the event, so ``'P or S'`` takes the other
    phase and ``'P and S'`` gives no magnitude. See Section :ref:`network_detectability` of
    the methodology.

    With a combined geometry and ``gd_mode`` ``'any'`` or ``'all'``, each geometry :math:`g`
    has its own detectable magnitudes :math:`P_g` and :math:`S_g`, with its own numbers of
    stations. With ``'any'``, at least one geometry must detect the event: a phase takes
    :math:`\min_g P_g` (:math:`\min_g S_g`), ``'P and S'`` takes
    :math:`\max(\min_g P_g, \min_g S_g)` and ``'P or S'`` takes :math:`\min_g \min(P_g, S_g)`.
    With ``'all'``, every geometry must detect it: a phase takes :math:`\max_g P_g`,
    ``'P and S'`` takes :math:`\max_g \max(P_g, S_g)` and ``'P or S'`` takes
    :math:`\max_g \min(P_g, S_g)`. A geometry without a detectable magnitude does not detect
    the event: a minimum over the geometries leaves it out, and a maximum over them gives no
    magnitude.

    Parameters
    ----------
    Mw_min_stations : :obj:`numpy.ndarray`
        Array of computed minimum magnitudes for individual stations of shape
        (2, n_grid_points, n_stations), the first row for P waves and the second row for
        S waves, as given by :func:`~pynetdesign.modelling.homo.mag_sensitivity_grid` with
        ``return_stations=True`` or by :func:`~pynetdesign.modelling.core.get_mag_sensitivity_local`
    min_stations_p : :obj:`int`, optional, default: 3
        Minimum number of stations on which event must be detected with P waves. A geometry
        with its own number (:func:`~pynetdesign.modelling.io.set_parameters_geometry`) uses
        it instead, except in a combined geometry with ``gd_mode = 'single'``
    min_stations_s : :obj:`int`, optional, default: 3
        Minimum number of stations on which event must be detected with S waves, see
        ``min_stations_p``
    wave_mode: :obj:`str`, optional, default: 'PS'
        Wave mode of ``Mw_min_stations``, can be 'P', 'SV', 'SH', 'S' or 'PS'
    geometry_df : :obj:`pandas.DataFrame`, optional, default: None
        Geometry of the stations of ``Mw_min_stations``, in the same order, as for
        :func:`~pynetdesign.modelling.core.get_mag_sensitivity`. If ``None``, all stations form
        one geometry
    gd_mode : :obj:`str`, optional, default: 'single'
        Geometry detection mode, can be 'single', 'any' or 'all', see
        :func:`normalize_gd_mode`. Without a combined geometry, the three modes give the
        same result
    detection_phases : :obj:`str`, optional, default: None (the phases of ``wave_mode``)
        Phases that decide the detection, see :func:`normalize_detection_phases`. Only their
        numbers of stations are checked. Another phase has no detectable magnitude (NaN) if
        its number exceeds the number of stations

    Returns
    -------
    thresholds : :obj:`dict`
        Detectable minimum magnitudes on the grid, arrays of shape (n_grid_points,): under
        the keys ``'P'`` and ``'S'`` for the phases of ``wave_mode``, and also under
        ``'P and S'`` and ``'P or S'`` if ``wave_mode`` has both phases

    Raises
    ------
    ValueError :
        if minimum number of stations on which event must be detected with P or S waves is less than 1 or exceeds number of stations (of a geometry)
    ValueError :
        if gd_mode is not valid, or if geometry_df has not as many stations as Mw_min_stations
    """
    wave_mode = normalize_wave_mode(wave_mode)
    gd_mode = normalize_gd_mode(gd_mode)
    has_p, has_s = wave_mode_has_p(wave_mode), wave_mode_has_s(wave_mode)

    # Stations and numbers of stations of each geometry that must detect the event. The
    # number of stations is the last axis of the (2, n_grid_points, n_stations) array
    groups = _detection_groups(n_stations=Mw_min_stations.shape[2],
                               min_stations_p=min_stations_p,
                               min_stations_s=min_stations_s,
                               wave_mode=wave_mode,
                               geometry_df=geometry_df,
                               gd_mode=gd_mode,
                               detection_phases=detection_phases)

    # The detectable magnitude of a phase is the nth smallest value (n = min_stations_p or
    # min_stations_s). NaN sorts last, so a phase that fewer than n stations can record
    # has no detectable magnitude (NaN)
    def nth_smallest(values, indices, n):
        if indices is not None:
            values = values[:, indices]
        if not 1 <= n <= values.shape[1]:
            return np.full(len(values), np.nan)
        return np.partition(values, n - 1, axis=1)[:, n - 1]

    p_g = [nth_smallest(Mw_min_stations[0], indices, n_p) for indices, n_p, _ in groups] if has_p else []
    s_g = [nth_smallest(Mw_min_stations[1], indices, n_s) for indices, _, n_s in groups] if has_s else []

    # Several geometries: the minimum with 'any', which leaves out a geometry without a
    # detectable magnitude, and the maximum with 'all', which then gives none
    def across(values):
        if len(values) == 1:
            return values[0]
        if gd_mode == 'any':
            return np.fmin.reduce(np.stack(values), axis=0)
        return np.maximum.reduce(np.stack(values), axis=0)

    thresholds = {}
    if has_p:
        thresholds['P'] = across(p_g)
    if has_s:
        thresholds['S'] = across(s_g)
    if has_p and has_s:
        # Both phases: the larger magnitude, undefined if a phase has none. At least
        # one phase: the smaller magnitude, which leaves out a phase that has none.
        # With 'all', every geometry must detect the event with at least one phase
        thresholds['P and S'] = np.maximum(thresholds['P'], thresholds['S'])
        if gd_mode == 'all':
            thresholds['P or S'] = across([np.fmin(p, s) for p, s in zip(p_g, s_g)])
        else:
            thresholds['P or S'] = np.fmin(thresholds['P'], thresholds['S'])

    return thresholds

def mag_detectable(Mw_min_stations: np.ndarray,
                   min_stations_p: int = None,
                   min_stations_s: int = None,
                   wave_mode: str = 'PS',
                   detection_phases: str = None,
                   geometry_df: pd.DataFrame = None,
                   gd_mode: str = 'single'):
    r"""
    Computes detectable minimum magnitudes from magnitude sensitivities for individual stations
    with respect to number of stations necessary for event detection using P and/or S waves,
    see :func:`detection_thresholds`.

    Parameters
    ----------
    Mw_min_stations : :obj:`numpy.ndarray`
        Array of computed minimum magnitudes for individual stations
    min_stations_p : :obj:`int`, optional, default: 3
        Minimum number of stations on which event must be detected with P waves, see
        :func:`detection_thresholds`
    min_stations_s : :obj:`int`, optional, default: 3
        Minimum number of stations on which event must be detected with S waves, see
        :func:`detection_thresholds`
    wave_mode: :obj:`str`, optional, default: 'PS'
        Wave mode to use, can be 'P', 'SV', 'SH', 'S' or 'PS'
    detection_phases : :obj:`str`, optional, default: None (the phases of ``wave_mode``)
        Phases that decide the detection, can be 'P', 'S', 'P and S' or 'P or S',
        see :func:`normalize_detection_phases`
    geometry_df : :obj:`pandas.DataFrame`, optional, default: None
        Geometry of the stations of ``Mw_min_stations``, in the same order, see
        :func:`detection_thresholds`
    gd_mode : :obj:`str`, optional, default: 'single'
        Geometry detection mode, can be 'single', 'any' or 'all', see
        :func:`normalize_gd_mode`

    Returns
    -------
    Mw_min_grid : :obj:`numpy.ndarray`
        Array of detectable minimum magnitudes on the grid

    Raises
    ------
    ValueError :
        if minimum number of stations on which event must be detected with P or S waves is less than 1 or exceeds number of stations (of a geometry)
    ValueError :
        if detection_phases is not valid or needs a phase that wave_mode does not compute
    ValueError :
        if gd_mode is not valid, or if geometry_df has not as many stations as Mw_min_stations
    """
    detection_phases = normalize_detection_phases(detection_phases, wave_mode)
    thresholds = detection_thresholds(Mw_min_stations=Mw_min_stations,
                                      min_stations_p=min_stations_p,
                                      min_stations_s=min_stations_s,
                                      wave_mode=wave_mode,
                                      geometry_df=geometry_df,
                                      gd_mode=gd_mode,
                                      detection_phases=detection_phases)

    return thresholds[detection_phases]

def detection_wave_mode(detection_phases: str = None, wave_mode: str = 'PS') -> str:
    r"""
    Wave mode with only the phases that decide the detection, for :func:`check_min_stations`.

    Parameters
    ----------
    detection_phases : :obj:`str`, optional, default: None (the phases of ``wave_mode``)
        Phases that decide the detection, see :func:`normalize_detection_phases`.
    wave_mode : :obj:`str`, optional, default: ``'PS'``
        Wave mode of the run.

    Returns
    -------
    wave_mode : :obj:`str`
        ``'P'``, ``'S'`` or ``'PS'``.
    """
    return {'P': 'P', 'S': 'S'}.get(normalize_detection_phases(detection_phases, wave_mode), 'PS')

def check_min_stations(min_stations_p: int,
                       min_stations_s: int,
                       n_stations: int,
                       wave_mode: str = 'PS'):
    r"""
    Check that the minimum numbers of stations required for detection are valid.

    Parameters
    ----------
    min_stations_p : :obj:`int`
        Minimum number of stations on which event must be detected with P waves.
    min_stations_s : :obj:`int`
        Minimum number of stations on which event must be detected with S waves.
    n_stations : :obj:`int`
        Total number of stations in the geometry.
    wave_mode : :obj:`str`, optional, default: ``'PS'``
        Wave mode to use, can be 'P', 'SV', 'SH', 'S' or 'PS'.

    Raises
    ------
    ValueError
        If a minimum number of stations is not positive or exceeds the number of stations.

    Notes
    -----
    Each of ``min_stations_p`` and ``min_stations_s`` is checked only if it is not
    ``None`` and only if the corresponding branch is part of ``wave_mode``.
    """
    wave_mode = normalize_wave_mode(wave_mode)
    if wave_mode_has_p(wave_mode) and min_stations_p is not None:
        if min_stations_p <= 0:
            raise ValueError("Minimum number of stations on which event must be detected with P waves must be positive.")
        if min_stations_p > n_stations:
            raise ValueError("Minimum number of stations on which event must be detected with P waves must not exceed number of stations.")
    if wave_mode_has_s(wave_mode) and min_stations_s is not None:
        if min_stations_s <= 0:
            raise ValueError("Minimum number of stations on which event must be detected with S waves must be positive.")
        if min_stations_s > n_stations:
            raise ValueError("Minimum number of stations on which event must be detected with S waves must not exceed number of stations.")


def _das_groups_from_geometry(geometry_df: Optional[pd.DataFrame]):
    r"""Yield the row indices and the gauge length of each DAS geometry in ``geometry_df``."""
    if geometry_df is None:
        return
    if is_combined_geometry(geometry_df):
        sources = geometry_df.index.get_level_values('source')
        for geometry_name in get_geometry_names(geometry_df):
            gauge_length = recover_geometry(geometry_df, geometry_name).attrs.get('gauge_length')
            if gauge_length is not None:
                yield np.nonzero(sources == geometry_name)[0], float(gauge_length)
    elif geometry_df.attrs.get('gauge_length') is not None:
        yield np.arange(len(geometry_df)), float(geometry_df.attrs['gauge_length'])


def _split_das_segments(coords: np.ndarray) -> list:
    r"""
    Split consecutive DAS channels into the segments of a continuous cable.

    A step between consecutive channels longer than five times the median step
    starts a new segment. Returns a list of index arrays into ``coords``.
    """
    indices = np.arange(len(coords))
    if len(coords) <= 1:
        return [indices]
    steps = np.linalg.norm(np.diff(coords, axis=0), axis=1)
    positive_steps = steps[steps > 0]
    if positive_steps.size == 0:
        return [indices]
    return np.split(indices, np.nonzero(steps > 5.0 * np.median(positive_steps))[0] + 1)


def _free_surface_depth_weights(station_coords: np.ndarray,
                                geometry_df: Optional[pd.DataFrame],
                                fs_depth: float,
                                fs_deviation: float) -> np.ndarray:
    r"""
    Free surface weights from the receiver depths: 1 on the free surface, 0 elsewhere.

    A station is on the free surface if it lies within ``fs_deviation`` of the free
    surface depth :math:`z_{fs}`. A DAS channel is on it only if its cable stays
    within ``fs_deviation`` of it over the whole gauge length :math:`L` of the channel,

    .. math::

        \max \left| z(s) - z_{fs} \right| \le \Delta z_{fs}
        \quad \text{for} \quad s_i - L/2 \le s \le s_i + L/2,

    where :math:`s_i` is the position of the channel along its cable segment, the
    gauge ends at the ends of the segment, and the depth :math:`z(s)` is linear
    between the channels.
    """
    weights = (np.abs(station_coords[:, 2] - fs_depth) <= fs_deviation).astype(float)
    for group_indices, gauge_length in _das_groups_from_geometry(geometry_df):
        group_coords = station_coords[group_indices]
        for segment in _split_das_segments(group_coords):
            coords = group_coords[segment]
            depths = coords[:, 2]
            positions = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1))))
            # The gauge of each channel, ending at the ends of the segment
            starts = np.maximum(positions - 0.5 * gauge_length, positions[0])
            stops = np.minimum(positions + 0.5 * gauge_length, positions[-1])
            # The largest distance from the free surface over the gauge is at one of
            # its ends or at a channel within it
            ends = np.maximum(np.abs(np.interp(starts, positions, depths) - fs_depth),
                              np.abs(np.interp(stops, positions, depths) - fs_depth))
            offsets = np.abs(depths - fs_depth)
            first = np.searchsorted(positions, starts, side='left')
            last = np.searchsorted(positions, stops, side='right')
            largest = np.array([max(end, offsets[i:j].max(initial=0.0))
                                for end, i, j in zip(ends, first, last)])
            weights[group_indices[segment]] = (largest <= fs_deviation).astype(float)
    return weights


def warn_free_surface_level(grid_coords: np.ndarray,
                            geometry_df: pd.DataFrame,
                            fs_mode: str = 'auto',
                            fs_level: float = 0.0,
                            fs_deviation: float = 1.0,
                            fs_factor: str = 'constant'):
    r"""
    Warn if the level of the free surface does not fit the receivers.

    A receiver above ``fs_level`` shows that the ground is higher than this level, as for
    a network at an elevation of 1000 m with the default level of 0. The grid points
    between them then count as points in the air and get no magnitude, and with
    ``fs_factor='constant'`` the receivers above the level get no free-surface factor. A
    :obj:`UserWarning` names these effects and the smallest value that ``fs_level`` needs.
    Another one is issued if ``fs_mode='on'`` finds no receiver at the free surface.
    Nothing else changes.

    Parameters
    ----------
    grid_coords : :obj:`numpy.ndarray`
        Array of grid coordinates [[xs1, ys1, zs1], [xs2, ys2, zs2], ...]
    geometry_df : :obj:`pandas.DataFrame`
        Geometry of the network, single or combined.
    fs_mode, fs_level, fs_deviation, fs_factor
        Parameters of the free surface, see :func:`compute_free_surface_coefficients`.
    """
    station_coords = geometry_df[['X', 'Y', 'Z']].to_numpy()
    depths, grid_depths, fs_depth = station_coords[:, 2], np.atleast_2d(grid_coords)[:, 2], -fs_level
    constant_factor = fs_mode != 'off' and fs_factor == 'constant'

    effects = []
    in_the_ground = (grid_depths < fs_depth) & (grid_depths >= depths.min())
    if in_the_ground.any():
        effects.append(f"{np.count_nonzero(in_the_ground)} of {len(grid_depths)} grid points count as points in the "
                       "air and get no magnitude")
    without_factor = constant_factor & (depths < fs_depth - fs_deviation)
    if fs_mode == 'auto' and 'Surface' in geometry_df.columns:
        without_factor &= geometry_df['Surface'].isna().to_numpy()
    if without_factor.any():
        effects.append(f"{np.count_nonzero(without_factor)} of {len(depths)} receivers get no free-surface factor")

    if effects:
        elevation = 0.0 - depths.min()
        warnings.warn(f"The highest receiver is at an elevation of {elevation:g} m, above the free surface level "
                      f"(fs_level = {fs_level:g} m): {', and '.join(effects)}. Set fs_level to the elevation of the "
                      f"ground, at least {elevation:g} m.", UserWarning, stacklevel=3)
    elif (constant_factor and fs_mode == 'on'
          and not _free_surface_depth_weights(station_coords, geometry_df, fs_depth, fs_deviation).any()):
        warnings.warn("fs_mode='on' changes nothing, because no receiver is at the free surface "
                      f"(fs_level = {fs_level:g} m).", UserWarning, stacklevel=3)


def _free_surface_receivers(station_coords: np.ndarray, geometry_df: Optional[pd.DataFrame], amps_type: Optional[str]):
    r"""
    What each receiver records, for :func:`free_surface_pulse_factors`.

    Returns the kind of every receiver, the unit tangent of its fiber, the two ends of
    its gauge relative to the channel, of shape (n_receivers, 2, 3), and its record. The
    gauge ends half the gauge length before and after the channel along the cable, at
    most at the ends of the cable segment, with the cable straight between the channels.
    The tangents and the ends are NaN for a station. The types of the data are those of
    the geometries in ``geometry_df``, or ``amps_type`` without a geometry.
    """
    kinds = np.full(len(station_coords), '3C', dtype=object)
    tangents = _das_fiber_tangents(station_coords, geometry_df)
    ends = np.full((len(station_coords), 2, 3), np.nan)
    data_types = np.full(len(station_coords), amps_type, dtype=object)
    if geometry_df is not None:
        if is_combined_geometry(geometry_df):
            sources = geometry_df.index.get_level_values('source')
            for geometry_name in get_geometry_names(geometry_df):
                data_types[sources == geometry_name] = recover_geometry(geometry_df, geometry_name).attrs.get('noise_type')
        else:
            data_types[:] = geometry_df.attrs.get('noise_type')
        if 'Components' in geometry_df.columns:
            kinds[(geometry_df['Components'] == 'Z').to_numpy()] = 'Z'
    records = np.full(len(station_coords), 'velocity', dtype=object)
    records[(data_types == 'displacement') | (data_types == 'strain')] = 'displacement'
    records[data_types == 'acceleration'] = 'acceleration'
    for group_indices, gauge_length in _das_groups_from_geometry(geometry_df):
        kinds[group_indices] = 'DAS'
        group_coords = station_coords[group_indices]
        for segment in _split_das_segments(group_coords):
            coords = group_coords[segment]
            positions = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1))))
            for end, offset in enumerate((-0.5 * gauge_length, 0.5 * gauge_length)):
                # np.interp gives the end of the segment beyond it
                points = np.stack([np.interp(positions + offset, positions, axis) for axis in coords.T], axis=1)
                ends[group_indices[segment], end] = points - coords
    return kinds, tangents, ends, records


def free_surface_pulse_factors(phase: str,
                               kinds,
                               p,
                               v_p: float,
                               v_s: float,
                               t_star,
                               corner_frequency,
                               depth,
                               gauge_ends=None,
                               tangents=None,
                               s_minus_p=None,
                               record='velocity',
                               weights=None,
                               p_surface=None) -> np.ndarray:
    r"""
    Free-surface factor of a plane wave with the pulse of an event, for pairs of a wave
    and a receiver.

    A plane P, SV or SH wave with the horizontal slowness :math:`p` reaches the free
    surface of a homogeneous half-space. The surface reflects P and SV as P and SV waves
    with the same :math:`p`, and SH as SH (:cite:t:`AkiRichards2002`, Section 5.2). The
    record of a receiver at the depth :math:`z` is the sum of the incident wave and of
    the reflected waves, which arrive later. Beyond the critical angle of SV, the
    reflected P wave decays with the depth, and the waves have complex amplitudes.

    The wavefront of an event is curved: its ray to the surface above a buried receiver
    is steeper than its ray to the receiver. With ``p_surface``, the reflected waves have
    the horizontal slowness of the ray to the surface, and only the incident wave at the
    receiver has that of the ray to the receiver, :math:`p`.

    The incident wave has the pulse of :func:`das_record_table`, with the corner
    frequency :math:`f_c` and the attenuation :math:`t^*`, as a record of the
    displacement, the particle velocity or the acceleration. A three-component station
    records the length of its vector, a vertical-component station its vertical
    component, and a DAS channel the motion along its fiber at one end of its gauge minus
    that at the other end.

    The factor is the peak of the record divided by the peak of the record of the
    incident wave alone. Both are the peaks in the window of the phase, from
    :math:`T_d/2` before the incident wave arrives to :math:`5T_d/2` after it, with the
    duration :math:`T_d = \max(1/f_c, \pi t^*)` of the pulse. The window of P ends at
    most :math:`T_d/2` before S arrives, but at least :math:`T_d/2` after P. A reflected
    wave that arrives more than :math:`3T_d` after the incident wave, or that decays
    over more than :math:`4T_d` before it reaches the receiver, is left out. Without a
    reflected wave, the factor is 1.

    The factors are within 2 % of a Fourier synthesis of these waves. The function uses
    tables of the pulse for :math:`f_c t^*` from :math:`10^{-3}` to :math:`10^3`; outside
    them, it takes the nearest value. Numba compiles it at the first run, which takes
    some seconds.

    Parameters
    ----------
    phase : :obj:`str`
        Phase of the incident wave, ``'P'``, ``'SV'`` or ``'SH'``.
    kinds : :obj:`str` or array_like
        Kind of every receiver, ``'3C'``, ``'Z'`` or ``'DAS'``.
    p : array_like
        Horizontal slowness of every pair (s/m), of shape (n,), or the slownesses of a
        mean over the angles of incidence, of shape (n, m): the factor is then the ratio
        of the mean peaks.
    v_p, v_s : :obj:`float`
        P- and S-wave velocities of the half-space (m/s).
    t_star : :obj:`float` or array_like
        Attenuation :math:`t^*` along the ray of every pair (s).
    corner_frequency : :obj:`float` or array_like
        Corner frequency :math:`f_c` of the event (Hz).
    depth : :obj:`float` or array_like
        Depth of every receiver below the free surface (m), at least 0.
    gauge_ends : array_like, optional
        For DAS channels, the horizontal distance of the two ends of the gauge from the
        channel along the horizontal direction of propagation, and their depths below the
        free surface (m), of shape (n, 2, 2).
    tangents : array_like, optional
        For DAS channels, the components of the unit tangent of the fiber along the
        horizontal direction of propagation, across it and along the vertical, positive
        down, of shape (n, 3).
    s_minus_p : :obj:`float` or array_like, optional
        Time between the arrivals of P and S (s), for the window of P. If ``None``, the
        window does not depend on S.
    record : :obj:`str` or array_like, optional, default: ``'velocity'``
        Record of every receiver, ``'displacement'``, ``'velocity'`` or
        ``'acceleration'``.
    weights : array_like, optional
        Weights of the slownesses of a mean, of the shape of ``p``. If ``None``, equal
        weights.
    p_surface : array_like, optional
        Horizontal slownesses of the same rays at the free surface above the receiver
        (s/m), of the shape of ``p``. If ``None``, those of ``p``.

    Returns
    -------
    factors : :obj:`numpy.ndarray`
        Free-surface factors, of shape (n,). 1 where the receiver records nothing of the
        incident wave, and 0 where the reflected waves cancel it.

    Raises
    ------
    ValueError
        If ``phase``, ``kinds`` or ``record`` is not one of the supported values, or if a
        slowness, :math:`t^*` or a corner frequency is not valid.
    """
    # Numba is needed only here
    from pynetdesign.modelling import _free_surface_kernel as kernel

    phase = normalize_wave_mode(phase)
    if phase not in ("P", "SV", "SH"):
        raise ValueError("Free surface phases must be P, SV, or SH.")
    p = np.array(p, dtype=float, ndmin=1, order='C')
    if p.ndim == 1:
        p = p[:, np.newaxis]
    p_surface = p if p_surface is None else np.array(np.reshape(p_surface, p.shape), dtype=float, order='C')
    n = len(p)
    if n == 0:
        return np.empty(0)

    def column(values, shape=()):
        # A new array: a read-only one would compile the kernel once more
        return np.array(np.broadcast_to(np.asarray(values, dtype=float), (n, *shape)), order='C')

    def codes(values, names, what):
        values = np.broadcast_to(np.asarray(values, dtype=object), (n,))
        result = np.select([values == name for name in names], range(len(names)), -1).astype(np.int64)
        if np.any(result < 0):
            raise ValueError(f"{what} must be one of {names}.")
        return result

    kinds = codes(kinds, ("3C", "Z", "DAS"), "The kind of a receiver")
    records = codes(record, FS_RECORDS, "The record of a receiver")
    t_star, corner_frequency = column(t_star), column(corner_frequency)
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(p_surface))
            and np.all((t_star >= 0) & np.isfinite(t_star))
            and np.all((corner_frequency > 0) & np.isfinite(corner_frequency))):
        raise ValueError("The slowness must be finite, t* finite and not negative, and the corner frequency finite "
                         "and positive.")

    # The tables of the pulse on both sides of x = f_c t*. Outside the tables, t* grows or
    # f_c falls to their nearest x
    grid = np.log10(kernel.PULSE_X)
    t_star = np.maximum(t_star, kernel.PULSE_X[0] / corner_frequency)
    x = np.minimum(corner_frequency * t_star, kernel.PULSE_X[-1])
    position = np.clip((np.log10(x) - grid[0]) / (grid[1] - grid[0]), 0.0, grid.size - 1.0)
    node = np.minimum(np.floor(position).astype(np.int64), grid.size - 2)
    keys, rows = np.unique(np.stack([node, node + 1], axis=1) + grid.size * records[:, np.newaxis],
                           return_inverse=True)
    # Only SV has evanescent waves
    tables = kernel.pulse_tables(keys % grid.size, [FS_RECORDS[key // grid.size] for key in keys], phase == "SV")

    peaks = np.empty((n, 2))
    kernel.record_peaks(("P", "SV", "SH").index(phase), kinds, p, p_surface,
                        column(1.0 if weights is None else weights, p.shape[1:]), float(v_p), float(v_s), t_star, x,
                        column(depth), column(0.0 if gauge_ends is None else gauge_ends, (2, 2)),
                        column(0.0 if tangents is None else tangents, (3,)),
                        column(np.inf if s_minus_p is None else s_minus_p), FS_REFERENCE_FREQUENCY,
                        rows.reshape(n, 2).astype(np.int64), position - node, tables, peaks)
    # Where the two ends of a gauge move together, only a rounding error of the pulse is left
    # of the incident wave: the channel records nothing of it
    largest = np.maximum.reduceat(np.abs(tables[0]), tables[1][:, 0])[rows.reshape(n, 2)[:, 0]]
    with np.errstate(divide='ignore', invalid='ignore'):
        factors = np.where(peaks[:, 1] > 1e-12 * largest, peaks[:, 0] / peaks[:, 1], 1.0)
    # The rounding error of waves that cancel, as P at grazing incidence at the surface
    factors[factors < 1e-12] = 0.0
    return factors


def _sv_mean_angles(angle: np.ndarray, half_width: np.ndarray, critical: float):
    r"""
    Angles of incidence and weights of the means of SV over the angles within
    ``half_width`` of ``angle``, from 0 to 90 degrees, of shape (n, FS_SV_MEAN_NODES);
    all angles in radians.

    The nodes are those of Gauss and Legendre. Where the critical angle lies inside, they
    are split there, where the factor has a cusp, in proportion to the widths of the two
    sides, with at least two nodes on each side.
    """
    low, high = np.maximum(angle - half_width, 0.0), np.minimum(angle + half_width, 0.5 * np.pi)
    inside = (low < critical) & (critical < high)
    middle = np.where(inside, critical, high)
    n_low = np.clip(np.rint(FS_SV_MEAN_NODES * (middle - low) / (high - low)), 2, FS_SV_MEAN_NODES - 2)
    n_low = np.where(inside, n_low, FS_SV_MEAN_NODES).astype(int)
    angles, weights = np.empty((2, len(angle), FS_SV_MEAN_NODES))
    for count in np.unique(n_low):
        rows = np.flatnonzero(n_low == count)
        for start, stop, columns in ((low, middle, np.arange(count)),
                                     (middle, high, np.arange(count, FS_SV_MEAN_NODES))):
            if columns.size:
                nodes, node_weights = np.polynomial.legendre.leggauss(columns.size)
                half = 0.5 * (stop - start)[rows, np.newaxis]
                angles[np.ix_(rows, columns)] = start[rows, np.newaxis] + half * (1.0 + nodes)
                weights[np.ix_(rows, columns)] = half * node_weights
    return angles, weights


class _PlaneWaveCoefficients:
    r"""
    Free surface coefficients with the plane-wave factor, see
    :func:`compute_free_surface_coefficients`.

    ``coefficients(phase, corner_frequency)`` gives the coefficients of a phase for a
    corner frequency (Hz), or for an array of corner frequencies of the shape
    (n_grid_points, n_stations), as in the iteration of :func:`solve_threshold_moment`.
    For an array, the factor of each pair is interpolated linearly in :math:`\log f_c`
    between the nearest corner frequencies :math:`10^{k/16}` Hz, so that it changes
    continuously with the corner frequency. The last three factors of each pair are kept
    for the next steps of the iteration.
    """
    NODES_PER_DECADE = 16
    KEPT = 3
    # Pairs of a grid point and a receiver that are computed at a time
    CHUNK = 2**16

    def __init__(self, station_coords, grid_coords, surface_weights, fs_depth, geometry_df, v_p, v_s, t_star,
                 amps_type):
        self.station_coords, self.grid_coords = station_coords, grid_coords
        self.shape = (len(grid_coords), len(station_coords))
        self.v_p, self.v_s = v_p, v_s
        self.t_star = {phase: np.broadcast_to(values, self.shape) for phase, values in t_star.items()}
        self.kinds, self.tangents, offsets, self.records = _free_surface_receivers(station_coords, geometry_df,
                                                                                   amps_type)
        # A receiver with a Surface weight is at the free surface, whatever its depth. The
        # weight is NaN for a receiver without one
        self.weighted = ~np.isnan(surface_weights)
        self.weights = np.where(self.weighted, surface_weights, 1.0)
        depth = np.where(self.weighted, 0.0, station_coords[:, 2] - fs_depth)
        # The free surface cuts the gauge of a channel below it: an end above the surface
        # moves along the fiber to the surface. A receiver above the surface is at it
        ends = depth[:, np.newaxis] + offsets[:, :, 2]
        with np.errstate(divide='ignore', invalid='ignore'):
            offsets *= np.where((ends < 0.0) & (depth[:, np.newaxis] >= 0.0),
                                depth[:, np.newaxis] / (depth[:, np.newaxis] - ends), 1.0)[:, :, np.newaxis]
        self.end_offsets = offsets[:, :, :2]
        self.end_depths = np.maximum(depth[:, np.newaxis] + offsets[:, :, 2], 0.0)
        self.depths = np.maximum(depth, 0.0)
        self.kept = {}

    def __call__(self, phase, corner_frequency=None):
        corner_frequency = 100.0 if corner_frequency is None else corner_frequency
        size = self.shape[0] * self.shape[1]
        if np.ndim(corner_frequency) == 0:
            factors = self._factors(phase, np.arange(size), float(corner_frequency))
        else:
            corner_frequency = np.broadcast_to(corner_frequency, self.shape).ravel()
            factors = np.full(size, np.nan)
            pairs = np.flatnonzero(np.isfinite(corner_frequency) & (corner_frequency > 0))
            position = self.NODES_PER_DECADE * np.log10(corner_frequency[pairs])
            node = np.floor(position).astype(np.int64)
            factors[pairs] = ((node + 1 - position) * self._node_factors(phase, pairs, node)
                              + (position - node) * self._node_factors(phase, pairs, node + 1))
        coefficients = factors.reshape(self.shape) * self.weights + (1.0 - self.weights)
        # A receiver that records nothing of the phase has no threshold
        coefficients[coefficients == 0.0] = np.nan
        return coefficients

    def _node_factors(self, phase, pairs, nodes):
        r"""Factors of the pairs ``pairs``, indices of the flattened coefficients, for the corner frequencies
        :math:`10^{k/16}` Hz of the nodes ``nodes``."""
        if phase not in self.kept:
            size = self.shape[0] * self.shape[1]
            self.kept[phase] = (np.full((size, self.KEPT), np.iinfo(np.int32).min, dtype=np.int32),
                                np.zeros((size, self.KEPT), dtype=np.float32), np.zeros(size, dtype=np.int8))
        kept_nodes, kept_factors, oldest = self.kept[phase]
        match = kept_nodes[pairs] == nodes[:, np.newaxis]
        factors = kept_factors[pairs, match.argmax(axis=1)]
        missing = np.flatnonzero(~match.any(axis=1))
        for node in np.unique(nodes[missing]):
            rows = missing[nodes[missing] == node]
            # In single precision, as it is kept, so that the next step finds the same factor
            factors[rows] = self._factors(phase, pairs[rows], 10.0 ** (node / self.NODES_PER_DECADE))
            slot = oldest[pairs[rows]]
            kept_nodes[pairs[rows], slot] = node
            kept_factors[pairs[rows], slot] = factors[rows]
            oldest[pairs[rows]] = (slot + 1) % self.KEPT
        return factors.astype(float)

    def _factors(self, phase, pairs, corner_frequency):
        r"""Factors of the pairs ``pairs`` for one corner frequency (Hz)."""
        factors = np.ones(pairs.size)
        for first in range(0, pairs.size, self.CHUNK):
            grid, station = np.divmod(pairs[first:first + self.CHUNK], self.shape[1])
            rays = self.grid_coords[grid] - self.station_coords[station]
            # 1 for a ray that goes down to the receiver, and for a grid point at the receiver
            rows = np.flatnonzero(np.any(rays != 0.0, axis=1) & ((rays[:, 2] >= 0.0) | self.weighted[station]))
            factors[first + rows] = self._plane_wave_factors(phase, grid[rows], station[rows], rays[rows],
                                                             corner_frequency)
        return factors

    def _plane_wave_factors(self, phase, grid, station, rays, corner_frequency):
        r"""Plane-wave factors of the rays ``rays`` from the receivers ``station`` to the grid points ``grid``."""
        horizontal = np.hypot(rays[:, 0], rays[:, 1])
        distance = np.hypot(horizontal, rays[:, 2])
        # The reflected waves reach the surface first: the ray to the surface above a buried
        # receiver is steeper than the ray to the receiver
        height = np.abs(rays[:, 2])
        height_surface = height + self.depths[station]
        t_star = self.t_star[phase][grid, station]
        # The horizontal direction of propagation, towards the receiver, and the direction
        # across it, as in _polarization_vectors for a vertical ray
        slanted = horizontal > 1e-12 * distance
        along = np.tile([1.0, 0.0], (len(rays), 1))
        along[slanted] = -rays[slanted, :2] / horizontal[slanted, np.newaxis]
        across = np.stack([-along[:, 1], along[:, 0]], axis=1)
        fibers = self.tangents[station]
        tangents = np.stack([np.sum(along * fibers[:, :2], axis=1), np.sum(across * fibers[:, :2], axis=1),
                             fibers[:, 2]], axis=1)
        gauge_ends = np.stack([np.sum(along[:, np.newaxis] * self.end_offsets[station], axis=2),
                               self.end_depths[station]], axis=2)
        s_minus_p = weights = None
        if phase == 'SV':
            # Means over the angles of the Fresnel zone of the curved wavefront at the surface
            wavelength = self.v_s * np.maximum(1.0 / corner_frequency, np.pi * t_star)
            half_width = np.minimum(np.sqrt(wavelength / distance), np.radians(FS_SV_MEAN_LIMIT))
            angle, angle_surface = np.arctan2(horizontal, height), np.arctan2(horizontal, height_surface)
            angles, weights = _sv_mean_angles(angle_surface, half_width, np.arcsin(self.v_s / self.v_p))
            p_surface = np.sin(angles) / self.v_s
            p = np.sin(np.clip(angles + (angle - angle_surface)[:, np.newaxis], 0.0, 0.5 * np.pi)) / self.v_s
        elif phase == 'SH':
            p = horizontal / distance / self.v_s
            p_surface = horizontal / np.hypot(horizontal, height_surface) / self.v_s
        else:
            p = horizontal / distance / self.v_p
            p_surface = horizontal / np.hypot(horizontal, height_surface) / self.v_p
            s_minus_p = distance * (1.0 / self.v_s - 1.0 / self.v_p)
        return free_surface_pulse_factors(phase, self.kinds[station], p, self.v_p, self.v_s, t_star, corner_frequency,
                                          self.depths[station], gauge_ends, tangents, s_minus_p,
                                          record=self.records[station], weights=weights, p_surface=p_surface)


def compute_free_surface_coefficients(station_coords: np.ndarray,
                                      grid_coords: np.ndarray,
                                      station_coords_on_surface: np.ndarray = None,
                                      fs_mode: str = 'auto',
                                      fs_level: float = 0.0,
                                      fs_deviation: float = 1.0,
                                      geometry_df: Optional[pd.DataFrame] = None,
                                      fs_factor: str = 'constant',
                                      phases=("P", "SV", "SH"),
                                      v_p: float = None,
                                      v_s: float = None,
                                      t_star: dict = None,
                                      corner_frequency=None,
                                      amps_type: str = None,
                                      return_function: bool = False):
    r"""
    Compute free surface amplification coefficients for each phase, station and grid
    point.

    The coefficient is applied per station, so that a geometry combining surface
    receivers with receivers at depth is treated correctly. See Section
    :ref:`free_surface_boundary_condition` of the methodology.

    With ``fs_factor='constant'``, a receiver recording at the free surface sees an
    amplitude twice that of the incident wave, which is the exact amplification for
    normal or near-normal incidence. A DAS channel records the strain along the fiber,
    which the free surface doubles along a horizontal fiber, but not along a fiber that
    leaves the surface. A DAS channel is therefore on the free surface only if its cable
    stays within ``fs_deviation`` of the free surface level over the whole gauge length
    of the channel. The DAS channels and their gauge lengths come from ``geometry_df``.

    With ``fs_factor='plane_wave'``, every receiver gets the factor of a plane wave with
    the pulse of the event, at its depth below the free surface level
    (:func:`free_surface_pulse_factors`), for the record that its data measure: the
    displacement for displacement and strain data, the acceleration for acceleration data
    and the particle velocity otherwise. The incident wave has the angle of incidence of
    the straight ray to the receiver, and the reflected waves have that of the straight
    ray to the surface above the receiver. The factor of SV is the ratio of the mean peaks
    over the angles at the surface within :math:`\min(\sqrt{\lambda/R}, 20^\circ)` of that
    of the ray, with the wavelength :math:`\lambda` and the distance :math:`R`. A ray that
    goes down to the receiver, from a grid point above it, gets the factor 1. A receiver
    that records nothing of a phase, such as P at grazing incidence at the surface, gets
    the coefficient NaN.

    Parameters
    ----------
    station_coords : :obj:`numpy.ndarray`
        Array of station coordinates [[xr1, yr1, zr1], [xr2, yr2, zr2], ...]
    grid_coords : :obj:`numpy.ndarray`
        Array of grid coordinates [[xs1, ys1, zs1], [xs2, ys2, zs2], ...]
    station_coords_on_surface : :obj:`numpy.ndarray`, optional
        Per-station indicator of whether the station is on the free surface, as a
        1D array of the same length as the number of stations, with values in
        [0, 1]. Values between 0 and 1 act as a weighting factor between no
        amplification and full amplification. For a station with NaN, or if
        ``None``, the indicator is derived from the station depth.
    fs_mode : :obj:`str`, optional, default: ``'auto'``
        Free surface correction mode, can be ``'auto'``, ``'on'`` or ``'off'``.
        If ``'on'``, the correction is applied to stations close to the free
        surface irrespective of ``station_coords_on_surface``. If ``'off'``, the
        correction is never applied. If ``'auto'``, ``station_coords_on_surface``
        is used when available, otherwise stations are considered to be on the
        free surface when their Z coordinate deviates from the free surface level
        by no more than ``fs_deviation``; for a DAS channel, this must hold over
        its whole gauge length. With ``fs_factor='plane_wave'``, the factor follows
        from the depth of the receiver instead, and the weights of
        ``station_coords_on_surface`` blend no amplification with the factor at the
        free surface.
    fs_level : :obj:`float`, optional, default: 0.0
        Level of the free surface in metres above the reference level.
    fs_deviation : :obj:`float`, optional, default: 1.0
        Permitted deviation from the free surface level in metres, must be
        non-negative. Not used with ``fs_factor='plane_wave'``.
    geometry_df : :obj:`pandas.DataFrame`, optional
        Geometry with the rows of ``station_coords``, used to find the DAS channels
        and their gauge lengths, also in a combined geometry. If ``None``, every
        receiver is treated as a station. With ``fs_factor='plane_wave'``, it also
        gives the types of the data and the vertical-component stations.
    fs_factor : :obj:`str`, optional, default: ``'constant'``
        Free-surface factor, ``'constant'`` or ``'plane_wave'``. The velocities,
        :math:`t^*`, the corner frequency and the type of the data are used only for
        ``'plane_wave'``. This option is experimental and may change in a later release.
    phases : sequence of :obj:`str`, optional, default: ``("P", "SV", "SH")``
        Phases to compute coefficients for, drawn from 'P', 'SV' and 'SH'.
    v_p, v_s : :obj:`float`, optional
        P- and S-wave velocities (m/s).
    t_star : :obj:`dict`, optional
        Attenuation :math:`t^*` along the rays of each phase (s), arrays of shape
        (n_grid_points, n_stations).
    corner_frequency : :obj:`float` or :obj:`numpy.ndarray`, optional, default: None (100 Hz)
        Corner frequency of the event (Hz), one value or an array of shape
        (n_grid_points, n_stations).
    amps_type : :obj:`str`, optional
        Type of the data without ``geometry_df``, such as ``'velocity'``.
    return_function : :obj:`bool`, optional, default: ``False``
        Return the function that gives the coefficients of a phase for a corner
        frequency, instead of the coefficients.

    Returns
    -------
    fs_coef : :obj:`dict` or callable
        Mapping from phase name to an array of coefficients of shape
        (n_grid_points, n_stations), or the function
        ``fs_coef(phase, corner_frequency)`` with ``return_function=True``.

    Raises
    ------
    ValueError
        If ``fs_level`` is not a scalar, ``fs_deviation`` is negative,
        ``station_coords_on_surface`` has the wrong shape or values outside
        [0, 1], ``geometry_df`` and ``station_coords`` differ in the number of
        receivers, ``fs_mode``, ``fs_factor`` or a phase is not one of the supported
        values, or ``fs_factor='plane_wave'`` lacks the velocities or :math:`t^*`.

    Notes
    -----
    The free surface level is negated internally to match the convention that Z
    increases downwards.
    """
    if station_coords.ndim == 1 and station_coords.size == 3:
        station_coords = station_coords[np.newaxis, :]
    if grid_coords.ndim == 1 and grid_coords.size == 3:
        grid_coords = grid_coords[np.newaxis, :]

    n_stations = station_coords.shape[0]
    n_grid_points = grid_coords.shape[0]

    # Negate the free surface level to match the downward-positive Z convention
    if np.ndim(fs_level) != 0:
        raise ValueError("Free surface level must be a scalar.")
    fs_depth = -fs_level

    if fs_deviation < 0:
        raise ValueError("Free surface level deviation must be non-negative.")

    # Check and normalize the optional per-station weights, NaN for a station without one
    surface_weights = np.full(n_stations, np.nan)
    if station_coords_on_surface is not None:
        station_coords_on_surface = np.asarray(station_coords_on_surface)
        if station_coords_on_surface.ndim != 1 or station_coords_on_surface.shape[0] != n_stations:
            raise ValueError("station_coords_on_surface must be a 1D array with the same length as the number of stations.")
        surface_weights = station_coords_on_surface.astype(float, copy=False)
        if np.any((surface_weights < 0) | (surface_weights > 1)):
            raise ValueError("station_coords_on_surface must contain only values in the range [0, 1].")

    if geometry_df is not None and len(geometry_df) != n_stations:
        raise ValueError("Geometry and station coordinates must have the same number of stations.")

    phases = tuple(dict.fromkeys(normalize_wave_mode(phase) for phase in phases))
    if any(phase not in ("P", "SV", "SH") for phase in phases):
        raise ValueError("Free surface phases must be P, SV, or SH.")

    if normalize_fs_factor(fs_factor) == 'plane_wave' and fs_mode in ('auto', 'on'):
        if v_p is None or v_s is None or not v_p > v_s > 0:
            raise ValueError("fs_factor='plane_wave' needs the P- and S-wave velocities, v_p > v_s > 0.")
        if t_star is None or any(phase not in t_star for phase in phases):
            raise ValueError("fs_factor='plane_wave' needs t_star of every phase.")
        coefficients = _PlaneWaveCoefficients(station_coords, grid_coords,
                                              surface_weights if fs_mode == 'auto' else np.full(n_stations, np.nan),
                                              fs_depth, geometry_df, v_p, v_s, t_star, amps_type)
        if return_function:
            return coefficients
        return {phase: coefficients(phase, corner_frequency) for phase in phases}

    # Simple free-surface approximation: amplitudes are doubled at the surface
    full_fs_coef = 2.0

    # Decide how much of the full amplification applies to each station
    if fs_mode == 'auto':
        surface_weights = np.where(np.isnan(surface_weights),
                                   _free_surface_depth_weights(station_coords, geometry_df, fs_depth, fs_deviation),
                                   surface_weights)
    elif fs_mode == 'on':
        surface_weights = _free_surface_depth_weights(station_coords, geometry_df, fs_depth, fs_deviation)
    elif fs_mode == 'off':
        surface_weights = np.zeros(n_stations, dtype=float)
    else:
        raise ValueError("Invalid free surface mode. Must be 'auto', 'on', or 'off'.")

    # Interpolate between no amplification (1.0) and full amplification
    fs_coef = np.broadcast_to(
        1.0 + (full_fs_coef - 1.0) * surface_weights[np.newaxis, :],
        (n_grid_points, n_stations)
    ).astype(float, copy=True)

    # The same coefficients are used for every phase and corner frequency
    if return_function:
        return lambda phase, corner_frequency=None: fs_coef
    return {phase: fs_coef for phase in phases}


def _unit_vectors(vectors: np.ndarray) -> np.ndarray:
    r"""Normalize vectors along the last axis, leaving zero-length rows as NaN."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        return vectors / norms


def _station_reference_vectors(station_coords: np.ndarray) -> np.ndarray:
    r"""
    Estimate the local cable tangent at each channel from its neighbours.

    Where the geometry has several cables (:func:`_split_das_segments`), only the
    channels of the same cable give the tangent, not the jump between two cables.
    """
    if len(station_coords) < 2:
        raise ValueError("There must be at least two stations.")

    vectors = _neighbour_vectors(station_coords)
    segments = _split_das_segments(station_coords)
    if len(segments) > 1:
        for segment in segments:
            if len(segment) > 1:
                vectors[segment] = _neighbour_vectors(station_coords[segment])
    return vectors


def _neighbour_vectors(station_coords: np.ndarray) -> np.ndarray:
    r"""
    Vector from each channel to the next one, or from the previous one to it.

    The forward difference to the next channel is used by default. Where the cable
    turns by more than 30 degrees, or where the forward step exceeds ten times the
    backward step, the backward difference is used instead, so that a channel at a
    kink or at the end of a segment still receives a sensible tangent.
    """
    station_vectors = np.diff(station_coords, axis=0)
    cn_vectors = np.vstack([station_vectors, station_vectors[-1]])
    cp_vectors = np.vstack([station_vectors[0], station_vectors])

    eps = 1e-12
    cn_distances = np.linalg.norm(cn_vectors, axis=1) + eps
    cp_distances = np.linalg.norm(cp_vectors, axis=1) + eps

    cos_vals = np.sum(cn_vectors * cp_vectors, axis=1) / (cn_distances * cp_distances)
    cos_vals = np.clip(cos_vals, -1.0, 1.0)
    angles_cn_cp = np.arccos(cos_vals)
    use_cp = (angles_cn_cp > np.radians(30)) | (cn_distances > 10 * cp_distances)
    return np.where(use_cp[:, np.newaxis], cp_vectors, cn_vectors)


def _polarization_vectors(ray_vectors: np.ndarray, phase: str) -> np.ndarray:
    r"""
    Arriving polarization unit vectors for a phase.

    P is polarized along the ray, SH horizontally and perpendicular to the vertical
    ray plane, and SV perpendicular to both. For a vertical ray the SH direction is
    degenerate, so a stable horizontal fallback basis is used instead.
    """
    phase = normalize_wave_mode(phase)
    n = _unit_vectors(ray_vectors)
    if phase == "P":
        return n

    vertical = np.array([0.0, 0.0, 1.0])
    sh = np.cross(vertical, n)
    sh_norm = np.linalg.norm(sh, axis=-1)

    fallback_x = np.cross(np.array([1.0, 0.0, 0.0]), n)
    fallback_y = np.cross(np.array([0.0, 1.0, 0.0]), n)
    fallback_x_norm = np.linalg.norm(fallback_x, axis=-1)
    fallback = np.where((fallback_x_norm > 1e-12)[..., np.newaxis], fallback_x, fallback_y)
    sh = np.where((sh_norm > 1e-12)[..., np.newaxis], sh, fallback)
    sh = _unit_vectors(sh)

    if phase == "SH":
        return sh
    if phase == "SV":
        return _unit_vectors(np.cross(sh, n))

    raise ValueError("Polarization vectors are defined only for P, SV, and SH.")


def _validate_station_components(components) -> pd.Series:
    r"""Validate a ``Components`` column, filling missing entries with ``'3C'``."""
    component_series = pd.Series(components).dropna()
    invalid_components = sorted(set(component_series).difference({'3C', 'Z'}))
    if invalid_components:
        raise ValueError(
            "Components values must be either '3C' or 'Z'. "
            f"Invalid values: {', '.join(invalid_components)}"
        )
    return pd.Series(components).fillna('3C')


def geometry_requires_receiver_projection(geometry_df: Optional[pd.DataFrame]) -> bool:
    r"""
    Return whether a geometry needs receiver-component projection.

    A DAS geometry, identified by the presence of a gauge length, always requires
    projection onto the local cable tangent. A station geometry requires projection
    only if at least one station records a single vertical component. A combined
    geometry requires projection if one of its geometries does.

    Parameters
    ----------
    geometry_df : :obj:`pandas.DataFrame` or ``None``
        Geometry DataFrame, single or combined.

    Returns
    -------
    required : :obj:`bool`
        Whether projection is required.
    """
    if geometry_df is None:
        return False
    if is_combined_geometry(geometry_df):
        return any(geometry_requires_receiver_projection(recover_geometry(geometry_df, geometry_name))
                   for geometry_name in get_geometry_names(geometry_df))
    if geometry_df.attrs.get('gauge_length') is not None:
        return True
    if 'Components' not in geometry_df.columns:
        return False
    components = _validate_station_components(geometry_df['Components'])
    return bool((components == 'Z').any())


def get_phase_station_directionality(station_coords: np.ndarray,
                                     grid_coords: np.ndarray,
                                     phases=("P", "SV", "SH"),
                                     geometry_df: Optional[pd.DataFrame] = None,
                                     force_tangent: bool = False,
                                     strict_nan_check: bool = False,
                                     return_fiber_cosines: bool = False):
    r"""
    Derive receiver projection coefficients for P, SV and SH polarizations.

    The recorded amplitude of a phase is the projection of its arriving
    polarization onto the direction the receiver is sensitive to. For a phase
    :math:`\phi` the correction applied to the minimum detectable amplitude is

    .. math::
        C_{\phi} = \frac{1}{\left| \mathbf{d} \cdot \mathbf{e}_{\phi} \right|},

    where :math:`\mathbf{e}_{\phi}` is the arriving polarization and
    :math:`\mathbf{d}` is the local cable tangent for DAS, or the vertical axis for
    a single-component station. Three-component stations record the full vector and
    therefore use a coefficient of one.

    Parameters
    ----------
    station_coords : :obj:`numpy.ndarray`
        Array of station coordinates [[xr1, yr1, zr1], [xr2, yr2, zr2], ...]
    grid_coords : :obj:`numpy.ndarray`
        Array of grid coordinates [[xs1, ys1, zs1], [xs2, ys2, zs2], ...]
    phases : sequence of :obj:`str`, optional, default: ``("P", "SV", "SH")``
        Phases to compute coefficients for. Must be drawn from 'P', 'SV' and 'SH'.
    geometry_df : :obj:`pandas.DataFrame`, optional
        Geometry DataFrame, used to detect a DAS geometry from its gauge length and
        to read a ``Components`` column for station geometries. Each geometry of a
        combined geometry gets the coefficients that it gets alone. If ``None``,
        projection onto the local tangent is used.
    force_tangent : :obj:`bool`, optional, default: ``False``
        Force projection onto the local tangent even when ``geometry_df`` describes
        a station geometry.
    strict_nan_check : :obj:`bool`, optional, default: ``False``
        Flag to check whether NaN values appear in the result.
    return_fiber_cosines : :obj:`bool`, optional, default: ``False``
        Also return the cosine of the angle between the ray and the fiber of every
        DAS channel, for its gauge response (:func:`das_record_response`).

    Returns
    -------
    coefficients : :obj:`dict`
        Mapping from phase name to an array of coefficients of shape
        (n_grid_points, n_stations).
    fiber_cosines : :obj:`numpy.ndarray`
        Only with ``return_fiber_cosines=True``: the cosine
        :math:`|\mathbf{n} \cdot \boldsymbol{\tau}|` of the ray direction
        :math:`\mathbf{n}` and the fiber tangent :math:`\boldsymbol{\tau}`, of shape
        (n_grid_points, n_stations), with the tangents from the channels of each DAS
        geometry, and NaN for the stations. With straight rays, it is the same for
        every phase.

    Raises
    ------
    ValueError
        If a requested phase is not P, SV or SH, if the geometry and station
        coordinates disagree in length, or if a DAS geometry also carries a
        ``Components`` column.
    RuntimeError
        If ``strict_nan_check`` is True and NaN appears in the result.

    Notes
    -----
    A vanishing projection means the phase cannot be recorded at all, for example
    SH on a vertical cable, and yields NaN so that the phase is excluded rather
    than reported as infinitely detectable.

    Straight rays between each station and each grid point are assumed, which is
    exact in a homogeneous medium.
    """
    station_coords = np.asarray(station_coords, dtype=float)
    grid_coords = np.asarray(grid_coords, dtype=float)
    if station_coords.ndim == 1 and station_coords.size == 3:
        station_coords = station_coords[np.newaxis, :]
    if grid_coords.ndim == 1 and grid_coords.size == 3:
        grid_coords = grid_coords[np.newaxis, :]

    phases = tuple(dict.fromkeys(normalize_wave_mode(phase) for phase in phases))
    if any(phase not in ("P", "SV", "SH") for phase in phases):
        raise ValueError("Directionality phases must be P, SV, or SH.")

    use_tangent_projection = force_tangent or geometry_df is None
    components = None
    if geometry_df is not None:
        if len(geometry_df) != len(station_coords):
            raise ValueError("Geometry and station coordinates must have the same number of stations.")
        # Each geometry of a combined geometry gets the coefficients that it gets alone
        if is_combined_geometry(geometry_df):
            sources = geometry_df.index.get_level_values('source')
            result = {phase: np.full((len(grid_coords), len(station_coords)), np.nan) for phase in phases}
            fiber_cosines = np.full((len(grid_coords), len(station_coords)), np.nan)
            for geometry_name in get_geometry_names(geometry_df):
                rows = np.nonzero(sources == geometry_name)[0]
                part = get_phase_station_directionality(station_coords[rows], grid_coords, phases=phases,
                                                        geometry_df=recover_geometry(geometry_df, geometry_name),
                                                        force_tangent=force_tangent,
                                                        strict_nan_check=strict_nan_check,
                                                        return_fiber_cosines=return_fiber_cosines)
                coefficients = part[0] if return_fiber_cosines else part
                for phase in phases:
                    result[phase][:, rows] = coefficients[phase]
                if return_fiber_cosines:
                    fiber_cosines[:, rows] = part[1]
            return (result, fiber_cosines) if return_fiber_cosines else result
        has_gauge_length = geometry_df.attrs.get('gauge_length') is not None
        has_components = 'Components' in geometry_df.columns
        if has_gauge_length:
            if has_components and geometry_df['Components'].notna().any():
                raise ValueError("Components column is only allowed for station geometries, not DAS geometries.")
            use_tangent_projection = True
        elif has_components:
            components = _validate_station_components(geometry_df['Components']).to_numpy()
        else:
            components = np.full(len(station_coords), '3C', dtype=object)

    if use_tangent_projection:
        reference_unit = _unit_vectors(_station_reference_vectors(station_coords))
    else:
        vertical_unit = np.array([0.0, 0.0, 1.0])

    # Straight rays from each station to each grid point
    ray_vectors = grid_coords[:, np.newaxis, :] - station_coords[np.newaxis, :, :]

    result = {}
    for phase in phases:
        polarization = _polarization_vectors(ray_vectors, phase)
        if use_tangent_projection:
            projection = np.abs(
                np.sum(polarization * reference_unit[np.newaxis, :, :], axis=2)
            )
            projection[np.isclose(projection, 0.0)] = np.nan
            result[phase] = 1.0 / projection
        else:
            coefficients = np.ones(polarization.shape[:2], dtype=float)
            z_mask = components == 'Z'
            if np.any(z_mask):
                projection = np.abs(
                    np.sum(polarization[:, z_mask, :] * vertical_unit, axis=2)
                )
                projection[np.isclose(projection, 0.0)] = np.nan
                coefficients[:, z_mask] = 1.0 / projection
            result[phase] = coefficients

    if strict_nan_check:
        if any(np.any(np.isnan(values)) for values in result.values()):
            current_function = inspect.currentframe().f_code.co_name
            raise RuntimeError(
                f"NaN values detected while computing directionality coefficients in {current_function}."
            )

    if return_fiber_cosines:
        fiber_tangents = _das_fiber_tangents(station_coords, geometry_df)
        fiber_cosines = np.abs(np.sum(_unit_vectors(ray_vectors) * fiber_tangents[np.newaxis, :, :], axis=2))
        return result, fiber_cosines
    return result


def get_ray_station_directionality(station_coords: np.ndarray,
                                   grid_coords: np.ndarray,
                                   strict_nan_check: bool = False):
    r"""
    Derive directionality coefficients for P and S waves along a cable.

    .. deprecated::
        Use :func:`get_phase_station_directionality`, which resolves SV and SH
        separately and projects the actual polarization vectors.

    Parameters
    ----------
    station_coords : :obj:`numpy.ndarray`
        Array of station coordinates [[xr1, yr1, zr1], [xr2, yr2, zr2], ...]
    grid_coords : :obj:`numpy.ndarray`
        Array of grid coordinates [[xs1, ys1, zs1], [xs2, ys2, zs2], ...]
    strict_nan_check : :obj:`bool`, optional, default: ``False``
        Flag to check whether NaN values appear in the result.

    Returns
    -------
    dir_coef_p : :obj:`numpy.ndarray`
        Directionality coefficients for P waves, of shape (n_grid_points, n_stations)
    dir_coef_s : :obj:`numpy.ndarray`
        Directionality coefficients for SV waves, of shape (n_grid_points, n_stations)

    Notes
    -----
    Returns the P and SV coefficients of
    :func:`get_phase_station_directionality` with tangent projection forced. For a
    vertical cable these are the familiar :math:`1/|\cos\theta|` and
    :math:`1/|\sin\theta|`; for an inclined or curved cable they are the correct
    polarization projections rather than that approximation.
    """
    warnings.warn(
        "get_ray_station_directionality is deprecated; use "
        "get_phase_station_directionality, which resolves SV and SH separately.",
        DeprecationWarning,
        stacklevel=2,
    )
    coefficients = get_phase_station_directionality(
        station_coords=station_coords,
        grid_coords=grid_coords,
        phases=("P", "SV"),
        geometry_df=None,
        force_tangent=True,
        strict_nan_check=strict_nan_check,
    )
    return coefficients["P"], coefficients["SV"]


def das_gauge_lengths(geometry_df: Optional[pd.DataFrame], n_receivers: int) -> np.ndarray:
    r"""
    Gauge length of every receiver: that of its geometry for a DAS channel, NaN
    for a station. In a combined geometry, each DAS geometry has its own gauge
    length.

    Parameters
    ----------
    geometry_df : :obj:`pandas.DataFrame` or ``None``
        Geometry with the rows of the receivers, single or combined. Without it,
        every receiver is a station.
    n_receivers : :obj:`int`
        Number of receivers.

    Returns
    -------
    gauge_lengths : :obj:`numpy.ndarray`
        Gauge lengths (m), shape (n_receivers,).
    """
    gauge_lengths = np.full(n_receivers, np.nan)
    for group_indices, gauge_length in _das_groups_from_geometry(geometry_df):
        gauge_lengths[group_indices] = gauge_length
    return gauge_lengths


def _das_fiber_tangents(station_coords: np.ndarray, geometry_df: Optional[pd.DataFrame]) -> np.ndarray:
    r"""Unit fiber tangent of every DAS channel, from the channels of its own DAS geometry; NaN for a station."""
    tangents = np.full((len(station_coords), 3), np.nan)
    for group_indices, _ in _das_groups_from_geometry(geometry_df):
        tangents[group_indices] = _unit_vectors(_station_reference_vectors(station_coords[group_indices]))
    return tangents


def das_record_table(x=None, y=None) -> dict:
    r"""
    Computes the table of :func:`das_record_response`: the gauge response of a
    DAS channel for the pulse of an event, on a grid of :math:`x = f_c t^*` and
    :math:`y = L_g s / t^*`, for records of the displacement and of the particle
    velocity; and that of :func:`pulse_peak`: the peaks of the pulse at a station.

    With the time in units of :math:`t^*`, the displacement at the channel is the
    far-field pulse of the omega-squared source of :cite:t:`Brune1970` with the
    corner frequency :math:`x`, through the causal constant-:math:`Q` attenuation
    of :cite:t:`Futterman1962`:

    .. math::
        U(f) = \frac{1}{(1 + i f/x)^2}\,
               \exp\left(-\pi f + 2 i f \ln\frac{f}{f_N}\right),

    with the Nyquist frequency :math:`f_N` as the reference frequency of the
    dispersion. The particle velocity is :math:`V(f) = 2\pi i f\,U(f)`. A geophone
    along the fiber records :math:`w(t)`, the inverse transform of :math:`U(f)` or
    :math:`V(f)`, and the DAS channel records :math:`e(t) = w(t + y/2) - w(t - y/2)`,
    the inverse transform of the spectrum of :math:`w` times :math:`2i\sin(\pi f y)`.
    The gauge response is the ratio of the peaks, :math:`\max|e| / \max|w|`. The peaks
    of the pulse are those of the displacement, whose area :math:`U(0)` is 1, of the
    velocity and of the acceleration.

    The package keeps the table of the grid ``DAS_RECORD_X`` and ``DAS_RECORD_Y``
    in the file ``DAS_RECORD_TABLE_FILE``. This function computes it again, which
    takes about a minute.

    Parameters
    ----------
    x : array_like, optional, default: ``None`` (``DAS_RECORD_X``)
        Values of :math:`x = f_c t^*`.
    y : array_like, optional, default: ``None`` (``DAS_RECORD_Y``)
        Values of :math:`y = L_g s / t^*`.

    Returns
    -------
    table : :obj:`dict`
        ``'x'`` and ``'y'``; the gauge responses ``'displacement'`` and
        ``'velocity'`` of the two records, of shape (len(x), len(y)); and
        ``'pulse_peak'``, the peaks of the displacement, the velocity and the
        acceleration, of shape (3, len(x)).
    """
    x = np.asarray(DAS_RECORD_X if x is None else x, dtype=float)
    y = np.asarray(DAS_RECORD_Y if y is None else y, dtype=float)
    table = {"x": x, "y": y,
             "displacement": np.empty((len(x), len(y))), "velocity": np.empty((len(x), len(y))),
             "pulse_peak": np.empty((3, len(x)))}
    for i, corner in enumerate(x):
        # 40 samples in the shorter of the source and attenuation times, and
        # 20 e-folds of the decay of the source pulse, at least 300 t*
        dt = 1.0 / (40 * max(corner, 1.0 / np.pi))
        n = int(2 ** np.ceil(np.log2(max(20.0 / (2.0 * np.pi * corner), 300.0) / dt)))
        f = np.fft.rfftfreq(n, dt)
        # Causal attenuation: the lower frequencies arrive later
        with np.errstate(divide='ignore', invalid='ignore'):
            phase = np.where(f > 0, 2.0 * f * np.log(f / f[-1]), 0.0)
        displacement = 1.0 / (1.0 + 1j * f / corner) ** 2 * np.exp(-np.pi * f) * np.exp(1j * phase)
        for record, spectrum in (("displacement", displacement), ("velocity", 2j * np.pi * f * displacement)):
            peak = np.max(np.abs(np.fft.irfft(spectrum, n)))
            for j, gauge in enumerate(y):
                gauge_peak = np.max(np.abs(np.fft.irfft(spectrum * 2j * np.sin(np.pi * f * gauge), n)))
                table[record][i, j] = gauge_peak / peak
        table["pulse_peak"][:, i] = [np.max(np.abs(np.fft.irfft((2j * np.pi * f) ** k * displacement, n))) / dt
                                     for k in range(3)]
    return table


@lru_cache(maxsize=1)
def _pulse_peak_grid():
    r"""Logarithms of the grid and of the peaks of the pulse of the table of :func:`pulse_peak`."""
    with np.load(DAS_RECORD_TABLE_FILE) as table:
        return np.log10(table["x"]), np.log10(table["pulse_peak"])


def pulse_peak(corner_frequency, t_star, amps_type: str):
    r"""
    Peak of the record of a receiver for the pulse of an event whose displacement at
    the receiver has the area 1 m s.

    The area under the displacement pulse is the level :math:`\Omega_0` of the
    displacement spectrum at low frequencies, which gives the seismic moment. The noise
    level of a receiver, however, is an amplitude in time. An event whose record has the
    peak :math:`A` has the level :math:`\Omega_0 = A / P`, with the peak :math:`P` of this
    function (Section :ref:`event_pulse` of the methodology).

    The pulse is that of the omega-squared source with the corner frequency :math:`f_c`
    through a constant-:math:`Q` medium (:func:`das_record_table`). In units of
    :math:`t^*`, it depends only on :math:`x = f_c\,t^*`, and the function interpolates
    the table of the package linearly in the logarithms. Beyond the largest :math:`x`,
    only the attenuation shapes the pulse, and below the smallest one, only the source,
    except for the acceleration: the attenuation limits the peak of its start, which is
    proportional to :math:`1/t^*`.

    Parameters
    ----------
    corner_frequency : :obj:`float` or :obj:`numpy.ndarray`
        Corner frequency :math:`f_c` of the event (Hz).
    t_star : :obj:`float` or :obj:`numpy.ndarray`
        Attenuation :math:`t^*` along the ray (s); both broadcast.
    amps_type : :obj:`str`
        Type of the data, ``'displacement'``, ``'velocity'``, ``'acceleration'``,
        ``'strain rate'`` or ``'strain'``. A DAS channel takes the peak of a station
        along its fiber, the displacement for ``'strain'`` and the velocity for
        ``'strain rate'``, which its gauge response multiplies
        (:func:`das_record_response`).

    Returns
    -------
    peak : :obj:`float` or :obj:`numpy.ndarray`
        Peak of the record per m s of :math:`\Omega_0`: in 1/s for the displacement,
        1/s^2 for the velocity and 1/s^3 for the acceleration. NaN where :math:`t^*` is
        undefined.

    Raises
    ------
    ValueError
        If ``amps_type`` is not one of the supported types.
    """
    if amps_type not in RECORD_DERIVATIVES:
        raise ValueError(f"Unsupported amplitude type: {amps_type}")
    k = RECORD_DERIVATIVES[amps_type]
    corner_frequency, t_star = np.asarray(corner_frequency, dtype=float), np.asarray(t_star, dtype=float)
    grid_x, log_peaks = _pulse_peak_grid()
    with np.errstate(divide='ignore', invalid='ignore'):
        # t* at the smallest x of the table or above it
        inside = np.maximum(t_star, 10.0 ** grid_x[0] / corner_frequency)
        peak = 10.0 ** np.interp(np.log10(corner_frequency * inside), grid_x, log_peaks[k]) / inside ** (k + 1)
        if k == 2:
            peak = peak * inside / t_star
    return peak


@lru_cache(maxsize=1)
def _das_record_grid():
    r"""Logarithms of the grid and of the gauge responses of the table of :func:`das_record_response`."""
    with np.load(DAS_RECORD_TABLE_FILE) as table:
        return (np.log10(table["x"]), np.log10(table["y"]),
                {record: np.log10(table[record]) for record in ("displacement", "velocity")})


def _bilinear(grid_x, grid_y, values, x, y):
    r"""Bilinear interpolation of ``values`` on the grid at points inside it."""
    i = np.clip(np.searchsorted(grid_x, x, side='right') - 1, 0, len(grid_x) - 2)
    j = np.clip(np.searchsorted(grid_y, y, side='right') - 1, 0, len(grid_y) - 2)
    wx = (x - grid_x[i]) / (grid_x[i + 1] - grid_x[i])
    wy = (y - grid_y[j]) / (grid_y[j + 1] - grid_y[j])
    return ((1.0 - wx) * ((1.0 - wy) * values[i, j] + wy * values[i, j + 1])
            + wx * ((1.0 - wy) * values[i + 1, j] + wy * values[i + 1, j + 1]))


def das_record_response(corner_frequency, t_star, gauge_length, apparent_slowness,
                        record: str = 'velocity') -> np.ndarray:
    r"""
    Gauge response of a DAS channel, relative to a geophone along its fiber, for
    the pulse of an event.

    A DAS channel records the difference of the motion along the fiber between the
    two ends of its gauge (Section :ref:`das_strain_response` of the methodology).
    For the pulse of the omega-squared source through a constant-:math:`Q` medium,
    the records of the channel and of a geophone along the fiber depend only on

    .. math::
        x = f_c\,t^*, \qquad y = \frac{L_g\,s}{t^*},

    where :math:`f_c` is the corner frequency of the event, :math:`t^*` the
    attenuation along the ray, :math:`L_g` the gauge length and :math:`s` the
    apparent slowness along the fiber, :math:`|\mathbf n\cdot\boldsymbol\tau|/v`.
    The gauge response :math:`G` is the peak of the record of the channel over that
    of the geophone (:func:`das_record_table`). The function interpolates the table
    of the package linearly in :math:`\log x`, :math:`\log y` and :math:`\log G`.
    Outside the table, :math:`x` and :math:`y` take the values at its edge, with
    three exceptions. Below its smallest :math:`y`, the record of the channel is the
    derivative of the pulse, and :math:`G` is proportional to :math:`y`. Below its
    smallest :math:`x`, the displacement pulse is long, and :math:`G` of
    displacement records is proportional to :math:`x`. Beyond its largest
    :math:`y`, 30, which a channel reaches within :math:`Q L_g / 30` of the event
    in a homogeneous medium, the attenuation hardly changes :math:`G`, which then
    depends only on :math:`x\,y = f_c L_g\,s`. The function takes :math:`G` at
    :math:`x\,y / 30` and :math:`y = 30`, which is within 6 % of the value from the
    records.

    Parameters
    ----------
    corner_frequency : :obj:`float` or :obj:`numpy.ndarray`
        Corner frequency :math:`f_c` of the event (Hz).
    t_star : :obj:`float` or :obj:`numpy.ndarray`
        Attenuation :math:`t^*` along the ray (s), of the shape of
        ``apparent_slowness``.
    gauge_length : :obj:`numpy.ndarray`
        Gauge length of every receiver (m), NaN for a station, shape
        (n_receivers,); see :func:`das_gauge_lengths`.
    apparent_slowness : :obj:`numpy.ndarray`
        Apparent slowness along the fiber (s/m), shape
        (n_grid_points, n_receivers).
    record : :obj:`str`, optional, default: ``'velocity'``
        Record of the channel and of the geophone: ``'velocity'`` for strain-rate
        data, ``'displacement'`` for strain data.

    Returns
    -------
    gauge_response : :obj:`numpy.ndarray`
        Gauge response :math:`G`, shape (n_grid_points, n_receivers): 1 for a
        station; NaN where it is numerically zero (below :math:`10^{-8}`), for a
        wave perpendicular to the fiber, which moves the whole gauge together and
        which the channel cannot record, and where :math:`t^*` is undefined.

    Raises
    ------
    ValueError
        If ``record`` is not ``'velocity'`` or ``'displacement'``.
    """
    if record not in ("velocity", "displacement"):
        raise ValueError("Record must be 'velocity' or 'displacement'.")
    gauge_length = np.asarray(gauge_length, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        delay = gauge_length * np.asarray(apparent_slowness, dtype=float)
        # Beyond the largest y, G depends only on x y = f_c L_g s, which does not
        # contain t*: take it at the t* that gives the largest y
        t_star = np.maximum(np.asarray(t_star, dtype=float), delay / DAS_RECORD_Y[-1])
        log_x = np.log10(np.asarray(corner_frequency, dtype=float) * t_star)
        log_y = np.log10(delay / t_star)
    log_x, log_y = np.broadcast_arrays(log_x, log_y)
    station = np.broadcast_to(np.isnan(gauge_length), log_y.shape)
    gauge_response = np.where(station, 1.0, np.nan)
    channel = ~station & ~np.isnan(log_x) & ~np.isnan(log_y)
    grid_x, grid_y, log_gauge = _das_record_grid()
    x = np.clip(log_x[channel], grid_x[0], grid_x[-1])
    y = np.clip(log_y[channel], grid_y[0], grid_y[-1])
    # Below the smallest y, the record of the channel is the derivative of the
    # pulse: G is proportional to y
    log_g = _bilinear(grid_x, grid_y, log_gauge[record], x, y) + np.minimum(log_y[channel] - grid_y[0], 0.0)
    # Below the smallest x, the displacement pulse is long, and the gauge records
    # only its slope: G of displacement records is proportional to x
    if record == 'displacement':
        log_g = log_g + np.minimum(log_x[channel] - grid_x[0], 0.0)
    gauge = 10.0 ** log_g
    # A wave perpendicular to the fiber (y = 0, or numerically zero) does not
    # stretch the gauge
    gauge_response[channel] = np.where(gauge < 1e-8, np.nan, gauge)
    return gauge_response
