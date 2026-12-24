from typing import Union

import numpy as np

from pynetdesign.modelling.utils import (check_stress_drop, normalize_detection_phases, normalize_fs_factor,
                                         normalize_gd_mode, source_moment_tensor)

# Detection modes for the free surface correction
VALID_FS_MODES = ('auto', 'on', 'off')


def _with_default(name, default):
    r"""
    Attribute ``name`` whose default follows other parameters. The object keeps the value
    of the user, ``None`` if there is none, and ``default(parameters)`` stands for
    ``None``, so that the other parameters can change later.
    """
    def get_value(self):
        value = getattr(self, '_' + name)
        return default(self) if value is None else value

    def set_value(self, value):
        setattr(self, '_' + name, value)

    return property(get_value, set_value)


def _default_corner_frequency(parameters):
    r"""100 Hz, or ``None`` with a stress drop, whose corner frequencies follow the event."""
    return 100 if parameters.stress_drop is None else None


def _default_fs_mode(parameters):
    r"""``'auto'``, or the mode of the deprecated flag ``free_surface``."""
    if parameters.free_surface is None:
        return 'auto'
    return 'on' if parameters.free_surface else 'off'


class DetectionParameters:
    r"""
    Container for the parameters controlling event detection.

    Parameters
    ----------
    min_SNR_p : :obj:`float`
        Minimum signal-to-noise ratio required to detect a P wave on one receiver.
    min_SNR_s : :obj:`float`
        Minimum signal-to-noise ratio required to detect an S wave on one receiver.
    min_stations_p : :obj:`int`
        Minimum number of receivers on which the event must be detected with P waves.
        A geometry with its own number
        (:func:`~pynetdesign.modelling.io.set_parameters_geometry`) uses it instead,
        except in a combined geometry with ``gd_mode='single'``. One of
        ``min_stations_p`` and ``min_stations_s`` can be ``None``: a run whose detection
        needs its phase then uses 3.
    min_stations_s : :obj:`int`
        Minimum number of receivers on which the event must be detected with S waves,
        see ``min_stations_p``.
    f_p : :obj:`float`, optional
        Fixed frequency of the P wave (Hz), for a harmonic wave.
        If ``None``, the wave is the pulse of the event, with its corner frequency and
        the attenuation along the ray (Section :ref:`event_pulse` of the methodology).
    f_s : :obj:`float`, optional
        Fixed frequency of the S wave (Hz), as ``f_p``.
    f_p_corner : :obj:`float`, optional, default: ``None`` (100 Hz)
        Corner frequency of the P wave of the event (Hz).
        Stays ``None`` with ``stress_drop``.
    f_s_corner : :obj:`float`, optional, default: ``None`` (100 Hz)
        Corner frequency of the S wave of the event (Hz).
        Stays ``None`` with ``stress_drop``.
    fs_mode : :obj:`str`, optional, default: ``None`` (``'auto'``)
        Free surface correction mode, one of ``'auto'``, ``'on'`` or ``'off'``.
        In ``'auto'`` mode the correction is applied to receivers that are within
        ``fs_deviation`` of the free surface level, or according to the ``Surface``
        column of the geometry when present.
    fs_level : :obj:`float`, optional, default: ``None`` (0.0)
        Level of the free surface in metres above the reference level, which is the
        elevation of the ground. Grid points above it get no magnitude.
    fs_deviation : :obj:`float`, optional, default: ``None`` (1.0)
        Permitted deviation from the free surface level in metres. A DAS channel
        is on the free surface only if its cable stays within this deviation over
        the whole gauge length of the channel.
    free_surface : :obj:`bool`, optional
        Deprecated override kept for backward compatibility. ``True`` maps to
        ``fs_mode='on'`` and ``False`` to ``fs_mode='off'``. If ``None``, ``fs_mode``
        is used.
    stress_drop : :obj:`float`, optional
        Stress drop of the source (Pa). If given, the corner frequencies follow the
        magnitude of the event (Section :ref:`corner_frequency` of the methodology),
        and ``f_p_corner``, ``f_s_corner``, ``f_p`` and ``f_s`` must be ``None``.
        If ``None``, the corner frequencies are fixed.
    detection_phases : :obj:`str`, optional
        Phases that decide whether the event is detected, one of ``'P'``, ``'S'``,
        ``'P and S'`` (also ``'PS'``) or ``'P or S'``, among the phases of the wave
        mode of the run (Section :ref:`network_detectability` of the methodology).
        If ``None``, the phases of the wave mode, so that ``wave_mode='PS'`` uses
        ``'P and S'``.
    gd_mode : :obj:`str`, optional, default: ``'single'``
        Geometry detection mode of a combined geometry, one of ``'single'``, ``'any'``
        or ``'all'`` (Section :ref:`network_detectability` of the methodology). With
        ``'single'``, the receivers of all geometries form one network. With ``'any'``,
        at least one geometry must detect the event, and with ``'all'``, every geometry,
        each with its own numbers of receivers
        (:func:`~pynetdesign.modelling.io.set_parameters_geometry`) or else with
        ``min_stations_p`` and ``min_stations_s``. Without a combined geometry, the three
        modes give the same result.
    fs_factor : :obj:`str`, optional, default: ``'constant'``
        Free-surface factor, ``'constant'`` or ``'plane_wave'`` (Section
        :ref:`free_surface_boundary_condition` of the methodology). With ``'constant'``,
        a receiver at the free surface records twice the incident wave. With
        ``'plane_wave'``, every receiver gets the factor of a plane wave with the pulse of
        the event, for its depth and the angle of incidence, and ``fs_deviation`` is not
        used. This option is experimental and may change in a later release.
    source_mechanism : :obj:`str` or :obj:`dict`, optional, default: ``'unknown'``
        Source mechanism of the events (Section :ref:`radiation_pattern` of the
        methodology). With ``'unknown'`` (also ``None``), every receiver gets the average
        radiation over all orientations of the fault. A known mechanism is a dictionary
        whose names say what its numbers are: the angles ``strike``, ``dip`` and ``rake`` of
        a fault in degrees (the rake also as ``'normal'``, ``'reverse'``, ``'left-lateral'``
        or ``'right-lateral'``), or a moment tensor with the components ``Mrr``, ``Mtt``,
        ``Mpp``, ``Mrt``, ``Mrp`` and ``Mtp`` (up, south, east) or ``Mnn``, ``Mee``, ``Mdd``,
        ``Mne``, ``Mnd`` and ``Med`` (north, east, down); see
        :func:`~pynetdesign.modelling.utils.source_moment_tensor`. Every receiver then gets
        the radiation in the direction of its ray at the event.

    Notes
    -----
    The free surface correction is applied per receiver, so a geometry combining
    surface and downhole receivers is handled correctly. This differs from
    PyNetDesign 1.0.x, where ``free_surface=True`` amplified every receiver
    irrespective of its depth.
    """
    f_p_corner = _with_default('f_p_corner', _default_corner_frequency)
    f_s_corner = _with_default('f_s_corner', _default_corner_frequency)
    fs_mode = _with_default('fs_mode', _default_fs_mode)

    def __init__(self,
                 min_SNR_p: float,
                 min_SNR_s: float,
                 min_stations_p: int,
                 min_stations_s: int,
                 f_p: float=None,
                 f_s: float=None,
                 f_p_corner: float=None,
                 f_s_corner: float=None,
                 fs_mode: str=None,
                 fs_level: float=None,
                 fs_deviation: float=None,
                 free_surface: bool=None,
                 stress_drop: float=None,
                 detection_phases: str=None,
                 gd_mode: str='single',
                 fs_factor: str='constant',
                 source_mechanism: Union[str, dict]='unknown'):

        self.min_SNR_p = min_SNR_p
        self.min_SNR_s = min_SNR_s
        self.min_stations_p = min_stations_p
        self.min_stations_s = min_stations_s
        self.f_p = f_p
        self.f_s = f_s
        self.f_p_corner = f_p_corner
        self.f_s_corner = f_s_corner
        self.fs_mode = fs_mode
        self.fs_level = fs_level
        self.fs_deviation = fs_deviation
        self.free_surface = free_surface
        self.stress_drop = stress_drop
        self.detection_phases = detection_phases
        self.gd_mode = gd_mode
        self.fs_factor = fs_factor
        self.source_mechanism = source_mechanism

    def validate(self):

        if (self.min_SNR_p is None or self.min_SNR_s is None):
            raise ValueError("Minimum S/N ratio can not be None")

        if (self.min_stations_p is None and self.min_stations_s is None):
            raise ValueError("Minimum number of stations can not be None")

        if not (self.min_SNR_p > 0 and self.min_SNR_s > 0):
            raise ValueError("Minimum S/N ratios must be positive")

        if any(number is not None and not number > 0 for number in (self.min_stations_p, self.min_stations_s)):
            raise ValueError("Minimum number of stations must be positive")

        if self.f_p is not None:
            if self.f_p <= 0:
                raise ValueError("P-wave frequency must be positive")

        if self.f_s is not None:
            if self.f_s <= 0:
                raise ValueError("S-wave frequency must be positive")

        # With a stress drop, the corner frequencies follow the magnitude of the event
        check_stress_drop(self.stress_drop, f_p_corner=self.f_p_corner, f_s_corner=self.f_s_corner,
                          f_p=self.f_p, f_s=self.f_s)

        if self.f_p_corner is not None:
            if self.f_p_corner <= 0:
                raise ValueError("P-wave corner frequency must be positive")

        if self.f_s_corner is not None:
            if self.f_s_corner <= 0:
                raise ValueError("S-wave corner frequency must be positive")

        # The deprecated free_surface flag decides the mode if the user gives none
        if self.free_surface is not None and self.fs_mode != _default_fs_mode(self):
            raise ValueError("Provide either free_surface or fs_mode, not both")

        if not isinstance(self.fs_mode, str):
            raise ValueError("Free surface correction mode must be a string")
        elif self.fs_mode not in VALID_FS_MODES:
            raise ValueError(
                "Free surface correction mode must be one of the following: "
                + ", ".join(VALID_FS_MODES)
            )

        if self.fs_level is None:
            self.fs_level = 0.0
        elif np.ndim(self.fs_level) != 0:
            raise ValueError("Free surface level must be a scalar")

        if self.fs_deviation is None:
            self.fs_deviation = 1.0
        elif self.fs_deviation < 0:
            raise ValueError("Free surface level deviation must be non-negative")

        # Phases that decide the detection; whether the wave mode computes them
        # is checked in the run
        if self.detection_phases is not None:
            self.detection_phases = normalize_detection_phases(self.detection_phases)

        # Geometries of a combined geometry that must detect the event
        self.gd_mode = normalize_gd_mode(self.gd_mode)

        self.fs_factor = normalize_fs_factor(self.fs_factor)

        # Source mechanism: unknown, the angles of a fault or a moment tensor
        if source_moment_tensor(self.source_mechanism) is None:
            self.source_mechanism = 'unknown'
