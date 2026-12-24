.. _methodology:

===========
Methodology
===========

This chapter presents the theory behind PyNetDesign. It describes how the minimum
detectable moment magnitude of a microseismic event is evaluated for a network of
receivers in a homogeneous, isotropic and attenuating medium, separately for each
seismic phase and for each receiver type.

.. note::

   PyNetDesign models a homogeneous medium. The ray path between a source and a
   receiver is therefore a straight line, there are no interfaces and no transmission
   losses, and geometrical spreading is simply proportional to distance.

----

.. _spectral_conventions:

Spectral conventions and source-model assumption
================================================

We work with frequency in Hz, :math:`f`, and angular frequency :math:`\omega = 2\pi f`.

Let :math:`|U(f)|` denote the amplitude spectrum magnitude of **particle displacement** (projected onto the considered phase polarization) recorded at the receiver.
If the instrument measures particle velocity, the corresponding spectrum is

.. math::
   :label: velocity_displacement_relation

   |V(f)| = 2\pi f\,|U(f)|,

which follows from :math:`v(t)=\dot{u}(t)`.

For shear-dominated microseismic events we adopt the standard :math:`\omega^{-2}` source model :cite:p:`AkiRichards2002`. 
The source displacement spectrum is

.. math::

   \Omega_D(f)=
   \begin{cases}
   C_0 M_0, & f < f_c, \\
   C_0 M_0 \left(\dfrac{f_c}{f}\right)^2, & f \ge f_c,
   \end{cases}

where :math:`M_0` is seismic moment, :math:`f_c` is corner frequency, and :math:`C_0` contains radiation-pattern and medium constants.

We define

.. math::

   \Omega_0 \equiv C_0 M_0,

which is the low-frequency (plateau) level of the far-field source displacement spectrum.
This level gives the seismic moment.
Below the corner frequency, the source spectrum is approximately flat, :math:`\Omega_D(f) \approx \Omega_0`.

At zero frequency, the spectrum is the integral of the record over time, so :math:`\Omega_0` is the area under the displacement pulse.
The noise level of a receiver, in contrast, is an amplitude of its record in time.
Section :ref:`event_pulse` links the two.

----

.. _intrinsic_attenuation:

Intrinsic attenuation
=====================

The attenuation operator :math:`t^*` (known as global absorption factor :cite:p:`Cerveny2001`) is the path integral along the ray:

.. math::
    :label: tstar

    t^* = \int_R \frac{dr}{v(r)\,Q(r)},

For a homogeneous medium, where :math:`v` and :math:`Q` are constant along the
straight ray of length :math:`r`, Equation :eq:`tstar` reduces to

.. math::
    :label: tstar_homo

    t^* = \frac{r}{vQ}.

----

.. _peak_frequency:

Peak frequency
==============

The peak frequency of an observed signal is the frequency corresponding to the maximum amplitude in Fourier spectra of the particle velocity. 
As shown by :cite:t:`EisnerGeiEtAl2013`, the peak frequency can be determined for geophone recordings (i.e., particle velocity) from the global absorption factor :math:`t^*` only. 
The particle velocity is convenient mainly because most of the observations are carried out on instruments recording particle velocity (e.g., geophones or even broadband seismometers).

In Section :ref:`spectral_conventions` we have shown that the Fourier spectrum of particle displacement is flat at low frequencies with nonzero permanent displacement at the source :cite:p:`AkiRichards2002`. 
At higher frequencies, the source spectrum is limited by the rise and rupture times of an earthquake fault rupture. 
These limitations result in a sharp slope change of spectral power density of the particle displacement spectrum. 
This abrupt change in slope occurs at a corner frequency :math:`f_c`.
Hence, the peak of this positive function must occur for frequencies at or below the corner frequency :cite:p:`EisnerGeiEtAl2013`.

The peak frequency :math:`f_{\mathrm{peak}}` is the frequency of the maximum amplitude in the particle velocity spectra. 
Propagation attenuation modifies the observed spectrum through the global absorption factor :math:`t^*` (e.g., :cite:t:`Cerveny2001`, :cite:t:`EisnerGeiEtAl2013`):

.. math::

   |V(f)| \propto f\, e^{-\pi f t^*}.

Maximization of this expression for :math:`f < f_c` yields

.. math::
   :label: fpeak

   f_{\mathrm{peak}} = \frac{1}{\pi t^*},

where :math:`t^*` is evaluated according to Equation :eq:`tstar`.

.. note::

    Equation :eq:`fpeak` is only valid  for :math:`f < f_c`, i.e., when the source spectrum is approximately flat. 
    If not, the maximum occurs at the boundary :math:`f_{\mathrm{peak}}=f_c`.

Similarly, the peak amplitude for particle acceleration will occur at a frequency twice bigger than those for particle velocity, i.e., at :math:`f_{\mathrm{peak}}=2/(\pi t^*)`.

Taking into account Equation :eq:`tstar_homo`, in homogeneous medium the peak amplitude for particle velocity is

.. math::
    :label: fpeak_homo

    f_{\mathrm{peak}} = \frac{vQ}{\pi r},

where :math:`v` is the body wave velocity (P- or S-wave), :math:`Q` is the attenuation factor (P- or S-wave), and :math:`r` is the distance from a source to a receiver.
:func:`~pynetdesign.modelling.homo.calculate_fpeak` gives this frequency.
The detectable magnitudes do not need it, because the pulse of the event contains the attenuation (Section :ref:`event_pulse`).

----

.. _event_pulse:

Pulse of an event and its peak
==============================

An event radiates a pulse.
A receiver detects the event if the peak of its record reaches the detection amplitude (Section :ref:`detection_threshold`), but the seismic moment follows from the area under the displacement pulse, :math:`\Omega_0` (Section :ref:`spectral_conventions`).
For the same area, a short pulse is higher than a long one, so the link between the two is the shape of the pulse (figure below).

.. figure:: figures/event_pulse.*
   :name: fig_event_pulse
   :width: 100%
   :alt: Three panels. (a) The displacement pulses of two events with the same area: the pulse with a corner frequency of 40 Hz is short and high, that with 10 Hz is long and about three times lower. (b) The velocity of the two pulses: the peak of the 40 Hz pulse is about nine times that of the 10 Hz pulse, and only the 40 Hz pulse reaches the detection amplitude, a dashed line. (c) The peak P of the velocity against the corner frequency for a t* of 2 and 20 ms: it increases with the corner frequency along the line without attenuation, and stays constant where the attenuation limits it.

   The area and the peak of the pulse of an event.

   (a) The displacement at a receiver from two events of the same seismic moment, with corner frequencies of 10 and 40 Hz.
   The areas under the two pulses are equal, but the pulse of the higher corner frequency is shorter and higher.
   (b) The velocity of the same two pulses, which a geophone records, and its detection amplitude (dashed).
   The dots are the peaks.
   The geophone detects the event with the higher corner frequency only, although both have the same seismic moment.
   (c) The peak :math:`P` of the velocity for a displacement pulse with the area 1 m s, against the corner frequency.
   It increases with the corner frequency until the attenuation limits it: the longer :math:`t^*`, the earlier.

PyNetDesign takes the pulse of the :math:`\omega^{-2}` source of :cite:t:`Brune1970` with the corner frequency :math:`f_c`, through a medium with a constant :math:`Q`, with the causal attenuation of :cite:t:`Futterman1962`.
With the time dependence :math:`\exp(2\pi i f t)`, the spectrum of its displacement at the receiver is

.. math::
   :label: event_pulse_spectrum

   U(f) = \frac{\Omega_0}{(1 + i f/f_c)^2}\,
   \exp\!\left(-\pi f t^* + 2 i f t^* \ln\frac{f}{f_0}\right).

Its amplitude is the :math:`\omega^{-2}` source spectrum times the attenuation :math:`\exp(-\pi f t^*)` of Section :ref:`peak_frequency`.
Its phase makes the pulse causal: the lower frequencies arrive later.
The reference frequency :math:`f_0` only shifts the pulse in time.
The spectra of the velocity and of the acceleration are :math:`2\pi i f\,U(f)` and :math:`(2\pi i f)^2\,U(f)`.

The peak of the record :math:`w(t)` of a receiver, which is the displacement, the velocity or the acceleration as the type of its data, is proportional to :math:`\Omega_0`:

.. math::
   :label: pulse_peak

   \max_t |w(t)| = P\,\Omega_0.

:math:`P` depends on the type of the data, on :math:`f_c` and on :math:`t^*`.
In units of :math:`t^*`, it depends only on :math:`x = f_c t^*`, so one table serves every medium, event and distance.
The package keeps this table and interpolates it (:func:`~pynetdesign.modelling.utils.pulse_peak`).
Where the attenuation is weak, the source shapes the pulse, and :math:`P` is :math:`2\pi f_c/e` for the displacement and :math:`(2\pi f_c)^2` for the velocity.
Where it is strong, the corner frequency no longer matters, and :math:`P` is proportional to :math:`1/t^*`, :math:`1/t^{*2}` and :math:`1/t^{*3}` for the displacement, the velocity and the acceleration.

An event whose record has the peak :math:`A` thus has the level

.. math::
   :label: level_from_peak

   \Omega_0 = \frac{A}{P}.

**Fixed frequency.**
With the fixed frequencies ``f_p`` and ``f_s``, the wave is harmonic, as in :cite:t:`Hallo2012`.
For the amplitude :math:`A_u` of its displacement, the level is

.. math::
   :label: level_harmonic

   \Omega_0 = \frac{A_u}{2\pi f}\,\exp(\pi f t^*).

For a noise level in velocity, :math:`2\pi f` divides twice: once from the velocity to the displacement, and once from the height of the displacement to its area.

**Limit of acceleration data.**
Within about 100 m of a receiver, the peak of the acceleration comes from high frequencies, which many instruments do not record.
There, the detectable magnitudes of receivers with acceleration data are too low.

----

.. _corner_frequency:

Corner frequency from the magnitude
===================================

By default, the corner frequencies of the P and S waves are fixed, ``f_p_corner`` and ``f_s_corner`` (100 Hz), whatever the magnitude of the event.
The corner frequency of a real event decreases with its seismic moment, so a fixed value suits only a narrow range of magnitudes.
With ``stress_drop`` (:math:`\Delta\sigma`, in Pa), the corner frequencies follow the seismic moment :math:`M_0` of the event with the source model of :cite:t:`Madariaga1976`:

.. math::
   :label: corner_frequency_madariaga

   f_c = k\,\frac{\beta}{r_0},
   \qquad
   r_0 = \left(\frac{7\,M_0}{16\,\Delta\sigma}\right)^{1/3},

where :math:`\beta` is the S-wave velocity of the medium, for the P wave too, :math:`r_0` is the radius of a circular crack with the stress drop :math:`\Delta\sigma` :cite:p:`Eshelby1957`, and :math:`k=0.32` for the P wave and :math:`k=0.21` for the S wave, SV and SH alike (:func:`~pynetdesign.modelling.utils.calculate_corner_frequency`).
The corner frequency decreases as :math:`M_0^{-1/3}`, that is, by a factor of about 3 per magnitude unit, and increases as :math:`\Delta\sigma^{1/3}`.
For example, in the model of the examples, where :math:`\beta` is about 2490 m/s, an event of :math:`M_w=0` with :math:`\Delta\sigma=1` MPa has a P-wave corner frequency of about 100 Hz, the fixed default.
With ``stress_drop``, ``f_p_corner`` and ``f_s_corner`` must be left out, as must the fixed frequencies ``f_p`` and ``f_s``.

The corner frequency sets the pulse of the event, and with it the peak :math:`P` of the record of a receiver (Section :ref:`event_pulse`).
A larger event has a lower corner frequency and a longer pulse, so its peak grows more slowly than its seismic moment where the source shapes the pulse, for example the peak of the velocity as :math:`M_0^{1/3}`.

**Threshold.**
The smallest detectable seismic moment :math:`M_{0,i}^{\min}` of receiver :math:`i` is that of the event whose own corner frequency gives it the detection amplitude on the receiver (Section :ref:`detection_threshold`), that is, the solution of

.. math::
   :label: threshold_fixed_point

   M_{0,i}^{\min} = M_{0,i}\!\left(f_c\!\left(M_{0,i}^{\min}\right)\right),

where :math:`M_{0,i}(f_c)` is the seismic moment that gives the detection amplitude on the receiver with the corner frequency :math:`f_c`.
With :math:`u = \ln M_0`, the solution is the fixed point of :math:`g(u) = \ln M_{0,i}(f_c(e^u))`.
The corner frequency changes with the cube root of :math:`M_0`, and the peak :math:`P` at most as fast as the square of :math:`f_c`, so a change of :math:`u` changes :math:`g` by at most 2/3 of it.
For a DAS channel, the peak :math:`P\,G` of its record, with the gauge response :math:`G` of Section :ref:`das_strain_response`, changes at most as :math:`f_c^{2.42}`, and a change of :math:`u` changes :math:`g` by at most 0.81 of it.
The fixed point is therefore unique, and a receiver records an event if and only if its seismic moment is at least :math:`M_{0,i}^{\min}`.

PyNetDesign solves Equation :eq:`threshold_fixed_point` for all receivers and grid points at once (:func:`~pynetdesign.modelling.utils.solve_threshold_moment`).
The iteration starts from the threshold with 100 Hz and takes secant steps of :math:`u`, with the plain step :math:`u \leftarrow g(u)` where a secant step is not safe.
A receiver whose threshold becomes undefined during the iteration has no detectable magnitude.
This happens to a DAS channel whose ray is almost perpendicular to its fiber: its threshold is very large, so the corner frequency of its threshold is very low, and its gauge response falls to zero within rounding errors, where the channel cannot record the phase.

With ``fs_factor='plane_wave'`` (Section :ref:`free_surface_boundary_condition`), the free-surface factor also follows :math:`f_c`, and it can change faster with it than the rest of :math:`M_{0,i}`.
The iteration then keeps its steps between a seismic moment that the receiver does not record and one that it records, and halves this interval where the secant steps do not shrink fast enough, as in the method of :cite:t:`Brent1973`.
Equation :eq:`threshold_fixed_point` can then have more than one solution, of which the iteration gives one.
A receiver whose iteration does not converge gets an approximate threshold, or an error with ``strict_nan_check=True``.

Example :ref:`sphx_glr_examples_11_1_ms_homo_test_11.py` shows how the threshold of a station and of a DAS channel follows from Equation :eq:`threshold_fixed_point`, and how the stress drop changes the magnitude sensitivity of both networks.

----


.. _detection_threshold:

Detection threshold
===================

An event is considered detected on a receiver when the peak of the arriving phase on its
record exceeds the local noise level by a required factor. For receiver :math:`i`, the
smallest peak that it detects is

.. math::
    :label: min_amplitude

    A_{\min,i} = D_{\mathrm{SNR}}\,A_{N,i},

where :math:`A_{N,i}` is the measured noise level of that receiver and
:math:`D_{\mathrm{SNR}}` is the signal-to-noise ratio required for detection. The noise
level is an amplitude in time, in the unit of the data, such as the root mean square (RMS)
of the noise in m/s, and not a value of its spectrum. The smallest event that the receiver
detects has the level :math:`\Omega_0 = A_{\min,i}/P` at the receiver (Equation
:eq:`level_from_peak`), with the peak :math:`P` of the pulse that the data record:

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Recorded quantity
     - Smallest peak
     - :math:`P` is the peak of
   * - displacement
     - :math:`A_{\min,i}`
     - the displacement
   * - particle velocity
     - :math:`A_{\min,i}`
     - the particle velocity
   * - particle acceleration
     - :math:`A_{\min,i}`
     - the particle acceleration
   * - strain
     - :math:`L_g\,A_{\min,i}`
     - the displacement along the fiber
   * - strain rate
     - :math:`L_g\,A_{\min,i}`
     - the particle velocity along the fiber

For DAS, the recorded quantity is the strain or strain rate along the cable, averaged
over the gauge length :math:`L_g`. Multiplied by :math:`L_g`, it is the difference of
the displacement, or of the particle velocity, along the cable between the two ends of
the gauge, not the motion at one point. Section :ref:`das_strain_response` relates this
difference to the motion that a geophone along the cable records.

With the fixed frequencies ``f_p`` and ``f_s``, the smallest peak is converted to the
amplitude :math:`A_u` of the displacement of a harmonic wave. Following Equation
:eq:`velocity_displacement_relation`, a velocity and a strain rate are divided by
:math:`2\pi f`, and an acceleration by :math:`(2\pi f)^2`. Equation :eq:`level_harmonic`
then gives the level.

The smallest peak is corrected for the receiver response of
Section :ref:`das_directionality` and, for a DAS channel, for its gauge response
:math:`G_i^{\phi}` of Section :ref:`das_strain_response`, giving the
polarization-aligned threshold
:math:`\widetilde{A}_{\min,i}^{\phi} = C_\phi\,A_{\min,i}/G_i^{\phi}` for phase
:math:`\phi`, with :math:`G_i^{\phi} = 1` for a station and :math:`L_g\,A_{\min,i}` in
place of :math:`A_{\min,i}` for a DAS channel. It is divided by the free-surface factor of
Section :ref:`free_surface_boundary_condition` for receivers at or near the surface.

.. _network_detectability:

Network detectability
=====================

Inserting the threshold into Equation :eq:`threshold_moment_homogeneous` and converting to
a magnitude yields a per-receiver threshold magnitude
:math:`M_w^{\min}(\mathbf{x}, i)` for every grid point :math:`\mathbf{x}` and every
receiver :math:`i`.

An event is only useful if it is seen on several receivers. Sorting the per-receiver
values at a grid point in ascending order, the network threshold for a phase is the
:math:`N`-th smallest value, where :math:`N` is the minimum number of receivers required
for detection. A receiver that cannot record a phase, for example a DAS channel that the
phase reaches with a polarization perpendicular to the fiber (Sections
:ref:`das_directionality` and :ref:`das_strain_response`) or a receiver on a nodal plane of
a known source mechanism (Section :ref:`radiation_pattern`), has no threshold of that phase
and does not count. Neither does a receiver at the position of the event, closer to it
than :math:`10^{-6}` m, because the amplitude of a point source is infinite there. If fewer
than :math:`N` receivers can record a phase, the phase has no network threshold, and the
event is not detected with it.

The phases that decide the detection are set by the option ``detection_phases``. ``'P'``
or ``'S'`` require the detection with this phase. ``'P and S'`` requires the detection
with both phases, so the stricter of the two phase thresholds applies,

.. math::

    M_w^{\min} = \max\!\left(M_w^{\min,P},\; M_w^{\min,S}\right),

and the event is not detected where one phase has no network threshold. ``'P or S'``
requires the detection with at least one phase, as for a detection method that triggers
on the P or the S arrival, so the smaller of the two thresholds applies,

.. math::

    M_w^{\min} = \min\!\left(M_w^{\min,P},\; M_w^{\min,S}\right),

where a phase without a network threshold is left out. By default, the phases are those
of the wave mode, so that ``wave_mode='PS'`` uses ``'P and S'``. By default, a combined
geometry, for example stations and a DAS cable, is one network, whose receivers are sorted
together (Section :ref:`combined_geometries`).
:func:`~pynetdesign.modelling.utils.detection_thresholds` gives the network thresholds of
all choices from one computation of the per-receiver thresholds. Example
:ref:`sphx_glr_examples_12_1_ms_homo_test_12.py` shows which phase decides around a
vertical DAS cable.

For the composite ``S`` mode, the SV and SH branches are evaluated separately for each
source-receiver pair and the more detectable branch, that is the smaller magnitude, is
retained. A phase whose projection vanishes is excluded rather than treated as
infinitely detectable.

.. _combined_geometries:

Combined geometries
-------------------

The option ``gd_mode`` (geometry detection mode) sets how a combined geometry
(:func:`~pynetdesign.modelling.io.combine_geometry`) detects an event:

* ``'single'``, the default: the receivers of all geometries form one network, with the
  numbers :math:`N` of :class:`~pynetdesign.modelling.classes.DetectionParameters`;
* ``'any'``: at least one geometry must detect the event;
* ``'all'``: every geometry must detect the event.

With ``'any'`` and ``'all'``, each geometry :math:`g` has its own network thresholds
:math:`P_g` and :math:`S_g` of the P and S waves. They come from its own numbers of
receivers (:func:`~pynetdesign.modelling.io.set_parameters_geometry`), or else from those
of :class:`~pynetdesign.modelling.classes.DetectionParameters`, so that a cable with
hundreds of channels and a network of three stations can require different numbers. A
geometry used alone also uses its own numbers. With :math:`P` and :math:`S`, the network
thresholds of all receivers together, the choices of ``detection_phases`` give

.. list-table::
   :header-rows: 1

   * - ``gd_mode``
     - ``'P'``
     - ``'S'``
     - ``'P and S'``
     - ``'P or S'``
   * - ``'single'``
     - :math:`P`
     - :math:`S`
     - :math:`\max(P, S)`
     - :math:`\min(P, S)`
   * - ``'any'``
     - :math:`\min_g P_g`
     - :math:`\min_g S_g`
     - :math:`\max(\min_g P_g, \min_g S_g)`
     - :math:`\min_g \min(P_g, S_g)`
   * - ``'all'``
     - :math:`\max_g P_g`
     - :math:`\max_g S_g`
     - :math:`\max_g \max(P_g, S_g)`
     - :math:`\max_g \min(P_g, S_g)`

With ``'any'`` and ``'P and S'``, different geometries can detect the P and the S wave,
for example the stations the P wave and a cable the S wave, because both picks enter a
location. A geometry without a network threshold of a phase does not detect the event
with that phase: a minimum over the geometries leaves it out, and a maximum over them
gives no threshold. Without a combined geometry, the three modes give the same result.
Example :ref:`sphx_glr_examples_13_1_ms_homo_test_13.py` compares the three modes for
surface stations and two vertical DAS cables.

----

.. _free_surface_boundary_condition:

Free surface boundary condition
===============================

At the free surface boundary, incoming body waves are reflected, resulting in a complex interference pattern that modifies the recorded amplitude. 
The minimum amplitude of a receiver (Section :ref:`detection_threshold`) is divided by the free-surface factor :math:`F`: the peak of the record of the incident and the reflected waves together, divided by the peak of the record of the incident wave alone.
The option ``fs_factor`` selects the factor (:func:`~pynetdesign.modelling.utils.compute_free_surface_coefficients`).
``'constant'``, the default, uses the same value for all receivers on the free surface.
``'plane_wave'`` computes the factor of each receiver from its depth, the phase, the angle of incidence and the pulse of the event.
With ``fs_mode='off'``, :math:`F = 1` for every receiver.

.. note::

   The option ``fs_factor`` is experimental: its name, its values and the results with ``'plane_wave'`` may change in a later release.

**Constant factor.**
With ``fs_factor='constant'``, :math:`F = 2` for a receiver on the free surface, and :math:`F = 1` for all others.
This approximation corresponds exactly to the free-surface amplification factor of the displacement for normal or near-normal incidence, as derived from the free-surface reflection equations (:cite:t:`AkiRichards2002`, Section 5.2.2).
A station is on the free surface if it lies within :math:`\Delta z_{fs}` (``fs_deviation``) of the free surface level :math:`z_{fs}` (``fs_level``).

A DAS channel records the strain along the fiber rather than the displacement (Section :ref:`detection_threshold`).
At a traction-free horizontal surface, :math:`\sigma_{xz} = \sigma_{yz} = \sigma_{zz} = 0`, and the reflected waves share the horizontal slowness of the incident wave.
Along a horizontal fiber, the strain therefore grows like the horizontal displacement, by a factor of two at near-normal incidence.
Along a vertical fiber, the strain at the surface follows from the horizontal strains,

.. math::

    \varepsilon_{zz} = -\frac{\lambda}{\lambda + 2\mu}\left(\varepsilon_{xx} + \varepsilon_{yy}\right),

which vanishes for a P wave at normal incidence.
Below the surface, the incident and the reflected waves interfere within a quarter of the wavelength.
The factor of two is therefore applied to a DAS channel only if its cable stays within :math:`\Delta z_{fs}` of the free surface level :math:`z_{fs}` over the whole gauge length :math:`L_g` of the channel,

.. math::

    \max_{\left|s - s_i\right| \le L_g/2} \left| z(s) - z_{fs} \right| \le \Delta z_{fs},

where :math:`s_i` is the position of the channel along its cable and :math:`z(s)` is the depth of the cable, linear between the channels.
A channel whose fiber leaves the surface within its gauge length is treated like the channels below it, without a factor.

**Plane-wave factor.**
With ``fs_factor='plane_wave'``, the incident wave is a plane wave that arrives along the straight ray, with the pulse of the event: the :math:`\omega^{-2}` source through the attenuation :math:`t^*` of the ray (Section :ref:`event_pulse`).
The free surface reflects P and SV as P and SV waves, and SH as SH.
All these waves have the horizontal slowness :math:`p` of the incident wave, and the traction-free surface sets their amplitudes (:cite:t:`AkiRichards2002`, Section 5.2).
With the P- and S-wave velocities :math:`\alpha` and :math:`\beta`, the vertical slownesses of P and S are

.. math::

   \xi = \left(\frac{1}{\alpha^2} - p^2\right)^{1/2},
   \qquad
   \eta = \left(\frac{1}{\beta^2} - p^2\right)^{1/2}.

At the depth :math:`z` below the free surface, the reflected P wave arrives later than the incident wave by :math:`(q + \xi)\,z`, and the reflected S wave by :math:`(q + \eta)\,z`, where :math:`q` is the vertical slowness of the incident wave.
The record of a receiver is therefore a sum of delayed copies of the pulse:

- a three-component station records the length of the vector of the motion, and a vertical-component station its vertical component;
- a DAS channel records the difference of the motion along the fiber between the two ends of its gauge (Equation :eq:`das_mean_strain`), and the free surface cuts a gauge that reaches above it.

The motion is the quantity that the data measure: the displacement for displacement and strain data, the acceleration for acceleration data, and the particle velocity for velocity and strain-rate data.
:math:`F` compares the peaks of the records with and without the reflected waves around the arrival of the phase, in a window of three times the duration of the pulse, :math:`T_d = \max(1/f_c,\ \pi t^*)` (:func:`~pynetdesign.modelling.utils.free_surface_pulse_factors`).
The window of P is shorter where the S wave arrives soon after it.

At the free surface, all waves arrive together.
For an incident wave of unit amplitude, the horizontal and the vertical components of the motion are, up to their signs,

.. math::
   :label: free_surface_plane_wave

   \text{P:}\quad u_r = \frac{4\alpha p\,\xi\eta}{\beta^2 D},\quad
   u_z = \frac{2\alpha\xi X}{\beta^2 D};
   \qquad
   \text{SV:}\quad u_r = \frac{2\eta X}{\beta D},\quad
   u_z = \frac{4p\,\xi\eta}{\beta D},

with :math:`X = 1/\beta^2 - 2p^2` and :math:`D = X^2 + 4p^2\xi\eta`, and SH is doubled.
Near normal incidence, the factor of a station is close to two, as with the constant factor (figure below).
Towards grazing incidence, the reflected waves cancel the incident P wave, and the factor of a three-component station falls to zero.
A receiver with :math:`F = 0` cannot record the phase and gives no detectable magnitude.
Beyond the critical angle of SV, :math:`\arcsin(\beta/\alpha)`, the slowness :math:`\xi` is imaginary: the reflected P wave travels along the surface and decays with the depth, and the record has another shape than the pulse.
A vertical fiber at the surface records little of a P wave from directly below, but much more than the incident strain of a P wave that arrives from the side: the surface turns the horizontal strain of this wave into vertical strain.

.. figure:: figures/free_surface_angle.*
   :name: fig_free_surface_angle
   :width: 100%
   :alt: Two line charts of the free-surface factor at the surface against the angle of incidence, for P and SV. (a) The factors of a three-component and of a vertical-component station are between 1.9 and 2.3 up to about 20 degrees. At larger angles, that of SV falls to about 0.4 for both stations, and that of P falls to 0 for the three-component station and rises above 5 for the vertical-component station. (b) The factor of a horizontal fiber is close to 2 at small angles, falls to 0 at grazing incidence for P, and has a minimum near 53 degrees for SV. The factor of a vertical fiber for P rises from 0.1 at small angles to 1 at 50 degrees and to more than 5 beyond 70 degrees, and for SV it stays below 1.

   Plane-wave factor at the free surface against the angle of incidence, measured from the vertical.

   Blue: P; orange: SV; dotted: the constant factor.
   (a) A three-component station (solid) and a vertical-component station (dashed).
   Both factors are close to the constant factor of 2 for waves from below and differ from it for waves from the side.
   The factor of the vertical component for P grows towards 90° because the incident wave has little vertical motion there.
   (b) A DAS channel with a short gauge on a horizontal fiber that points to the event (solid) and on a vertical fiber (dashed), with the constant factors 2 and 1.
   The vertical line marks the critical angle of SV, around which its factor changes fast.
   The model is that of the examples, for an event at 2 km with a corner frequency of 100 Hz and velocity or strain-rate data.

Below the free surface, the waves interfere only while the reflected waves arrive within the pulse.
At larger depths, they arrive after its peak, and :math:`F = 1`.
The depth range of the interference thus grows with the length of the pulse, and so with the magnitude of the event (figure below).

.. figure:: figures/free_surface_depth.*
   :name: fig_free_surface_depth
   :width: 100%
   :alt: Two line charts of the free-surface factor of a P wave from directly below against the depth of the receiver, for events of magnitude minus 1, 1 and 3. (a) The factor of a station is 2 at the surface for all three events. It falls to 1 within about 6 m for magnitude minus 1, 16 m for magnitude 1 and 110 m for magnitude 3. (b) The factor of a channel of a vertical cable starts at 1.3 for magnitude minus 1 and at about 0.5 for magnitudes 1 and 3, rises above 1 at larger depths, up to 1.9 for magnitude minus 1, and returns to 1, over a depth range that grows with the magnitude.

   Plane-wave factor against the depth of the receiver, for a P wave from directly below.

   Darker lines show larger events, at a depth of 2 km and with a stress drop of 1 MPa (Section :ref:`corner_frequency`); dotted: the constant factor.
   (a) A station records twice the incident wave at the surface, and less below it, down to a depth that grows with the magnitude.
   (b) A channel of a vertical cable with a gauge length of 10 m.
   The strain of the reflected wave has the opposite sign.
   Near the top, it cancels much of the strain of the incident wave for the larger events, whose pulses are long.
   Farther down, it arrives when the strain rate of the incident wave has changed its sign, and the channel records more than the incident wave.

The wavefront of an event is curved, which matters in two ways.
First, the ray of the event to the surface above a buried receiver is steeper than its ray to the receiver.
The reflected waves have reached the surface first, so their slownesses are those of the angle of incidence :math:`i_0` of the steeper ray,

.. math::
   :label: free_surface_angle

   \tan i_0 = \frac{x}{z_e},

with the horizontal distance :math:`x` of the event from the receiver and its depth :math:`z_e` below the free surface.
Only the incident wave at the receiver has the angle of the ray to the receiver.
At a deep receiver near the depth of the event, this ray is almost horizontal, but the reflected waves still arrive much later, and :math:`F = 1`.

Second, the angle of incidence varies over the zone of the surface that forms the record, the Fresnel zone.
This matters for SV, whose factor changes fast with the angle near the critical angle, and is zero at some angles where a plane wave would leave no record.
For SV, both peaks are therefore means over the angles of incidence within

.. math::
   :label: free_surface_sv_mean

   \Delta = \min\left(\sqrt{\beta T_d/R},\ 20^\circ\right)

of :math:`i_0`, the first in radians, with the wavelength :math:`\beta T_d` and the distance :math:`R` of the receiver from the event.
:math:`F` is the ratio of the two means.

The plane-wave factor does not change the receiver projection (Section :ref:`das_directionality`) and the gauge response (Section :ref:`das_strain_response`), which describe the record of the incident wave.
It has these limits:

- A ray that goes down to the receiver, from an event above it, has :math:`F = 1`.
  The wave that the surface reflects to this receiver leaves the event upward, and its amplitude depends on the mechanism of the event.
- For an event shallower than about one S wavelength :math:`\beta T_d`, the largest S amplitude near the surface is that of the Rayleigh wave, which travels along the surface.
  A plane wave does not include it, so the detectable magnitude of S is too high there.
- A receiver above the free surface level is treated as a receiver on it, and ``fs_deviation`` is not used.
- The computation takes longer than with the constant factor, mainly for S waves and with ``stress_drop``, where the pulse and the factor follow the corner frequency of the event (Section :ref:`corner_frequency`).
  Numba compiles it at its first use, which takes some seconds.

Example :ref:`sphx_glr_examples_14_1_ms_homo_test_14.py` shows how the plane-wave factor changes the magnitude sensitivity of surface stations and of a vertical DAS cable.

**Surface weights.**
With ``fs_mode='auto'``, a ``Surface`` column of the geometry gives the weights of all receivers instead of their depths, DAS channels included.
In a combined geometry, the receivers of a geometry without this column follow their depths.
A receiver with the weight :math:`w` gets the factor :math:`1 + (F_0 - 1)\,w`, with :math:`F_0 = 2`, or with its plane-wave factor at the free surface.
With ``fs_mode='on'``, the column is not used.

----

.. _das_directionality:

Receiver projection and DAS directionality
==========================================

PyNetDesign treats ordinary geophones as three-component receivers by default.
For these receivers the recorded scalar amplitude is assumed to be aligned with the arriving phase polarization, so no projection loss is applied.
If a station geometry row has :code:`Components=Z`, the arriving displacement is projected onto the vertical axis.
For DAS receivers, PyNetDesign applies the same phase-dependent projection logic onto the local fiber tangent :math:`\boldsymbol\tau`.
A DAS channel also has a gauge response, which Section :ref:`das_strain_response` describes.

In a homogeneous medium the ray is a straight line, so the phase polarization is computed from the straight receiver-to-grid direction.
The amplitude correction for phase :math:`\phi` and receiver direction :math:`\mathbf d` is

.. math::

   C_\phi =
   \frac{1}{|\mathbf d \cdot \mathbf e_\phi|},

where :math:`\mathbf d` is :math:`\hat{\mathbf z}` for vertical-component geophones and :math:`\boldsymbol\tau` for DAS.
The polarization unit vectors follow from the unit ray direction :math:`\mathbf n` at the receiver and the vertical axis :math:`\hat{\mathbf z}`, positive down:

.. math::
   :label: polarization_basis

   \mathbf e_P = \mathbf n,
   \qquad
   \mathbf e_{SH} = \frac{\hat{\mathbf z}\times\mathbf n}{|\hat{\mathbf z}\times\mathbf n|},
   \qquad
   \mathbf e_{SV} = \mathbf e_{SH}\times\mathbf n.

:math:`\mathbf e_P` is the longitudinal P polarization, along the ray.
:math:`\mathbf e_{SV}` is transverse to the ray and lies in the vertical ray plane, the vertical plane that contains the ray.
:math:`\mathbf e_{SH}` is transverse to the ray and horizontal, perpendicular to that plane.
The signs of the vectors do not matter, because :math:`C_\phi` depends only on :math:`|\mathbf d\cdot\mathbf e_\phi|`.
The figure below shows the particle motion of each phase and what a vertical sensor records of it.

.. figure:: figures/p_sv_sh_waves.*
   :name: fig_p_sv_sh_waves
   :width: 100%
   :alt: Blocks of rock deformed by P, SV and SH waves, the polarization vectors at a receiver in a vertical well, and the fraction of each polarization that a vertical sensor records.

   Polarization of P, SV and SH body waves.

   (a)–(c) A block of the medium deformed by a harmonic plane wave that travels along a horizontal ray, shown at one instant with exaggerated displacement.
   The front face of each block lies in the vertical ray plane, and dashed lines mark edges at rest.
   P-wave particles move along the ray and alternately compress and dilate the medium.
   SV-wave particles move across the ray within the vertical ray plane, which for a horizontal ray means up and down.
   SH-wave particles move across the ray horizontally, out of the vertical ray plane.
   (d) For an inclined ray from a source S to a receiver R in a vertical well, :math:`\mathbf e_P` follows the ray, :math:`\mathbf e_{SV}` tilts with it inside the vertical ray plane, and :math:`\mathbf e_{SH}` stays horizontal.
   (e) A sensor with a vertical axis, :math:`\mathbf d=\hat{\mathbf z}`, records the fraction :math:`|\cos i|` of the P displacement, :math:`|\sin i|` of the SV displacement and none of the SH displacement, where :math:`i` is the incidence angle from the vertical.
   This projection holds for a vertical-component geophone and for a DAS channel in a vertical well; the DAS channel also has a gauge response (Section :ref:`das_strain_response`).

The corrected minimum recorded amplitude is multiplied by :math:`C_\phi`.
For composite ``S`` mode, SV and SH are corrected separately and the more detectable branch is retained.

If the projection is zero, that phase is not observable on the selected receiver component for that source-station pair.
For example, SH is horizontal in the current isotropic convention and is therefore not recorded by a vertical-component geophone or by DAS in a vertical well.

For nearly vertical rays, the explicit SV/SH azimuthal basis is convention-dependent because the horizontal ray azimuth is poorly defined.
PyNetDesign uses a stable horizontal fallback basis in this case; the composite ``S`` mode is the practical robust choice when only S-wave detectability is required.

----

.. _das_strain_response:

Strain response of a DAS channel
================================

A DAS channel does not record the motion at one point.
It records the strain, or the strain rate, along the fiber, averaged over its gauge length :math:`L_g`.
This mean strain is the difference of the displacement along the fiber between the two ends of the gauge, divided by :math:`L_g`.
What the channel records therefore depends on the direction of the wave and on its wavelength along the fiber.

**Plane wave.**
For a harmonic plane wave with the displacement amplitude :math:`A`, the unit polarization :math:`\mathbf e`, the unit ray direction :math:`\mathbf n`, the velocity :math:`v` and the frequency :math:`f`, the displacement along a straight fiber with the unit tangent :math:`\boldsymbol\tau`, at the distance :math:`s` from the centre of the gauge, is

.. math::

   u_\tau(s, t) = A\,(\boldsymbol\tau\cdot\mathbf e)\,
   \exp\left[2\pi i f\left(t - \frac{(\mathbf n\cdot\boldsymbol\tau)\,s}{v}\right)\right].

The strain averaged over the gauge is

.. math::
   :label: das_mean_strain

   \bar\varepsilon(t)
   = \frac{1}{L_g}\int_{-L_g/2}^{L_g/2}\frac{\partial u_\tau}{\partial s}\,ds
   = \frac{u_\tau(L_g/2, t) - u_\tau(-L_g/2, t)}{L_g},

and its amplitude is

.. math::
   :label: das_gauge_response

   |\bar\varepsilon|\,L_g = G\,A\,|\boldsymbol\tau\cdot\mathbf e|,
   \qquad
   G = 2\left|\sin\frac{\pi f L_g\,(\mathbf n\cdot\boldsymbol\tau)}{v}\right|,

which :cite:t:`MartinLindseyEtAl2021` give for P, SV and SH waves.
A geophone along the fiber records :math:`A\,|\boldsymbol\tau\cdot\mathbf e|`.
The gauge response :math:`G` is therefore the ratio of what the channel records, times :math:`L_g`, to what a geophone along the fiber records.
The polarization enters only through the projection of Section :ref:`das_directionality`.

For a harmonic wave, :math:`G` ranges from 0 to 2:

- :math:`G = 0` for a wave that arrives perpendicular to the fiber, :math:`\mathbf n\cdot\boldsymbol\tau = 0`.
  The whole gauge moves together, and the fiber does not stretch.
  The channel cannot record such a wave, also where the projection is not zero, for example SV that arrives perpendicular to a vertical cable.
- For a wavelength much longer than the gauge, :math:`G \approx 2\pi f L_g\,|\mathbf n\cdot\boldsymbol\tau|/v` is small, and the channel records the strain at one point.
- :math:`G = 2` where the wavelength along the fiber, :math:`v/(f\,|\mathbf n\cdot\boldsymbol\tau|)`, is :math:`2L_g`: the two ends of the gauge then move in opposite directions.

**Record of a pulse.**
An event radiates a pulse, not a harmonic wave, and a pulse holds many frequencies.
Let :math:`w(t)` be the record of a geophone along the fiber at the centre of the gauge: the displacement for strain data, and the particle velocity for strain-rate data.
Where the wave front is plane over the gauge, the record of the channel, times :math:`L_g`, is the difference of :math:`w` at the two ends of the gauge,

.. math::
   :label: das_record

   e(t) = w\!\left(t + \frac{L_g s}{2}\right) - w\!\left(t - \frac{L_g s}{2}\right),
   \qquad
   s = \frac{|\mathbf n\cdot\boldsymbol\tau|}{v},

up to its sign, where :math:`s` is the apparent slowness along the fiber.
The gauge response of the record is the ratio of the peaks of the two records,

.. math::
   :label: das_record_gauge_response

   G = \frac{\max_t |e(t)|}{\max_t |w(t)|},

which is Equation :eq:`das_gauge_response` for a harmonic wave.

The pulse is that of Section :ref:`event_pulse`, with the spectrum of Equation :eq:`event_pulse_spectrum`.
It starts with a steep rise, which the attenuation sets and which lasts a few :math:`t^*`.
Where the gauge spans this rise, its two ends move very differently.
:math:`G` of the pulse can therefore differ much from :math:`G` of a harmonic wave at one frequency.
The displacement pulse is smoother than the velocity pulse, so :math:`G` is smaller for strain data than for strain-rate data.

In units of :math:`t^*`, the two records depend only on

.. math::
   :label: das_record_variables

   x = f_c\,t^*, \qquad y = \frac{L_g\,s}{t^*},

the corner frequency in units of :math:`1/t^*` and the delay between the two ends of the gauge in units of :math:`t^*`.
One table of :math:`G` thus serves every medium, event, distance, phase and gauge length.
PyNetDesign computes the table once for both records (:func:`~pynetdesign.modelling.utils.das_record_table`), keeps it in the package and interpolates it (:func:`~pynetdesign.modelling.utils.das_record_response`).
Where the delay is much longer than :math:`t^*`, for example close to the event, the attenuation hardly changes :math:`G`, which then depends only on :math:`x\,y = f_c L_g s`, the delay in units of :math:`1/f_c`.

**Use in the detection threshold.**
The minimum amplitude of a DAS channel (Section :ref:`detection_threshold`) is divided by :math:`G\,|\boldsymbol\tau\cdot\mathbf e_\phi|`, that is, multiplied by :math:`C_\phi/G`.
This raises the minimum moment magnitude of the channel by :math:`\tfrac{2}{3}\log_{10}(1/G)`, for example by 0.2 for :math:`G = 0.5`.
:math:`G` takes the corner frequency ``f_p_corner`` or ``f_s_corner`` (100 Hz by default), or with ``stress_drop`` the corner frequency of the event at the threshold (Section :ref:`corner_frequency`), :math:`t^*` along the ray and the direction of the ray at the channel.
The fixed frequencies ``f_p`` and ``f_s`` do not change :math:`G`.
A channel with :math:`G = 0`, for a ray perpendicular to the fiber, cannot record the phase: as with a zero projection, it gives no detectable magnitude.
Stations have :math:`G = 1`.

**Assumptions.**

- The gauge weights the strain equally over its length.
- The fiber is straight along the cable and has the strain of the rock along it.
- The pulse is that of the :math:`\omega^{-2}` source through a medium with a constant :math:`Q` (Equation :eq:`event_pulse_spectrum`).
- The wave front is plane over the gauge, with the direction of the ray at the channel.

----

.. _radiation_pattern:

Radiation pattern
=================

In the far field, body-wave amplitudes from a seismic moment tensor source depend on the take-off direction and on the wave polarization.
Let :math:`\mathbf n` be the unit vector in the P-wave take-off direction at the source (pointing from source to receiver), and let :math:`\mathbf e` be the unit polarization vector of the considered phase at the source.

Following the quantitative formulation of :cite:t:`AkiRichards2002` (Section 4.5), for a moment tensor :math:`\mathbf M`, the dimensionless scalar radiation pattern factor for the phase with polarization :math:`\mathbf e` is

.. math::

    R(\mathbf n,\mathbf e)
    =
    \frac{\mathbf e^{T}\,\mathbf M\,\mathbf n}{M_0},

where :math:`M_0` is the scalar seismic moment (used only for normalization of the dimensionless factor).

For P waves, the polarization is longitudinal (:math:`\mathbf e=\mathbf n`), leading to the familiar radiation pattern factor (:cite:t:`AkiRichards2002`, Eq. 4.89):

.. math::

    R_P = \frac{\mathbf n^{T}\,\mathbf M\,\mathbf n}{M_0}.

For S waves, there are two orthogonal transverse polarizations. 
Denoting by :math:`\mathbf s_{SV}` the unit SV polarization (in the ray plane) and by :math:`\mathbf s_{SH}` the unit SH polarization (perpendicular to the ray plane), the corresponding radiation factors are (:cite:t:`AkiRichards2002`, Eqs. 4.90 and 4.91):

.. math::

    R_{SV} = \frac{\mathbf s_{SV}^{T}\,\mathbf M\,\mathbf n}{M_0},
    \qquad
    R_{SH} = \frac{\mathbf s_{SH}^{T}\,\mathbf M\,\mathbf n}{M_0}.

In this documentation and in the magnitude-sensitivity formulas, :math:`|R|` denotes the **magnitude** of the appropriate factor (:math:`|R_P|` for P, :math:`|R_{SV}|` for SV, and :math:`|R_{SH}|` for SH).
For ``wave_mode="S"``, PyNetDesign evaluates SV and SH separately and keeps the more detectable branch for each source-station pair.

**Unknown mechanism.**
For microseismic network design, the source mechanism and take-off directions are often unknown. 
In that case, it is common to use an *effective* radiation-pattern magnitude (i.e., a somehow averaged value of :math:`|R|` over a suitable ensemble of mechanisms and directions).
:cite:t:`HalloEisner2013` following :cite:t:`BooreBoatwright1984` suggest to use representative RMS values for DC seismic sources :math:`R_P^{\mathrm{eff}} = \sqrt{\langle R_P^2\rangle} \approx 0.52` and :math:`R_S^{\mathrm{eff}} = \sqrt{\langle R_S^2\rangle} \approx 0.63`.
These two values are the same for every fault.
The split of the S value into SV and SH depends on the fault: for a fault of unknown orientation, SV and SH have equal averages.
By default (``source_mechanism='unknown'``), PyNetDesign uses the same P value, :math:`R_P^{\mathrm{eff}}=\sqrt{4/15}\approx 0.516`, and :math:`R_{SV}^{\mathrm{eff}} = R_{SH}^{\mathrm{eff}} = \sqrt{1/5}\approx 0.447` for SV and SH, whose squares add up to that of :math:`R_S^{\mathrm{eff}}`.
See Section :ref:`derivation_radiation_pattern` for more information.

**Known mechanism.**
Near a known fault or in a known stress field, the mechanism of the events is often known.
``source_mechanism`` then gives the angles of the fault or a moment tensor, the same for all events (Section :ref:`set_source_mechanism`).
Every receiver gets its own factor :math:`|R|`, with the direction :math:`\mathbf n` of the straight ray from the event to the receiver and the polarization :math:`\mathbf e` of the phase (:func:`~pynetdesign.modelling.utils.source_radiation`).
The moment tensor is divided by its scalar moment :math:`M_0 = (\sum_{ij} M_{ij}^2/2)^{1/2}` :cite:p:`SilverJordan1982`, so only the ratios of its components count.
It need not be the tensor of a fault: an explosion, for example, radiates the same P wave in all directions and no S wave.

On a nodal plane, :math:`R = 0`: a receiver there cannot record the phase, like a receiver with a zero projection, and does not count.
A receiver near a nodal plane records a weak wave and needs a larger event than with the average, and a receiver far from the nodal planes needs a smaller one.
The maps therefore get bands of low sensitivity where too many receivers are near a nodal plane :cite:p:`HalloEisner2013`.
This matters most for networks with few receivers, and for vertical arrays, whose receivers all lie in the same horizontal direction from the event.
For example, a vertical fiber records neither the P wave nor the S wave of a vertical strike-slip fault if the event lies exactly along the strike or across it.
Example :ref:`sphx_glr_examples_15_1_ms_homo_test_15.py` shows the maps of a small network and of a vertical cable for several mechanisms.

The factor of a known mechanism is that of a point source in a homogeneous medium.
In real records, the pattern is weaker at high frequencies, because small heterogeneities of the rock scatter the waves :cite:p:`TakemuraFurumuraEtAl2009` and because the source is more complex than a point :cite:p:`TrugmanChuEtAl2021`.
The bands along the nodal planes are then less pronounced than in the maps.
The waves that the free surface sends back get the radiation of the direct wave, as for a plane wave.

----

.. _magnitude_sensitivity:

Magnitude sensitivity
=====================

The magnitude sensitivity module is designed to estimate the magnitudes of microseismic events that can be theoretically detected by the network of receivers. 
This sensitivity (or detectability) varies in space and hence it is presented in the form of horizontal or vertical slices in the 3D space. 
PyNetDesign uses attenuation of the dominant signal (based on the quality factor of the medium :math:`Q` ), and signal-to-noise ratio (SNR) necessary for seismic event detection.
Results depend on a model of attenuation, noise, wave velocity, and detection method. 
The resulting sensitivity can show the spatial distribution of the minimal technically detectable magnitude, or, in other words, the spatial distribution of the magnitude of detection catalogue completeness. 
The moment magnitude of an event, according to :cite:t:`Kanamori1977`, is given by logarithm of the scalar value of the seismic moment:

.. math::
    M_w = \frac{2}{3}\left(\log_{10}(M_0)-9.1\right),

where :math:`M_0` is the seismic moment.

PyNetDesign computes minimal moment magnitude of an event, which will theoretically produce amplitudes on receivers necessary for the event detection. 
Amplitude levels for the event detection are dependent on local noise levels and signal-to-noise ratio necessary for particular detection method.
No event can occur above the free surface, so grid points above the free surface level :math:`z_{fs}` (Section :ref:`free_surface_boundary_condition`) get no magnitude.

.. _homogeneous_medium:

Homogeneous medium
------------------

In a homogeneous isotropic medium, the scalar seismic moment :math:`M_0` can be related to the magnitude of the displacement Fourier spectrum :math:`|U(f)|` (projected onto the arriving polarization of the considered phase P or S) at frequency :math:`f` as

.. math::
    :label: seismic_moment_homogeneous

    M_0
    =
    \frac{4 \pi \rho v^3 r}{|R|}
    \;|U(f)|\;
    \exp\!\big(\pi f\,t^*\big),

where :math:`\rho` is density, :math:`v` is the body-wave velocity (:math:`v=\alpha` for P waves, :math:`v=\beta` for S waves), and :math:`r` is the source-receiver distance.
The factor :math:`|R|` is the dimensionless radiation-pattern magnitude for the considered phase, consistent with the moment-tensor radiation convention of :cite:t:`AkiRichards2002` (see Section :ref:`radiation_pattern`).

For derivation of formula :eq:`seismic_moment_homogeneous`, see Section :ref:`derivation_seismic_moment_homo`.

The exponential term :math:`\exp(\pi f t^*)` corrects for intrinsic attenuation using the attenuation operator :math:`t^*` (see Section :ref:`intrinsic_attenuation`).
At low frequencies, :math:`|U(f)|\exp(\pi f t^*)` is the level :math:`\Omega_0` of the pulse at the receiver.
With Equation :eq:`level_from_peak`, the smallest seismic moment that receiver :math:`i` detects with phase :math:`\phi` is

.. math::
    :label: threshold_moment_homogeneous

    M_{0,i}^{\min}
    =
    \frac{4 \pi \rho v^3 r}{|R|}\;
    \frac{\widetilde{A}_{\min,i}^{\phi}}{P},

with the threshold :math:`\widetilde{A}_{\min,i}^{\phi}` of Section :ref:`detection_threshold` and the peak :math:`P` of the pulse for the type of the data.

Because P-wave velocity is typically higher than S-wave velocity, for the same propagation path and :math:`Q` the term :math:`t^*=r/(vQ)` is smaller for P waves, so the attenuation correction :math:`\exp(\pi f t^*)` is closer to unity. 
In practice, detectability is also controlled by radiation pattern and noise characteristics; network-design sensitivity is therefore often evaluated separately for P and S phases :cite:p:`HalloEisner2013`.

----


.. _derivation_seismic_moment_homo:

Derivation of the seismic moment in a homogeneous medium
========================================================

Here we derive Equation :eq:`seismic_moment_homogeneous` from the far-field radiation of
a point moment-tensor source.

In an unbounded homogeneous isotropic medium, the far-field displacement produced by a
point source with moment time function :math:`M_0(t)` is, for the phase with
radiation-pattern factor :math:`R` and velocity :math:`v` (:cite:t:`AkiRichards2002`,
Section 4.3),

.. math::
    :label: far_field_displacement

    u(t) = \frac{R}{4\pi\rho v^3 r}\,\dot{M}_0\!\left(t - \frac{r}{v}\right),

where the :math:`1/r` factor is the geometrical spreading of a spherical wave in a
homogeneous medium and the dot denotes the time derivative.

Taking the Fourier transform and using the fact that the moment rate spectrum tends to
the scalar seismic moment at low frequency, :math:`|\dot{M}_0(f)| \to M_0` for
:math:`f \ll f_c`, the low-frequency plateau of the displacement amplitude spectrum is

.. math::
    :label: plateau_homo

    \Omega_0 = \frac{M_0\,|R|}{4\pi\rho v^3 r},

consistent with the source-model assumption of Section :ref:`spectral_conventions`.

Intrinsic attenuation multiplies the spectrum by the dissipation filter of
Section :ref:`intrinsic_attenuation`, so the spectrum actually observed at the receiver is

.. math::
    :label: observed_homo

    |U(f)| = \frac{M_0\,|R|}{4\pi\rho v^3 r}\,\exp\!\big(-\pi f\,t^*\big),
    \qquad t^* = \frac{r}{vQ}.

Solving Equation :eq:`observed_homo` for the seismic moment gives

.. math::

    M_0
    =
    \frac{4\pi\rho v^3 r}{|R|}\;
    |U(f)|\;
    \exp\!\left(\pi f\,\frac{r}{vQ}\right),

which is Equation :eq:`seismic_moment_homogeneous`.

.. note::

   The exponential appears with a **positive** exponent in the moment formula: the
   amplitude observed at the receiver has already been reduced by attenuation, so
   recovering the source moment means undoing that reduction.

   Note also that :math:`|U(f)|` is a value of a **spectrum**, in m s, and not the
   amplitude of a record in m or in m/s. The noise level of a receiver is an amplitude of
   its record, and Section :ref:`event_pulse` links the two.

----

.. _derivation_radiation_pattern:

Derivation of effective radiation pattern magnitudes
====================================================

For microseismic network design with unknown focal mechanisms, we utilize effective averaged radiation factors. 
While literature often name these as average magnitudes, they are mathematically evaluated as the **Root Mean Square (RMS)** averages over the entire focal sphere to preserve wave energy :cite:p:`BooreBoatwright1984`.

We assume a canonical double-couple (DC) source. 
In a coordinate system where the fault plane normal is aligned with the x-axis and the slip direction is aligned with the y-axis, the seismic moment tensor :math:`\mathbf{M}` is:

.. math::
    \mathbf{M} = M_0 \begin{pmatrix} 0 & 1 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & 0 \end{pmatrix}.

Let :math:`\mathbf{\gamma}` be the unit take-off vector parameterized by polar angle :math:`\theta` and azimuthal angle :math:`\phi`:

.. math::
    \mathbf{\gamma} = \begin{pmatrix} \sin\theta\cos\phi \\ \sin\theta\sin\phi \\ \cos\theta \end{pmatrix}.

.. _p_wave_average:

P-wave average
--------------

The P-wave radiation pattern factor is the projection of the equivalent force :math:`\mathbf{M}\mathbf{\gamma}` onto the longitudinal polarization :math:`\mathbf{\gamma}`:

.. math::
    R_P = \frac{\mathbf{\gamma}^T \mathbf{M} \mathbf{\gamma}}{M_0} = 2 \sin^2\theta \sin\phi \cos\phi = \sin^2\theta \sin 2\phi.

To find the RMS average, we integrate the square of :math:`R_P` over the unit sphere (where the averaging operator is :math:`\frac{1}{4\pi} \int_0^{2\pi} \int_0^\pi \dots \sin\theta \, d\theta \, d\phi`):

.. math::
    \langle R_P^2 \rangle 
    = \frac{1}{4\pi} \int_0^{2\pi} \int_0^\pi \left(\sin^2\theta \sin 2\phi\right)^2 \sin\theta \, d\theta \, d\phi.

Separating the integrals:

.. math::
    \langle R_P^2 \rangle 
    = \frac{1}{4\pi} \left( \int_0^\pi \sin^5\theta \, d\theta \right) \left( \int_0^{2\pi} \sin^2 2\phi \, d\phi \right).

Evaluating the integrals yields :math:`16/15` for the polar part and :math:`\pi` for the azimuthal part:

.. math::
    \langle R_P^2 \rangle = \frac{1}{4\pi} \left(\frac{16}{15}\right) (\pi) = \frac{4}{15}.

Taking the square root provides the effective P-wave magnitude:

.. math::
    R_P^{\mathrm{rms}} = \sqrt{\frac{4}{15}} \approx 0.516 \approx 0.52.

.. _s_wave_average:

S-wave average 
--------------

For S-waves, the total radiation pattern squared, :math:`R_S^2`, is the squared magnitude of the transverse component of the equivalent force. This is the total equivalent force squared minus the longitudinal (P-wave) component squared:

.. math::
    R_S^2 = \frac{|\mathbf{M}\mathbf{\gamma}|^2}{M_0^2} - R_P^2.

First, we compute the squared magnitude of the normalized equivalent force:

.. math::
    \frac{|\mathbf{M}\mathbf{\gamma}|^2}{M_0^2} = (\sin\theta\sin\phi)^2 + (\sin\theta\cos\phi)^2 + 0^2 = \sin^2\theta.

Averaging this over the focal sphere:

.. math::
    \langle \frac{|\mathbf{M}\mathbf{\gamma}|^2}{M_0^2} \rangle 
    = \frac{1}{4\pi} \int_0^{2\pi} \int_0^\pi \sin^2\theta \sin\theta \, d\theta \, d\phi
    = \frac{1}{4\pi} \left( \frac{4}{3} \right) (2\pi) = \frac{2}{3}.

Subtracting the P-wave averaged from the total force average yields the total S-wave average:

.. math::
    \langle R_S^2 \rangle = \frac{2}{3} - \langle R_P^2 \rangle = \frac{10}{15} - \frac{4}{15} = \frac{6}{15} = \frac{2}{5}.

Taking the square root provides the effective total S-wave magnitude:

.. math::
    R_S^{\mathrm{rms}} = \sqrt{\frac{2}{5}} \approx 0.632 \approx 0.63.

.. _sv_sh_wave_average:

SV- and SH-wave average 
-----------------------

The S-wave average derived above is the same for every fault, but its split into SV, in the vertical plane of the ray, and SH, horizontal, depends on the orientation of the fault (:cite:t:`BooreBoatwright1984`, Table 1).
The orientation of the fault of a future event is unknown, so the averages of SV and SH are those over all orientations, which have the same probability.

Let :math:`\mathbf{n}` be the unit normal of the fault, :math:`\mathbf{s}` the unit slip vector, perpendicular to :math:`\mathbf{n}`, and :math:`\mathbf{M} = M_0\,(\mathbf{s}\,\mathbf{n}^T + \mathbf{n}\,\mathbf{s}^T)` the moment tensor.
The radiation factor of a wave with the unit polarization :math:`\mathbf{e}` in the direction :math:`\mathbf{\gamma}` is

.. math::
    R_e = \frac{\mathbf{e}^T \mathbf{M}\, \mathbf{\gamma}}{M_0} = (\mathbf{e}\cdot\mathbf{s})(\mathbf{n}\cdot\mathbf{\gamma}) + (\mathbf{e}\cdot\mathbf{n})(\mathbf{s}\cdot\mathbf{\gamma}).

A rotation of the fault by 90° about the ray turns its SV radiation in the direction of the ray into SH radiation.
Both orientations have the same probability, so the averages of SV and SH over all orientations are equal, and each of them is half of the S-wave average:

.. math::
    \langle R_{SV}^2 \rangle = \langle R_{SH}^2 \rangle = \frac{1}{2}\,\langle R_S^2 \rangle = \frac{1}{5}.

The direct average gives the same value for every polarization :math:`\mathbf{e}` perpendicular to the ray.
For two perpendicular unit vectors :math:`\mathbf{n}` and :math:`\mathbf{s}` of random orientation, :math:`\langle(\mathbf{e}\cdot\mathbf{s})^2(\mathbf{n}\cdot\mathbf{\gamma})^2\rangle = 2/15` and :math:`\langle(\mathbf{e}\cdot\mathbf{s})(\mathbf{n}\cdot\mathbf{\gamma})(\mathbf{e}\cdot\mathbf{n})(\mathbf{s}\cdot\mathbf{\gamma})\rangle = -1/30`, so that

.. math::
    \langle R_e^2 \rangle
    = 2\,\langle(\mathbf{e}\cdot\mathbf{s})^2(\mathbf{n}\cdot\mathbf{\gamma})^2\rangle
    + 2\,\langle(\mathbf{e}\cdot\mathbf{s})(\mathbf{n}\cdot\mathbf{\gamma})(\mathbf{e}\cdot\mathbf{n})(\mathbf{s}\cdot\mathbf{\gamma})\rangle
    = \frac{4}{15} - \frac{1}{15} = \frac{1}{5}.

Taking the square root provides the effective SV- and SH-wave magnitudes:

.. math::
    R_{SV}^{\mathrm{rms}} = R_{SH}^{\mathrm{rms}} = \sqrt{\frac{1}{5}} \approx 0.447 \approx 0.45.

For one fault with the dip :math:`\delta` and the rake :math:`\lambda`, in contrast, the averages over all directions of the ray are

.. math::
    \langle R_{SH}^2 \rangle
    =
    \frac{1}{3}\left[\frac{1}{4}\sin^2 2\delta\,\sin^2\lambda + \sin^2\delta\,\cos^2\lambda\right]
    +
    \frac{1}{6}\left[\cos^2\delta\,\cos^2\lambda + \cos^2 2\delta\,\sin^2\lambda\right],
    \qquad
    \langle R_{SV}^2 \rangle
    =
    \frac{2}{5} - \langle R_{SH}^2 \rangle.

For example, :math:`\langle R_{SH}^2 \rangle` is :math:`1/3` for horizontal slip on a vertical fault, and :math:`1/6` for a horizontal fault.

.. note::

   Therefore, the commonly used value :math:`0.63` corresponds to the **combined S-wave amplitude**, not to SV alone and not to SH alone.
   For an unknown source mechanism, PyNetDesign uses the fixed RMS constants :math:`R_P^{\mathrm{rms}}=\sqrt{4/15}` and :math:`R_{SV}^{\mathrm{rms}}=R_{SH}^{\mathrm{rms}}=\sqrt{1/5}`, and evaluates both S branches for composite ``S`` detectability.

----

.. only:: html

   References
   ==========

   .. bibliography::
      :style: unsrt
      :filter: docname in docnames
