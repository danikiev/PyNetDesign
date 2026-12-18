r"""
11.1 Magnitude sensitivity for homogeneous model: test case 11
==============================================================
This is an example of computing magnitude sensitivity with the corner frequency
from the magnitude of the event (option ``stress_drop``).

Test case 11:

* Geometry: the 3 surface stations of test case 1 and the DAS cable in the vertical borehole of test case 3, as two networks
* Velocity model: homogeneous, Vp = 4300 m/s, Vp/Vs = 1.73, Qp = 100, Qs = 50, rho = 2300 kg/m^3
* Processing: threshold of one station and of one DAS channel with the fixed corner frequency and with the corner frequency from the magnitude; magnitude sensitivity of both networks for the P wave with the fixed corner frequency and with a stress drop (grid slices).
"""

###############################################################################
# Load all necessary packages
# ---------------------------

import pynetdesign.visualization as pndvis
import pynetdesign.modelling as pndmod
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from time import time

# sphinx_gallery_thumbnail_number = 1

#%%

###############################################################################
# Input
# -----

###############################################################################
# Read geometries
# ^^^^^^^^^^^^^^^
# The stations of test case 1 record the particle velocity, and the DAS cable
# of test case 3 records the strain.

stations_df = pndmod.io.read_geometry('../data/homo/test_01/TMPL_net_geometryA.txt')
cable_df = pndmod.io.read_geometry('../data/homo/test_03/TMPL_net_geometryA.txt')

print(stations_df)
print(stations_df.attrs)
print(cable_df)
print(cable_df.attrs)

###############################################################################
# Read velocity model
# ^^^^^^^^^^^^^^^^^^^
# Test cases 1 and 3 have the same velocity model.

velocity_file_path = '../data/homo/test_01/TMPL_velocity_model.txt'
velocity_df = pndmod.io.read_velocity(velocity_file_path)

print(velocity_df)
print(velocity_df.attrs)

density = velocity_df.at[0, 'Rho']
v_p = velocity_df.at[0, 'Vp']
Q_p = velocity_df.at[0, 'Qp']
v_s = v_p / velocity_df.at[0, 'VpVsRatio']

#%%

###############################################################################
# Corner frequency from the magnitude
# -----------------------------------
# Without a stress drop, the corner frequencies of the P and S waves are fixed
# (``f_p_corner`` and ``f_s_corner``, 100 Hz by default), the same for every
# event. They limit the representative frequency of every receiver and set the
# gauge response of every DAS channel. The corner frequency of a real event
# decreases as its seismic moment :math:`M_0` increases. With the option
# ``stress_drop`` :math:`\Delta\sigma`, the corner frequency follows the
# seismic moment, with the source model of :cite:t:`Madariaga1976`:
#
# .. math::
#     f_c = k \frac{\beta}{r_0}, \qquad r_0 = \left(\frac{7 M_0}{16\,\Delta\sigma}\right)^{1/3},
#
# where :math:`k = 0.32` for the P wave and :math:`0.21` for the S wave, and
# :math:`\beta` is the S-wave velocity of the model. The source spectrum then
# follows the omega-squared model, and the threshold of a receiver is the event
# whose own corner frequency gives the detection amplitude on the receiver
# (Section :ref:`corner_frequency` of the methodology).

# Stress drops of 0.1, 1 and 10 MPa
stress_drops = [1e5, 1e6, 1e7]

for stress_drop in stress_drops:
    corners = [pndmod.utils.calculate_corner_frequency(pndmod.utils.calculate_seismic_moment(Mw=mw),
                                                       v_s, stress_drop, 'P')
               for mw in (-2, 0, 2)]
    print(f"Stress drop {stress_drop / 1e6:g} MPa: P-wave corner frequency "
          f"{corners[0]:.0f} Hz at Mw -2, {corners[1]:.0f} Hz at Mw 0, {corners[2]:.0f} Hz at Mw 2")

#%%

###############################################################################
# Threshold of one station and of one DAS channel
# -----------------------------------------------
# The station is ST1, on the surface, with the events below it. The DAS channel
# is the deepest channel of the cable, at 1000 m, with the events below it on
# the axis of the cable, so that the P wave travels along the fiber. For both
# receivers, the function ``smallest_moment`` gives the smallest seismic moment
# that the receiver records, as a function of the corner frequency of the event.
# Function ``threshold`` finds the threshold with the fixed corner frequency of
# 100 Hz, or with a stress drop.

min_SNR = 2
min_amps_stations, _ = pndmod.utils.retrieve_min_amps(geometry_df=stations_df,
                                                      SNR_p=min_SNR,
                                                      SNR_s=min_SNR)
min_amps_cable, _ = pndmod.utils.retrieve_min_amps(geometry_df=cable_df,
                                                   SNR_p=min_SNR,
                                                   SNR_s=min_SNR,
                                                   sample_interval=cable_df.attrs['gauge_length'])
rad_pattern_p = pndmod.utils.resolve_radiation_pattern('P')

receivers = {
    # The free surface doubles the amplitude at the station
    'station': dict(amps=min_amps_stations[0] / 2, amps_type=stations_df.attrs['noise_type'], das=False),
    'DAS channel': dict(amps=min_amps_cable[-1], amps_type=cable_df.attrs['noise_type'], das=True),
}

def smallest_moment(receiver, r, fcorner, omega_squared):
    """Smallest seismic moment that the receiver records at the distances r,
    for the events with the corner frequency fcorner"""
    rec = receivers[receiver]
    r, fcorner = np.broadcast_arrays(np.asarray(r, dtype=float), np.asarray(fcorner, dtype=float))
    das = {}
    if rec['das']:
        das = dict(gauge_length=np.full(r.shape, cable_df.attrs['gauge_length']),
                   apparent_slowness=np.full(r.shape, 1 / v_p))
    return pndmod.homo.calculate_M0(density=density, v=v_p, Q=Q_p, rad_pattern=rad_pattern_p, r=r,
                                    amps=np.full(r.shape, rec['amps']), fcorner=fcorner,
                                    amps_type=rec['amps_type'], omega_squared=omega_squared, **das)

def threshold(receiver, r, stress_drop=None):
    """Threshold of the receiver (Mw) at the distances r, and the corner frequency
    of the event at the threshold"""
    r = np.asarray(r, dtype=float)
    if stress_drop is None:
        return pndmod.utils.calculate_Mw(smallest_moment(receiver, r, 100.0, False)), np.full(r.shape, 100.0)
    m0 = pndmod.utils.solve_threshold_moment(
        lambda fcorner: smallest_moment(receiver, r, fcorner, True),
        lambda m0: pndmod.utils.calculate_corner_frequency(m0, v_s, stress_drop, 'P'))
    return pndmod.utils.calculate_Mw(m0), pndmod.utils.calculate_corner_frequency(m0, v_s, stress_drop, 'P')

def event_magnitude(fcorner, stress_drop):
    """Magnitude of the event with the P-wave corner frequency fcorner"""
    k = pndmod.utils.MADARIAGA_CORNER_CONSTANTS['P']
    return pndmod.utils.calculate_Mw(16 * stress_drop / 7 * (k * v_s / np.asarray(fcorner, dtype=float))**3)

distances = np.array([300.0, 1000.0, 3000.0])
for receiver in receivers:
    mw_fixed, _ = threshold(receiver, distances)
    mw_stress_drop, fc_stress_drop = threshold(receiver, distances, stress_drop=1e6)
    for r, m1, m2, fc in zip(distances, mw_fixed, mw_stress_drop, fc_stress_drop):
        print(f"{receiver} at {r / 1000:g} km: threshold Mw {m1:.2f} with 100 Hz, "
              f"Mw {m2:.2f} with 1 MPa (corner frequency {fc:.0f} Hz)")

###############################################################################
# Plot the threshold of one receiver
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

colors = {'station': '#1f77b4', 'DAS channel': '#d95f02'}
grays = ['#8c8c8c', '#4d4d4d', '#000000']  # 0.1, 1 and 10 MPa
fixed_color = '#c00000'

fig, axs = plt.subplots(2, 2, figsize=(13, 10.5), constrained_layout=True)

# (a) Corner frequency of an event
ax = axs[0, 0]
mw = np.linspace(-2, 4, 200)
for stress_drop, gray in zip(stress_drops, grays):
    fc = pndmod.utils.calculate_corner_frequency(pndmod.utils.calculate_seismic_moment(Mw=mw),
                                                 v_s, stress_drop, 'P')
    ax.plot(mw, fc, color=gray, lw=2, label=f'{stress_drop / 1e6:g} MPa')
    ax.plot(event_magnitude(100.0, stress_drop), 100, 'o', color=gray, ms=8, mec='white', mew=1.2, zorder=5)
ax.axhline(100, color=fixed_color, lw=1.5, ls='--')
ax.text(3.9, 120, 'fixed corner frequency, 100 Hz', color=fixed_color, ha='right')
ax.set_yscale('log')
ax.set_xlim(-2, 4)
ax.set_xlabel('$M_w$ of the event')
ax.set_ylabel('P-wave corner frequency $f_c$ (Hz)')
ax.set_title('(a) Corner frequency of an event', loc='left')
ax.legend(title='stress drop', loc='lower left', edgecolor='0.85')
ax.grid(True, color='0.9')

# (b), (c) Threshold of one receiver: the crossing of its curve with the line of the events
fcorners = np.logspace(0, np.log10(3000), 400)
for ax, receiver, panel in ((axs[0, 1], 'station', '(b)'), (axs[1, 0], 'DAS channel', '(c)')):
    ax.plot(fcorners, event_magnitude(fcorners, 1e6), color=grays[1], lw=2)
    for r, alpha in zip(distances, [0.45, 0.7, 1.0]):
        color = to_rgba(colors[receiver], alpha)
        ax.plot(fcorners, pndmod.utils.calculate_Mw(smallest_moment(receiver, r, fcorners, True)), color=color, lw=2)
        ax.plot(fcorners, pndmod.utils.calculate_Mw(smallest_moment(receiver, r, fcorners, False)), color=color,
                lw=1.2, ls=':')
        mw_stress_drop, fc_stress_drop = threshold(receiver, r, stress_drop=1e6)
        ax.plot(fc_stress_drop, mw_stress_drop, 'o', color=color, ms=8, mec='white', mew=1.5, zorder=5)
        ax.plot(100, threshold(receiver, r)[0], 's', mfc='white', mec=color, mew=2, ms=7, zorder=5)
        ax.text(3000 * 1.08, pndmod.utils.calculate_Mw(smallest_moment(receiver, r, 3000.0, True)),
                f'{r / 1000:g} km', color='#333333', va='center')
    ax.axvline(100, color=fixed_color, lw=1.5, ls='--')
    ax.set_xscale('log')
    ax.set_xlim(1, 9000)
    ax.set_ylim(np.nanmin(pndmod.utils.calculate_Mw(smallest_moment(receiver, distances[0], fcorners, False))) - 0.6,
                np.nanmax(pndmod.utils.calculate_Mw(smallest_moment(receiver, distances[-1], fcorners, True))) + 1.0)
    ax.set_xlabel('corner frequency $f_c$ (Hz)')
    ax.set_ylabel(f'smallest $M_w$ that the {receiver} records')
    ax.set_title(f'{panel} Threshold of one {receiver}', loc='left')
    ax.grid(True, color='0.9')
    handles = [Line2D([], [], color=colors[receiver], lw=2, label=f'{receiver}, source spectrum $\\omega^{{-2}}$'),
               Line2D([], [], color=colors[receiver], lw=1.2, ls=':', label=f'{receiver}, flat source spectrum'),
               Line2D([], [], color=grays[1], lw=2, label='event with this $f_c$ (1 MPa)'),
               Line2D([], [], ls='', marker='o', color=colors[receiver], ms=8, mec='white', label='threshold with 1 MPa'),
               Line2D([], [], ls='', marker='s', mfc='white', mec=colors[receiver], mew=2, ms=7,
                      label='threshold with 100 Hz')]
    ax.legend(handles=handles, loc='lower left' if receiver == 'station' else 'upper right', framealpha=0.9,
              edgecolor='0.85')

# (d) Change of the threshold with the distance
ax = axs[1, 1]
r = np.logspace(2, 4, 60)
for receiver in receivers:
    mw_fixed, _ = threshold(receiver, r)
    change = {stress_drop: threshold(receiver, r, stress_drop)[0] - mw_fixed for stress_drop in stress_drops}
    ax.fill_between(r / 1000, change[1e5], change[1e7], color=colors[receiver], alpha=0.18, lw=0)
    ax.plot(r / 1000, change[1e6], color=colors[receiver], lw=2, label=f'{receiver}, 1 MPa')
ax.plot([], [], color='0.6', lw=8, alpha=0.4, label='band: 0.1 to 10 MPa')
ax.axhline(0, color='0.5', lw=1)
ax.set_xscale('log')
ax.set_xlim(0.1, 10)
ax.set_xlabel('distance from the receiver (km)')
ax.set_ylabel('change of the threshold ($M_w$)')
ax.set_title('(d) Threshold with the stress drop minus threshold with 100 Hz', loc='left')
ax.legend(loc='upper left', edgecolor='0.85')
ax.grid(True, color='0.9')

plt.show()

###############################################################################
# How to read the figure:
#
# * Panel (a): the corner frequency of an event decreases by a factor of about
#   3 for each magnitude unit. The fixed 100 Hz (red dashed line) is the corner
#   frequency of an event of about Mw 0 at 1 MPa (dots).
# * Panel (b): each blue curve gives the smallest magnitude that the station
#   records at one distance, as a function of the corner frequency of the event.
#   The gray line gives the magnitude of the event that has this corner
#   frequency at 1 MPa. The threshold with the stress drop is where the two
#   cross (dots). With 100 Hz, the threshold is on the dotted curve of the flat
#   source spectrum at 100 Hz (squares). Close to the station, the threshold is
#   small, so its corner frequency is above 100 Hz, and the threshold decreases.
# * Panel (c): the same for the DAS channel. Its thresholds are larger, so their
#   corner frequencies are far below 100 Hz. The event then has a longer pulse,
#   which the gauge of the channel stretches less, and the threshold increases.
# * Panel (d): the change of the threshold against the distance, for 1 MPa
#   (lines) and for stress drops from 0.1 to 10 MPa (bands). A positive change
#   means that the receiver detects fewer small events than with 100 Hz.

#%%

###############################################################################
# Magnitude sensitivity of the networks
# -------------------------------------
# The maps show the slice Y = 0 m of the station network (test case 1) and the
# slice Y = 250 m beside the cable (test case 3), for the P wave. An event must
# be detected on 3 receivers. The stress drop cannot be combined with fixed
# frequencies of the phases, so the representative frequency is the peak
# frequency of each arrival (``f_p`` and ``f_s`` are not given).

min_stations = 3
params_fixed = pndmod.classes.DetectionParameters(min_SNR_p=min_SNR,
                                                  min_SNR_s=min_SNR,
                                                  min_stations_p=min_stations,
                                                  min_stations_s=min_stations)
params_fixed.validate()
params_stress_drop = pndmod.classes.DetectionParameters(min_SNR_p=min_SNR,
                                                        min_SNR_s=min_SNR,
                                                        min_stations_p=min_stations,
                                                        min_stations_s=min_stations,
                                                        stress_drop=1e6)
params_stress_drop.validate()

networks = {
    'station network': dict(geometry_df=stations_df,
                            gx=np.arange(-3000, 8000 + 250, 250),
                            gz=np.arange(250, 10000 + 250, 250),
                            slice_Y=0),
    'DAS cable': dict(geometry_df=cable_df,
                      gx=np.arange(-7000, 7000 + 250, 250),
                      gz=np.arange(250, 5000 + 250, 250),
                      slice_Y=250),
}

for name, network in networks.items():
    plane_points = pndmod.utils.generate_grid(x=network['gx'], y=np.array([network['slice_Y']]), z=network['gz'])
    for key, params in (('fixed', params_fixed), ('stress_drop', params_stress_drop)):
        start_time = time()
        network[key] = pndmod.core.get_mag_sensitivity(grid_coords=plane_points,
                                                       geometry_df=network['geometry_df'],
                                                       velocity_df=velocity_df,
                                                       params=params,
                                                       wave_mode='P')
        print(f"{name}, {key}: computation time {time() - start_time:.2f} seconds")
    change = network['stress_drop'] - network['fixed']
    print(f"{name}: change of the threshold with 1 MPa, median {np.nanmedian(change):+.2f}, "
          f"from {np.nanmin(change):+.2f} to {np.nanmax(change):+.2f}")

###############################################################################
# Plot magnitude sensitivity of the networks
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# The maps of each network with 100 Hz and with 1 MPa use the same colorbar
# range. The difference map shows the threshold with 1 MPa minus the threshold
# with 100 Hz.

for name, network in networks.items():
    both = np.concatenate([network['fixed'], network['stress_drop']])
    clb_range = (np.floor(np.nanmin(both) * 10) / 10, np.ceil(np.nanmax(both) * 10) / 10)
    view = f" at Y={network['slice_Y']} m: XZ view, P-wave"
    _ = pndvis.sensitivity.plot_sensitivity_slice(sens_data=network['fixed'], xi=network['gx'], zi=network['gz'],
                                                  plot_title=f"Magnitude sensitivity of the {name}, 100 Hz" + view,
                                                  clb_title="$M_w$",
                                                  clb_range=clb_range)
    _ = pndvis.sensitivity.plot_sensitivity_slice(sens_data=network['stress_drop'], xi=network['gx'],
                                                  zi=network['gz'],
                                                  plot_title=f"Magnitude sensitivity of the {name}, 1 MPa" + view,
                                                  clb_title="$M_w$",
                                                  clb_range=clb_range)
    change = network['stress_drop'] - network['fixed']
    limit = np.ceil(np.nanmax(np.abs(change)) * 20) / 20
    _ = pndvis.sensitivity.plot_sensitivity_slice(sens_data=change, xi=network['gx'], zi=network['gz'],
                                                  plot_title=f"Change of the threshold of the {name}" + view,
                                                  clb_title=r"$\Delta M_w$",
                                                  clb_range=(-limit, limit),
                                                  dcolormap='cmc.vik')

###############################################################################
# With a stress drop of 1 MPa, the threshold of the station network changes
# little: the stations detect events near Mw 0, whose corner frequency is close
# to 100 Hz, and mainly the omega-squared source spectrum increases the
# threshold. The threshold of the DAS cable increases much more: its thresholds
# are higher, so the corner frequencies of the events at the thresholds are
# far below 100 Hz.
