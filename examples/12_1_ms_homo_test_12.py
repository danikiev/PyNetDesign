r"""
12.1 Magnitude sensitivity for homogeneous model: test case 12
==============================================================
This is an example of computing magnitude sensitivity with the detection by the
P or the S wave (option ``detection_phases``).

Test case 12:

* Geometry: the DAS cable in the vertical borehole of test case 3
* Velocity model: homogeneous, Vp = 4300 m/s, Vp/Vs = 1.73, Qp = 100, Qs = 50, rho = 2300 kg/m^3
* Processing: thresholds of the channels at one grid point, detectable magnitudes of the P and S waves along a line across the axis of the cable, and magnitude sensitivity with the detection by both phases and by at least one phase (grid slice through the axis of the cable).
"""

###############################################################################
# Load all necessary packages
# ---------------------------

import pynetdesign.visualization as pndvis
import pynetdesign.modelling as pndmod
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from time import time

# sphinx_gallery_thumbnail_number = 1

#%%

###############################################################################
# Input
# -----

###############################################################################
# Read geometry
# ^^^^^^^^^^^^^
# The DAS cable of test case 3 records the strain from the surface to the depth
# of 1000 m, with a channel every 10 m and a gauge length of 10 m.

geometry_df = pndmod.io.read_geometry('../data/homo/test_03/TMPL_net_geometryA.txt')

print(geometry_df)
print(geometry_df.attrs)

###############################################################################
# Read velocity model
# ^^^^^^^^^^^^^^^^^^^

velocity_df = pndmod.io.read_velocity('../data/homo/test_03/TMPL_velocity_model.txt')

print(velocity_df)
print(velocity_df.attrs)

#%%

###############################################################################
# Detection with the P or the S wave
# ----------------------------------
# An event is detected with a phase where it reaches the detection amplitude on
# a minimum number :math:`N` of receivers, so the detectable magnitude of the
# phase is that of its :math:`N`-th most sensitive receiver. The option
# ``detection_phases`` sets the phases with which the event must be detected:
#
# * ``'P and S'``, the default with both phases (``wave_mode='PS'``): the event
#   must be detected with both phases, so the larger of the two detectable
#   magnitudes applies;
# * ``'P or S'``: the event must be detected with at least one phase, so the
#   smaller of the two detectable magnitudes applies;
# * ``'P'`` or ``'S'``: the event must be detected with this phase.
#
# A phase that fewer than :math:`N` receivers can record has no detectable
# magnitude and does not detect the event. ``'P or S'`` then takes the other
# phase, and ``'P and S'`` gives no magnitude (Section
# :ref:`network_detectability` of the methodology). A channel cannot record a
# phase whose polarization is perpendicular to the fiber, as for the S wave
# that travels along a vertical cable.
#
# One computation with both phases gives the thresholds of all channels
# (``get_mag_sensitivity_local``), and ``detection_thresholds`` gives the
# detectable magnitudes of all choices from them.

# Minimum S/N for detection on individual channel, and minimum number of
# channels on which an event must be detected, as in test case 3
min_SNR = 2
min_stations = 3

params = pndmod.classes.DetectionParameters(min_SNR_p=min_SNR,
                                            min_SNR_s=min_SNR,
                                            min_stations_p=min_stations,
                                            min_stations_s=min_stations)
params.validate()

def channel_thresholds(points):
    """Thresholds of the channels (Mw) for the P and S waves at the grid points"""
    return pndmod.core.get_mag_sensitivity_local(grid_coords=points,
                                                 geometry_df=geometry_df,
                                                 velocity_df=velocity_df,
                                                 params=params,
                                                 wave_mode='PS')

def cable_thresholds(Mw_min_stations):
    """Detectable magnitudes of the cable for all choices of the detection phases"""
    return pndmod.utils.detection_thresholds(Mw_min_stations,
                                             min_stations_p=min_stations,
                                             min_stations_s=min_stations,
                                             wave_mode='PS')

# One grid point beside the cable
point = np.array([[1500.0, 0.0, 1500.0]])
point_channels = channel_thresholds(point)
point_thresholds = cable_thresholds(point_channels)
for choice in ('P', 'S', 'P and S', 'P or S'):
    print(f"Grid point X = 1500 m, Z = 1500 m, {choice}: Mw {point_thresholds[choice][0]:.2f}")

# A horizontal line across the axis of the cable at the depth of 3000 m
x_line = np.arange(-3000.0, 3000.0 + 25, 25)
line_points = np.column_stack([x_line, np.zeros_like(x_line), np.full_like(x_line, 3000.0)])
line_thresholds = cable_thresholds(channel_thresholds(line_points))

# The slice Y = 0 m through the axis of the cable
gx = np.arange(-7000, 7000 + 100, 100)
gz = np.arange(100, 5000 + 100, 100)
slice_Y = 0
Y_plane_points = pndmod.utils.generate_grid(x=gx, y=np.array([slice_Y]), z=gz)
start_time = time()
slice_thresholds = cable_thresholds(channel_thresholds(Y_plane_points))
end_time = time()
print(f"Computation time: {end_time - start_time:.2f} seconds")

# Phase that decides the detection by the P or the S wave on the slice
p, s = slice_thresholds['P'], slice_thresholds['S']
deciding_phase = np.full(p.shape, np.nan)
deciding_phase[np.isfinite(p) & np.isfinite(s) & (p < s)] = 0    # P decides
deciding_phase[np.isfinite(p) & np.isfinite(s) & (s <= p)] = 1   # S decides
deciding_phase[np.isfinite(p) & np.isnan(s)] = 2                 # only P: S is not recorded
for value, name in enumerate(('P decides', 'S decides', 'only P')):
    print(f"{name}: {int(np.sum(deciding_phase == value))} of {p.size} cells")

###############################################################################
# Plot the detection with the P or the S wave
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

colors = {'P': '#1f77b4', 'S': '#ff7f0e', 'only P': '#7b4fa0'}
ink = '#333333'

fig = plt.figure(figsize=(13, 10.5), constrained_layout=True)
grid_spec = fig.add_gridspec(2, 2)

# (a) One grid point: the thresholds of the channels, sorted from the most sensitive
ax = fig.add_subplot(grid_spec[0, 0])
rank = np.arange(1, point_channels.shape[2] + 1)
p_sorted, s_sorted = np.sort(point_channels[0, 0]), np.sort(point_channels[1, 0])
ax.plot(rank, p_sorted, color=colors['P'], lw=2)
ax.plot(rank, s_sorted, color=colors['S'], lw=2)
p_n, s_n = point_thresholds['P'][0], point_thresholds['S'][0]
ax.axvline(min_stations, color='0.6', lw=1, ls=':')
ax.plot(min_stations, p_n, 'o', color=colors['P'], ms=9, mec='white', mew=1.5, zorder=5)
ax.plot(min_stations, s_n, 'o', color=colors['S'], ms=9, mec='white', mew=1.5, zorder=5)
ax.annotate(f"P and S: $M_w$ {max(p_n, s_n):.2f}, the larger", xy=(min_stations, max(p_n, s_n)),
            xytext=(6, max(p_n, s_n) + 0.14), color=ink, arrowprops=dict(arrowstyle='->', color=ink), va='center')
ax.annotate(f"P or S: $M_w$ {min(p_n, s_n):.2f}, the smaller", xy=(min_stations, min(p_n, s_n)),
            xytext=(6, min(p_n, s_n) + 0.14), color=ink, arrowprops=dict(arrowstyle='->', color=ink), va='center')
ax.text(rank[-1] * 0.9, np.nanmax(p_sorted), 'P', color=ink, ha='right', va='bottom', fontsize=12)
ax.text(rank[-1] * 0.9, np.nanmax(s_sorted), 'S', color=ink, ha='right', va='bottom', fontsize=12)
ax.text(min_stations * 1.06, np.nanmin(s_sorted) - 0.1, f'channel {min_stations}: N = {min_stations}',
        color='0.4', fontsize=9, va='bottom')
ax.set_xscale('log')
ax.set_xlim(1, rank[-1])
ax.set_ylim(np.nanmin(s_sorted) - 0.12, np.nanmax(p_sorted) + 0.08)
ax.set_xlabel('channels, sorted from the most sensitive')
ax.set_ylabel('smallest $M_w$ that the channel records')
ax.set_title('(a) One grid point: X = 1500 m, Z = 1500 m', loc='left')
ax.grid(True, color='0.9')

# (b) Across the axis of the cable: the detectable magnitudes of P and S and the two choices
ax = fig.add_subplot(grid_spec[0, 1])
p_line, s_line = line_thresholds['P'], line_thresholds['S']
ax.plot(x_line, line_thresholds['P and S'], color='0.75', lw=7, solid_capstyle='butt', label='P and S: the larger')
ax.plot(x_line, line_thresholds['P or S'], color='0.25', lw=2.5, ls=(0, (4, 2)), label='P or S: the smaller')
ax.plot(x_line, p_line, color=colors['P'], lw=1.6, label='P')
ax.plot(x_line, s_line, color=colors['S'], lw=1.6, label='S')
low = np.nanmin(line_thresholds['P or S']) - 0.55
high = np.nanmax(line_thresholds['P and S']) + 0.25
p_decides = np.isfinite(p_line) & ~(s_line <= p_line)
ax.fill_between(x_line, low, high, where=p_decides, color=colors['P'], alpha=0.08, lw=0)
ax.annotate('S is not recorded\non the axis of the cable', xy=(0, np.interp(0, x_line, p_line)),
            xytext=(700, high - 0.15), color=ink, arrowprops=dict(arrowstyle='->', color=ink), va='top')
ax.text(x_line[-1] - 60, p_line[-1] + 0.04, 'P', color=ink, ha='right', va='bottom', fontsize=12)
ax.text(x_line[-1] - 60, s_line[-1] - 0.04, 'S', color=ink, ha='right', va='top', fontsize=12)
ax.set_xlim(x_line[0], x_line[-1])
ax.set_ylim(low, high)
ax.set_xlabel('X (m) at the depth of 3000 m')
ax.set_ylabel(f'detectable $M_w$ of the cable ({min_stations} channels)')
ax.set_title('(b) Across the axis of the cable at Z = 3000 m', loc='left')
ax.legend(loc='lower center', ncol=2, edgecolor='0.85')
ax.grid(True, color='0.9')

# (c) The slice through the axis of the cable: the phase that decides P or S
ax = fig.add_subplot(grid_spec[1, :])
cmap = ListedColormap([colors['P'], colors['S'], colors['only P']]).with_extremes(bad='0.85')
ax.imshow(deciding_phase.reshape(len(gx), len(gz)).T, origin='upper', cmap=cmap,
          norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5], 3), interpolation='nearest',
          extent=[gx[0] - 50, gx[-1] + 50, gz[-1] + 50, gz[0] - 50])
ax.plot(geometry_df['X'], geometry_df['Z'], color='black', lw=3)
ax.text(150, 600, 'cable', color='black', va='center')
ax.set_ylim(gz[-1] + 50, 0)
ax.set_xlabel('X (m)')
ax.set_ylabel('Z (m)')
ax.set_title(f'(c) Phase that decides P or S, slice Y = {slice_Y} m', loc='left')
handles = [Patch(color=colors['P'], label='P: P or S takes P'),
           Patch(color=colors['S'], label='S: P or S takes S'),
           Patch(color=colors['only P'], label='only P: S is not recorded,\nP and S gives no magnitude')]
ax.legend(handles=handles, loc='lower left', edgecolor='0.85', framealpha=0.95)

plt.show()

###############################################################################
# How to read the figure:
#
# * Panel (a): at one grid point, each curve gives the thresholds of the
#   channels for one phase, sorted from the most sensitive channel. The 3rd
#   channel gives the detectable magnitude of the phase (dots). Here S has the
#   smaller detectable magnitude, so ``'P or S'`` takes S, and ``'P and S'``
#   takes P.
# * Panel (b): along a horizontal line across the axis of the cable, the gray
#   band gives ``'P and S'``, which follows the upper of the two curves, and the
#   dashed line gives ``'P or S'``, which follows the lower one. Near the axis
#   (shaded), P has the smaller detectable magnitude: the S wave travels almost
#   along the fiber, and its polarization is almost perpendicular to it. On the
#   axis, no channel records S, so ``'P and S'`` gives no magnitude, and
#   ``'P or S'`` gives that of P.
# * Panel (c): on the slice through the axis of the cable, ``'P or S'`` takes
#   S in most cells. It takes P in a cone below the cable, and P alone on the
#   axis (purple), where ``'P and S'`` gives no magnitude.

#%%

###############################################################################
# Magnitude sensitivity with both phases and with at least one phase
# ------------------------------------------------------------------
# The maps come from the same computation as panel (c). With the option
# ``detection_phases`` of ``DetectionParameters``, ``get_mag_sensitivity`` gives
# the same map of ``'P or S'``.

params_p_or_s = pndmod.classes.DetectionParameters(min_SNR_p=min_SNR,
                                                   min_SNR_s=min_SNR,
                                                   min_stations_p=min_stations,
                                                   min_stations_s=min_stations,
                                                   detection_phases='P or S')
start_time = time()
Y_slice_mag_sens_p_or_s = pndmod.core.get_mag_sensitivity(grid_coords=Y_plane_points,
                                                          geometry_df=geometry_df,
                                                          velocity_df=velocity_df,
                                                          params=params_p_or_s,
                                                          wave_mode='PS')
end_time = time()
print(f"Computation time: {end_time - start_time:.2f} seconds")
print("The same map as from detection_thresholds:",
      np.array_equal(Y_slice_mag_sens_p_or_s, slice_thresholds['P or S'], equal_nan=True))

Y_slice_mag_sens_p_and_s = slice_thresholds['P and S']
difference = Y_slice_mag_sens_p_and_s - Y_slice_mag_sens_p_or_s
print(f"P and S minus P or S: median {np.nanmedian(difference):.2f}, largest {np.nanmax(difference):.2f}")
print("Cells with a magnitude only with P or S:",
      int(np.sum(np.isnan(Y_slice_mag_sens_p_and_s) & np.isfinite(Y_slice_mag_sens_p_or_s))))

###############################################################################
# Plot magnitude sensitivity with both phases and with at least one phase
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# The two maps use the same colorbar range. The cells without a magnitude are
# gray. The third map shows ``'P and S'`` minus ``'P or S'``.

both = np.concatenate([Y_slice_mag_sens_p_and_s, Y_slice_mag_sens_p_or_s])
clb_range = (np.floor(np.nanmin(both) * 10) / 10, np.ceil(np.nanmax(both) * 10) / 10)
view = f" at Y={slice_Y} m: XZ view"

_ = pndvis.sensitivity.plot_sensitivity_slice(sens_data=Y_slice_mag_sens_p_and_s, xi=gx, zi=gz,
                                              geometry_df=geometry_df,
                                              plot_title="Magnitude sensitivity, P and S" + view,
                                              clb_title="$M_w$",
                                              clb_range=clb_range,
                                              station_marker_size=1,
                                              plot_names=False)

_ = pndvis.sensitivity.plot_sensitivity_slice(sens_data=Y_slice_mag_sens_p_or_s, xi=gx, zi=gz,
                                              geometry_df=geometry_df,
                                              plot_title="Magnitude sensitivity, P or S" + view,
                                              clb_title="$M_w$",
                                              clb_range=clb_range,
                                              station_marker_size=1,
                                              plot_names=False)

_ = pndvis.sensitivity.plot_sensitivity_slice(sens_data=difference, xi=gx, zi=gz,
                                              geometry_df=geometry_df,
                                              plot_title="P and S minus P or S" + view,
                                              clb_title=r"$\Delta M_w$",
                                              clb_range=(0, np.ceil(np.nanmax(difference) * 10) / 10),
                                              station_marker_size=1,
                                              plot_names=False)

###############################################################################
# With ``'P or S'``, the cable detects smaller events in the whole slice: the
# detectable magnitude is that of S in most cells and that of P in the cone
# below the cable. On the axis of the cable, where no channel records S, only
# ``'P or S'`` gives a magnitude.
