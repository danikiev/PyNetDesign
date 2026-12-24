r"""
13.1 Detection by any or by every geometry of a network
=======================================================
This is an example of computing magnitude sensitivity for a combined geometry with the
detection by any or by every geometry (option ``gd_mode``), each geometry with its own
number of receivers.

Test case 13:

* Geometry: the 3 surface stations and the 2 DAS cables in vertical boreholes of test case 4
* Velocity model: homogeneous, Vp = 4300 m/s, Vp/Vs = 1.73, Qp = 100, Qs = 50, rho = 2300 kg/m^3
* Processing: thresholds of the receivers of each geometry at one grid point, detectable magnitudes of the geometries along a line below the cables, and magnitude sensitivity with the three geometry detection modes (map at the depth of 2000 m and section through a cable).
"""

###############################################################################
# Load all necessary packages
# ---------------------------

import pynetdesign.visualization as pndvis
import pynetdesign.modelling as pndmod
import numpy as np
import matplotlib.pyplot as plt
import cmcrameri.cm as cmc
from matplotlib.lines import Line2D
from time import time

# sphinx_gallery_thumbnail_number = 1

#%%

###############################################################################
# Input
# -----

###############################################################################
# Read geometry and set the own numbers of receivers
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# Test case 4 has 3 surface stations and 2 DAS cables, DAS_1 and DAS_2, in
# vertical boreholes 2000 m apart, from the surface to the depth of 1000 m. Each
# cable has 51 channels, every 20 m. An event must be detected on 3 stations, or
# on 10 channels of a cable: ``set_parameters_geometry`` stores these own numbers
# of receivers in the attributes of each geometry, and ``combine_geometry``
# keeps them.

names = ['Stations', 'DAS_1', 'DAS_2']
station_geometry_df = pndmod.io.read_geometry('../data/homo/test_04/TMPL_net_geometryA.txt')
das_geometry_df_1 = pndmod.io.read_geometry('../data/homo/test_04/TMPL_net_geometryB.txt')
das_geometry_df_2 = pndmod.io.read_geometry('../data/homo/test_04/TMPL_net_geometryC.txt')

own_numbers = {'Stations': 3, 'DAS_1': 10, 'DAS_2': 10}
for name, geometry_df in zip(names, (station_geometry_df, das_geometry_df_1, das_geometry_df_2)):
    pndmod.io.set_parameters_geometry(geometry_df,
                                      min_stations_p=own_numbers[name],
                                      min_stations_s=own_numbers[name])

combined_geometry_df = pndmod.io.combine_geometry(station_geometry_df,
                                                  das_geometry_df_1,
                                                  das_geometry_df_2,
                                                  names=names)

for name in names:
    recovered = combined_geometry_df.recover(name)
    print(f"{name}: {len(recovered)} receivers, own numbers P {recovered.attrs['min_stations_p']}, "
          f"S {recovered.attrs['min_stations_s']}")

###############################################################################
# Read velocity model
# ^^^^^^^^^^^^^^^^^^^

velocity_df = pndmod.io.read_velocity('../data/homo/test_04/TMPL_velocity_model.txt')

print(velocity_df)
print(velocity_df.attrs)

#%%

###############################################################################
# Detection by one network, by any geometry or by every geometry
# --------------------------------------------------------------
# An event is detected with a phase where it reaches the detection amplitude on
# a minimum number :math:`N` of receivers, so the detectable magnitude of the
# phase is that of its :math:`N`-th most sensitive receiver. The option
# ``gd_mode`` of ``DetectionParameters`` sets how a combined geometry detects the
# event:
#
# * ``'single'``, the default: the receivers of all geometries form one
#   network, with the number :math:`N` of ``DetectionParameters``. Here, the 3
#   most sensitive receivers can be 2 channels of a cable and 1 station;
# * ``'any'``: at least one geometry must detect the event, with its own number
#   of receivers, so the smallest detectable magnitude of the geometries applies;
# * ``'all'``: every geometry must detect the event, with its own number of
#   receivers, so the largest detectable magnitude of the geometries applies.
#
# With both phases, the rules of Section :ref:`combined_geometries` of the
# methodology also apply to each phase. A geometry used alone also uses its own
# numbers.
#
# One computation gives the thresholds of all receivers
# (``get_mag_sensitivity_local``, geometry after geometry, as
# ``get_mag_sensitivity`` does it), and ``detection_thresholds`` gives the
# detectable magnitudes of each mode from them. Below, the P wave shows the
# modes.

# Minimum S/N for detection on individual receiver, and the minimum number of
# receivers of one network with gd_mode='single', as in test case 4
min_SNR = 2
min_stations = 3

params = pndmod.classes.DetectionParameters(min_SNR_p=min_SNR,
                                            min_SNR_s=min_SNR,
                                            min_stations_p=min_stations,
                                            min_stations_s=min_stations)
params.validate()
gd_modes = ('single', 'any', 'all')

def receiver_thresholds(points, wave_mode='P'):
    """Thresholds (Mw) of all receivers of the combined geometry at the grid points"""
    return np.concatenate([pndmod.core.get_mag_sensitivity_local(grid_coords=points,
                                                                 geometry_df=combined_geometry_df.recover(name),
                                                                 velocity_df=velocity_df,
                                                                 params=params,
                                                                 wave_mode=wave_mode)
                           for name in names], axis=2)

def mode_thresholds(Mw_min_stations, wave_mode='P'):
    """Detectable magnitudes of the combined geometry with each geometry detection mode"""
    return {gd_mode: pndmod.utils.detection_thresholds(Mw_min_stations,
                                                       min_stations_p=min_stations,
                                                       min_stations_s=min_stations,
                                                       wave_mode=wave_mode,
                                                       geometry_df=combined_geometry_df,
                                                       gd_mode=gd_mode)
            for gd_mode in gd_modes}

def geometry_thresholds(Mw_min_stations, wave_mode='P'):
    """Detectable magnitudes of each geometry alone, with its own numbers of receivers"""
    thresholds = {}
    for name in names:
        indices = pndmod.io.get_station_indices_from_combined_geometry(combined_geometry_df, name)
        thresholds[name] = pndmod.utils.detection_thresholds(Mw_min_stations[:, :, indices],
                                                             wave_mode=wave_mode,
                                                             geometry_df=combined_geometry_df.recover(name))
    return thresholds

# One grid point below DAS_1
point = np.array([[2500.0, 0.0, 2000.0]])
point_receivers = receiver_thresholds(point)
point_modes = mode_thresholds(point_receivers)
point_geometries = geometry_thresholds(point_receivers)
for name in names:
    print(f"Grid point X = 2500 m, Y = 0 m, Z = 2000 m, {name} (own number {own_numbers[name]}): "
          f"P Mw {point_geometries[name]['P'][0]:.2f}")
for gd_mode in gd_modes:
    print(f"Grid point, gd_mode='{gd_mode}': P Mw {point_modes[gd_mode]['P'][0]:.2f}")

# A horizontal line across both cables at the depth of 2000 m
y_line = np.arange(-3000.0, 7000.0 + 50, 50)
line_points = np.column_stack([np.full_like(y_line, 2500.0), y_line, np.full_like(y_line, 2000.0)])
line_receivers = receiver_thresholds(line_points)
line_modes = mode_thresholds(line_receivers)
line_geometries = geometry_thresholds(line_receivers)

# The map at the depth of 2000 m, with both phases, and the section Y = 0 m
# through DAS_1 and the 2 stations on both sides of it
gx = gy = np.arange(-3000, 8000 + 100, 100)
gx_section = np.arange(-500, 5500 + 100, 100)
gz = np.arange(100, 5000 + 100, 100)
slice_Z = 2000
slice_Y = 0
Z_plane_points = pndmod.utils.generate_grid(x=gx, y=gy, z=np.array([slice_Z]))
Y_plane_points = pndmod.utils.generate_grid(x=gx_section, y=np.array([slice_Y]), z=gz)
start_time = time()
map_modes = mode_thresholds(receiver_thresholds(Z_plane_points, wave_mode='PS'), wave_mode='PS')
section_modes = mode_thresholds(receiver_thresholds(Y_plane_points))
end_time = time()
print(f"Computation time: {end_time - start_time:.2f} seconds")

all_minus_single = map_modes['all']['P'] - map_modes['single']['P']
any_minus_single = section_modes['any']['P'] - section_modes['single']['P']
print(f"Map, P, 'all' minus 'single': from {np.nanmin(all_minus_single):.2f} to {np.nanmax(all_minus_single):.2f}")
print(f"Section, P, 'any' minus 'single': largest {np.nanmax(any_minus_single):.2f}, "
      f"{int(np.sum(any_minus_single > 0.05))} of {any_minus_single.size} cells above 0.05")

###############################################################################
# Plot the detection by one network, by any geometry or by every geometry
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

colors = {'Stations': '#0072b2', 'DAS_1': '#e69f00', 'DAS_2': '#cc79a7'}
ink = '#333333'
arrow = dict(arrowstyle='->', color=ink)

fig = plt.figure(figsize=(13, 10.5), constrained_layout=True)
grid_spec = fig.add_gridspec(2, 2)

# (a) One grid point: the thresholds of the receivers of each geometry, sorted
ax = fig.add_subplot(grid_spec[0, 0])
pooled = np.sort(point_receivers[0, 0])
ax.plot(np.arange(1, pooled.size + 1), pooled, color='0.8', lw=6, solid_capstyle='butt', zorder=1)
for name in names:
    indices = pndmod.io.get_station_indices_from_combined_geometry(combined_geometry_df, name)
    receivers = np.sort(point_receivers[0, 0, indices])
    ax.plot(np.arange(1, receivers.size + 1), receivers, color=colors[name], lw=2,
            marker='o' if receivers.size < 5 else None, ms=4, zorder=3)
    ax.plot(own_numbers[name], point_geometries[name]['P'][0], 'o', color=colors[name], ms=10, mec='white',
            mew=1.5, zorder=5)
single, any_, all_ = (point_modes[gd_mode]['P'][0] for gd_mode in gd_modes)
ax.plot(min_stations, single, 's', mfc='white', mec='0.3', mew=2, ms=9, zorder=6)
ax.annotate(f"all: the largest, $M_w$ {all_:.2f}", xy=(own_numbers['DAS_2'], all_),
            xytext=(16, all_ - 0.2), color=ink, arrowprops=arrow, va='center')
ax.annotate(f"any: the smallest, $M_w$ {any_:.2f}", xy=(own_numbers['DAS_1'], any_),
            xytext=(14, any_ - 0.1), color=ink, arrowprops=arrow, va='center')
ax.annotate(f"single: receiver {min_stations} of all, $M_w$ {single:.2f}", xy=(min_stations, single),
            xytext=(4, single - 0.15), color=ink, arrowprops=arrow, va='center')
ax.set_xscale('log')
ax.set_xlim(1, pooled.size * 1.05)
ax.set_ylim(pooled[0] - 0.22, pooled[-1] + 0.42)
ax.set_xlabel('receivers, sorted from the most sensitive')
ax.set_ylabel('smallest $M_w$ that the receiver records (P)')
ax.set_title('(a) One grid point: X = 2500 m, Y = 0 m, Z = 2000 m', loc='left')
handles = ([Line2D([], [], color=colors[name], lw=2, label=f'{name}, own number {own_numbers[name]}')
            for name in names]
           + [Line2D([], [], color='0.8', lw=6, label=f'all receivers, number {min_stations}'),
              Line2D([], [], ls='', marker='o', color='0.5', ms=9, mec='white', label='detectable $M_w$ of a geometry'),
              Line2D([], [], ls='', marker='s', mfc='white', mec='0.3', mew=2, ms=8,
                     label='detectable $M_w$ of all receivers')])
ax.legend(handles=handles, loc='upper left', ncol=2, edgecolor='0.85', fontsize=9)
ax.grid(True, color='0.9')

# (b) Across both cables: the detectable magnitude of each geometry and of the three modes
ax = fig.add_subplot(grid_spec[0, 1])
ax.plot(y_line, line_modes['all']['P'], color='0.8', lw=7, solid_capstyle='butt', label='all: the largest')
ax.plot(y_line, line_modes['any']['P'], color='0.15', lw=2.2, ls=(0, (4, 2)), label='any: the smallest')
ax.plot(y_line, line_modes['single']['P'], color='0.15', lw=1.4, ls=':', label=f'single: receiver {min_stations} of all')
for name in names:
    ax.plot(y_line, line_geometries[name]['P'], color=colors[name], lw=1.6)
for name, offset, align in (('Stations', 0.06, 'bottom'), ('DAS_1', -0.06, 'top'), ('DAS_2', 0.06, 'bottom')):
    ax.text(y_line[0] + 100, line_geometries[name]['P'][0] + offset, name, color=ink, va=align)
for name in names[1:]:
    ax.axvline(combined_geometry_df.recover(name)['Y'].iloc[0], color='0.6', lw=0.8, ls=':')
ax.set_xlim(y_line[0], y_line[-1])
ax.set_xlabel('Y (m) at X = 2500 m and Z = 2000 m')
ax.set_ylabel('detectable $M_w$ (P)')
ax.set_title('(b) Below both cables, across them', loc='left')
ax.legend(loc='upper center', edgecolor='0.85')
ax.grid(True, color='0.9')

# (c) Map at Z = 2000 m: 'all' minus 'single'; (d) section at Y = 0 m: 'any' minus 'single'
stations, cables = combined_geometry_df.recover('Stations'), [combined_geometry_df.recover(name) for name in names[1:]]
cmap = cmc.bilbao.with_extremes(bad='0.85')
for column, (title, difference, extent, view) in enumerate((
        (f"(c) all minus single, map at Z = {slice_Z} m",
         all_minus_single.reshape(len(gx), len(gy)).T, [gx[0] - 50, gx[-1] + 50, gy[0] - 50, gy[-1] + 50], 'map'),
        (f"(d) any minus single, section at Y = {slice_Y} m",
         any_minus_single.reshape(len(gx_section), len(gz)).T,
         [gx_section[0] - 50, gx_section[-1] + 50, gz[-1] + 50, gz[0] - 50], 'section'))):
    ax = fig.add_subplot(grid_spec[1, column])
    image = ax.imshow(difference, origin='lower' if view == 'map' else 'upper', extent=extent, cmap=cmap,
                      interpolation='nearest', vmin=0)
    if view == 'map':
        ax.scatter(stations['X'], stations['Y'], marker='^', s=130, facecolors='white', edgecolors='black', zorder=5)
        for name, cable in zip(names[1:], cables):
            ax.scatter(cable['X'].iloc[0], cable['Y'].iloc[0], marker='o', s=80, facecolors='white',
                       edgecolors='black', zorder=5)
            ax.text(cable['X'].iloc[0] + 200, cable['Y'].iloc[0], name, color='black', va='center')
        ax.set_ylabel('Y (m)')
    else:
        on_section = stations['Y'] == slice_Y
        ax.scatter(stations['X'][on_section], stations['Z'][on_section], marker='^', s=130, facecolors='white',
                   edgecolors='black', zorder=5, clip_on=False)
        ax.plot(cables[0]['X'], cables[0]['Z'], color='black', lw=3)
        ax.text(cables[0]['X'].iloc[0] + 120, -120, 'DAS_1', color='black', va='center')
        ax.set_ylim(gz[-1] + 50, -250)
        ax.set_ylabel('Z (m)')
    fig.colorbar(image, ax=ax, label=r'$\Delta M_w$ (P)', shrink=0.85, pad=0.02)
    ax.set_xlabel('X (m)')
    ax.set_title(title, loc='left')

plt.show()

###############################################################################
# How to read the figure:
#
# * Panel (a): at one grid point below DAS_1, each coloured curve gives the
#   thresholds of the receivers of one geometry, sorted from the most sensitive
#   receiver. The gray band gives those of all receivers together. The dot on a
#   curve is the detectable magnitude of the geometry with its own number of
#   receivers: the 3rd station and the 10th channel of a cable. ``'single'``
#   takes the 3rd receiver of all receivers (square), ``'any'`` the smallest dot,
#   here that of DAS_1, and ``'all'`` the largest dot, that of DAS_2.
# * Panel (b): along a horizontal line across both cables at the depth of
#   2000 m, the coloured curves give the detectable magnitude of each geometry.
#   ``'any'`` (dashed) follows the lowest curve: near a cable that of the cable,
#   and else that of the stations. ``'all'`` (gray band) follows the highest
#   curve. ``'single'`` (dotted) is the same as ``'any'`` along most of the line.
#   Near a cable, it lies below all curves, because any 3 receivers are enough,
#   for example 3 channels of the cable, which needs 10 of them alone.
# * Panel (c): the detection by every geometry needs about one magnitude unit
#   more than the detection by one network. The difference is smallest between
#   the cables, where both cables are near the event.
# * Panel (d): ``'any'`` gives the magnitude of ``'single'`` in most cells,
#   because the 3 stations detect the event alone. Near and below DAS_1, any 3
#   channels or stations are enough for ``'single'``, but ``'any'`` needs 10
#   channels or all 3 stations, so it gives a larger magnitude there.

#%%

###############################################################################
# Magnitude sensitivity of the three modes
# ----------------------------------------
# The maps use both phases, ``'P and S'``. With the option ``gd_mode`` of
# ``DetectionParameters``, ``get_mag_sensitivity`` gives the maps of the
# three modes.

Z_slice_mag_sens = {}
start_time = time()
for gd_mode in gd_modes:
    params_mode = pndmod.classes.DetectionParameters(min_SNR_p=min_SNR,
                                                     min_SNR_s=min_SNR,
                                                     min_stations_p=min_stations,
                                                     min_stations_s=min_stations,
                                                     gd_mode=gd_mode)
    Z_slice_mag_sens[gd_mode] = pndmod.core.get_mag_sensitivity(grid_coords=Z_plane_points,
                                                                geometry_df=combined_geometry_df,
                                                                velocity_df=velocity_df,
                                                                params=params_mode,
                                                                wave_mode='PS')
    print(f"gd_mode='{gd_mode}': median Mw {np.nanmedian(Z_slice_mag_sens[gd_mode]):.2f}; "
          f"the same map as from detection_thresholds: "
          f"{np.array_equal(Z_slice_mag_sens[gd_mode], map_modes[gd_mode]['P and S'], equal_nan=True)}")
end_time = time()
print(f"Computation time: {end_time - start_time:.2f} seconds")
for gd_mode in ('any', 'all'):
    difference = Z_slice_mag_sens[gd_mode] - Z_slice_mag_sens['single']
    print(f"'{gd_mode}' minus 'single': median {np.nanmedian(difference):.2f}, "
          f"from {np.nanmin(difference):.2f} to {np.nanmax(difference):.2f}")

###############################################################################
# Plot magnitude sensitivity of the three modes
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# ``plot_sensitivity_comparison`` draws the three maps side by side, with the
# same colors and one colorbar. The cells without a magnitude are gray.

_ = pndvis.sensitivity.plot_sensitivity_comparison(sensitivity_data=list(Z_slice_mag_sens.values()),
                                                   panel_titles=[f"gd_mode='{gd_mode}'" for gd_mode in gd_modes],
                                                   xi=gx, yi=gy,
                                                   geometry_dfs=[combined_geometry_df] * 3,
                                                   plot_title=f"Magnitude sensitivity, P and S at depth {slice_Z} m: Map view",
                                                   clb_title="$M_w$",
                                                   station_marker_size=60,
                                                   plot_names=False)

###############################################################################
# With ``'any'``, the map is nearly that of ``'single'``: the 3 stations detect
# the event with smaller magnitudes than the cables in most of the map. With
# ``'all'``, the cables must also detect the event with 10 channels each, so the
# network detects only larger events, most of all far from a cable.
