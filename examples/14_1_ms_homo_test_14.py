r"""
14.1 Plane-wave free-surface factor
===================================
This is an example of computing magnitude sensitivity with the plane-wave free-surface
factor (option ``fs_factor``). The option is experimental and may change in a later
release.

Test case 14:

* Geometry: the 3 surface stations of test case 1 and the DAS cable in the vertical borehole of test case 3, as two networks
* Velocity model: homogeneous, Vp = 4300 m/s, Vp/Vs = 1.73, Qp = 100, Qs = 50, rho = 2300 kg/m^3
* Processing: plane-wave free-surface factor of a station against the angle of incidence and of the channels of the cable against their depth; magnitude sensitivity of both networks for the P wave with the constant and with the plane-wave factor (map at the depth of 1000 m and section through the cable).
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
# Read geometries
# ^^^^^^^^^^^^^^^
# The stations of test case 1 are on the surface. The DAS cable of test case 3
# has a channel every 10 m from the surface to the depth of 1000 m and a gauge
# length of 10 m.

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

velocity_df = pndmod.io.read_velocity('../data/homo/test_01/TMPL_velocity_model.txt')

print(velocity_df)
print(velocity_df.attrs)

v_p = velocity_df.at[0, 'Vp']
v_s = v_p / velocity_df.at[0, 'VpVsRatio']
Q_p = velocity_df.at[0, 'Qp']
Q_s = velocity_df.at[0, 'Qs']

#%%

###############################################################################
# Free-surface factor
# -------------------
# The free surface reflects the waves that reach it, so a receiver at or near
# the surface records the incident and the reflected waves together. The
# free-surface factor :math:`F` is the peak of this record divided by the peak of
# the record of the incident wave alone. The option ``fs_factor`` of
# ``DetectionParameters`` selects it:
#
# * ``'constant'``, the default: :math:`F = 2` for the receivers on the surface
#   and :math:`F = 1` for all others, as for waves that arrive at a station from
#   directly below;
# * ``'plane_wave'``: each receiver gets its own factor for its depth, the
#   phase, the angle of incidence and the pulse of the event (Section
#   :ref:`free_surface_boundary_condition` of the methodology).
#
# ``compute_free_surface_coefficients`` gives the factors. The first call with
# ``'plane_wave'`` compiles its core with Numba, which takes some seconds.

def plane_wave_factors(geometry_df, points, corner_frequency, phases=('P',)):
    """Plane-wave free-surface factors of the receivers for the events at the grid points"""
    receiver_coords = geometry_df[['X', 'Y', 'Z']].values
    distances = np.linalg.norm(points[:, np.newaxis] - receiver_coords, axis=2)
    t_star = {phase: distances / (v_p * Q_p if phase == 'P' else v_s * Q_s) for phase in phases}
    return pndmod.utils.compute_free_surface_coefficients(station_coords=receiver_coords,
                                                          grid_coords=points,
                                                          geometry_df=geometry_df,
                                                          fs_factor='plane_wave',
                                                          phases=phases,
                                                          v_p=v_p,
                                                          v_s=v_s,
                                                          t_star=t_star,
                                                          corner_frequency=corner_frequency)

# A three-component and a vertical-component station at the surface, with the
# events at 2000 m from them and the default corner frequency of 100 Hz
two_stations_df = stations_df.iloc[[0, 0]].copy()
two_stations_df['Components'] = ['3C', 'Z']
angles = np.arange(0.0, 90.0, 1.0)
arc_points = 2000.0 * np.column_stack([np.sin(np.radians(angles)), np.zeros_like(angles), np.cos(np.radians(angles))])
station_factors = plane_wave_factors(two_stations_df, arc_points, corner_frequency=100.0, phases=('P', 'SV'))
for angle in (0, 30, 60, 85):
    print(f"Angle of incidence {angle} degrees: "
          + "; ".join(f"{name} P {station_factors['P'][angle, i]:.2f}, SV {station_factors['SV'][angle, i]:.2f}"
                      for i, name in enumerate(('three components', 'vertical component'))))

# The channels of the cable, with the events directly below it. The length of the
# pulse follows the magnitude, with a stress drop of 1 MPa
event_below = np.array([[0.0, 0.0, 3000.0]])
channel_factors = {}
for mw in (-1, 1, 3):
    corner_frequency = pndmod.utils.calculate_corner_frequency(pndmod.utils.calculate_seismic_moment(Mw=mw),
                                                               v_s, 1e6, 'P')
    channel_factors[mw] = plane_wave_factors(cable_df, event_below, corner_frequency)['P'][0]
    changed = cable_df['Z'][np.abs(channel_factors[mw] - 1) > 0.05].max()
    print(f"Mw {mw}, corner frequency {corner_frequency:.0f} Hz: factor of the top channel "
          f"{channel_factors[mw][0]:.2f}, largest factor {channel_factors[mw].max():.2f}, "
          f"more than 5 % from 1 down to {changed:.0f} m")

###############################################################################
# Change of the detectable magnitude
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# An event must be detected with the P wave on 3 receivers. The map of the
# station network is at the depth of 1000 m, and the section of the DAS cable
# goes through the cable.

min_SNR = 2
min_stations = 3
params = {fs_factor: pndmod.classes.DetectionParameters(min_SNR_p=min_SNR,
                                                        min_SNR_s=min_SNR,
                                                        min_stations_p=min_stations,
                                                        min_stations_s=min_stations,
                                                        fs_factor=fs_factor)
          for fs_factor in ('constant', 'plane_wave')}

gx = gy = np.arange(-3000, 8000 + 100, 100)
gx_section = np.arange(-4950, 4950 + 100, 100)
gz = np.arange(50, 4950 + 100, 100)
slice_Z = 1000
slice_Y = 0
networks = {
    'station network': dict(geometry_df=stations_df,
                            points=pndmod.utils.generate_grid(x=gx, y=gy, z=np.array([slice_Z]))),
    'DAS cable': dict(geometry_df=cable_df,
                      points=pndmod.utils.generate_grid(x=gx_section, y=np.array([slice_Y]), z=gz)),
}

for name, network in networks.items():
    for fs_factor in params:
        params[fs_factor].validate()
        start_time = time()
        network[fs_factor] = pndmod.core.get_mag_sensitivity(grid_coords=network['points'],
                                                             geometry_df=network['geometry_df'],
                                                             velocity_df=velocity_df,
                                                             params=params[fs_factor],
                                                             wave_mode='P')
        print(f"{name}, {fs_factor}: computation time {time() - start_time:.2f} seconds")
    network['change'] = network['plane_wave'] - network['constant']
    print(f"{name}: plane-wave minus constant factor, median {np.nanmedian(network['change']):+.2f}, "
          f"from {np.nanmin(network['change']):+.2f} to {np.nanmax(network['change']):+.2f}")

###############################################################################
# Plot the free-surface factor and its effect
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

colors = {'P': '#0072b2', 'SV': '#e69f00'}
tones = {-1: '#86b6ef', 1: '#3987e5', 3: '#184f95'}

fig = plt.figure(figsize=(13, 10.5), constrained_layout=True)
rows = fig.add_gridspec(2, 1)
top, bottom = rows[0].subgridspec(1, 2), rows[1].subgridspec(1, 2, width_ratios=[1, 1.8])

# (a) A station at the surface, against the angle of incidence
ax = fig.add_subplot(top[0])
ax.axhline(2, color='0.8', lw=6)
for phase, color in colors.items():
    for i, style in enumerate(('-', (0, (4, 2)))):
        ax.plot(angles, station_factors[phase][:, i], color=color, lw=2, ls=style)
ax.set_xlim(0, 90)
ax.set_ylim(0, 5)
ax.set_xlabel('angle of incidence from the vertical (°)')
ax.set_ylabel('free-surface factor $F$')
ax.set_title('(a) Station at the surface, events at 2 km', loc='left')
handles = [Line2D([], [], color=colors['P'], lw=2, label='P'),
           Line2D([], [], color=colors['SV'], lw=2, label='SV'),
           Line2D([], [], color='0.4', lw=2, label='three components'),
           Line2D([], [], color='0.4', lw=2, ls=(0, (4, 2)), label='vertical component'),
           Line2D([], [], color='0.8', lw=6, label='constant factor')]
ax.legend(handles=handles, loc='upper left', edgecolor='0.85')
ax.grid(True, color='0.9')

# (b) The channels of the vertical cable, against their depth
ax = fig.add_subplot(top[1])
ax.axvline(1, color='0.8', lw=6, label='constant factor')
for mw, tone in tones.items():
    ax.plot(channel_factors[mw], cable_df['Z'], color=tone, lw=2, label=f'$M_w$ {mw}')
ax.set_xlim(0, 2.2)
ax.set_ylim(600, 0)
ax.set_xlabel('free-surface factor $F$ (P)')
ax.set_ylabel('depth of the channel (m)')
ax.set_title('(b) Vertical DAS cable, events at 3 km directly below', loc='left')
ax.legend(loc='lower right', edgecolor='0.85')
ax.grid(True, color='0.9')

# (c), (d) Detectable magnitude with the plane-wave factor minus with the constant factor
for column, (name, title, shape, extent) in enumerate((
        ('station network', f'(c) Station network, map at Z = {slice_Z} m', (len(gx), len(gy)),
         [gx[0] - 50, gx[-1] + 50, gy[0] - 50, gy[-1] + 50]),
        ('DAS cable', f'(d) DAS cable, section at Y = {slice_Y} m', (len(gx_section), len(gz)),
         [gx_section[0] - 50, gx_section[-1] + 50, gz[-1] + 50, gz[0] - 50]))):
    ax = fig.add_subplot(bottom[column])
    change = networks[name]['change'].reshape(shape).T
    limit = np.ceil(np.nanmax(np.abs(change)) * 10) / 10
    image = ax.imshow(change, origin='lower' if column == 0 else 'upper', extent=extent, interpolation='nearest',
                      cmap=cmc.vik.with_extremes(bad='0.85'), vmin=-limit, vmax=limit)
    if column == 0:
        ax.scatter(stations_df['X'], stations_df['Y'], marker='^', s=130, facecolors='white', edgecolors='black',
                   zorder=5)
        ax.set_ylabel('Y (m)')
    else:
        ax.plot(cable_df['X'], cable_df['Z'], color='black', lw=3)
        ax.set_ylabel('Z (m)')
    fig.colorbar(image, ax=ax, label=r'$\Delta M_w$ (P), plane wave minus constant', location='bottom', pad=0.02)
    ax.set_xlabel('X (m)')
    ax.set_title(title, loc='left')

plt.show()

###############################################################################
# How to read the figure:
#
# * Panel (a): for waves from below, the factors of a station on the surface are
#   close to the constant factor of 2 (gray band). For waves from the side, they
#   are not: a three-component station records less than twice the incident wave,
#   for SV beyond about 30° and for P beyond about 70°, and P vanishes at
#   90°. The factor of a vertical-component station for P is large there, because
#   the incident wave has little vertical motion.
# * Panel (b): the top of the cable records less than the incident P wave from
#   below, because the reflected wave cancels much of its vertical strain at the
#   surface. Farther down, the channels record up to 1.4 times the incident wave.
#   Both effects reach deeper for larger events, whose pulses are longer. For
#   :math:`M_w` 3, the factor returns to 1 at 530 m, because the reflected wave
#   then arrives too close to the S wave to count for P. With the constant factor,
#   :math:`F = 1` for all channels of a vertical cable.
# * Panel (c): the detectable magnitude of the station network increases (red),
#   by up to 0.2 far from the stations, where P arrives from the side. Between the
#   stations, it hardly changes.
# * Panel (d): the detectable magnitude of the cable decreases (blue) beside the
#   cable, by up to 1.0. The P wave arrives there almost perpendicular to the
#   fiber and stretches it little, but the surface turns the horizontal strain of
#   the wave into vertical strain, which the channels near the surface record.
#   Below the cable, the deep channels set the detectable magnitude, and it does
#   not change.

#%%

###############################################################################
# Magnitude sensitivity with the constant and with the plane-wave factor
# ----------------------------------------------------------------------
# The maps come from the same computation as panels (c) and (d). The two maps of
# each network use the same colorbar range.

fs_names = {'constant': 'constant factor', 'plane_wave': 'plane-wave factor'}
for name, network in networks.items():
    both = np.concatenate([network[fs_factor] for fs_factor in fs_names])
    clb_range = (np.floor(np.nanmin(both) * 10) / 10, np.ceil(np.nanmax(both) * 10) / 10)
    if name == 'station network':
        axes, view = dict(xi=gx, yi=gy), f" at depth {slice_Z} m: Map view, P-wave"
    else:
        axes, view = dict(xi=gx_section, zi=gz), f" at Y={slice_Y} m: XZ view, P-wave"
    for fs_factor, fs_name in fs_names.items():
        _ = pndvis.sensitivity.plot_sensitivity_slice(sens_data=network[fs_factor], **axes,
                                                      geometry_df=network['geometry_df'],
                                                      plot_title=f"Magnitude sensitivity of the {name}, {fs_name}" + view,
                                                      clb_title="$M_w$",
                                                      clb_range=clb_range,
                                                      station_marker_size=100 if name == 'station network' else 1,
                                                      plot_names=False)

###############################################################################
# The plane-wave factor matters most for DAS cables that start near the surface:
# the cable detects much smaller events beside it than with the constant factor.
# For stations on the surface, the constant factor is a good approximation, except
# for shallow events far from them. The plane-wave factor takes longer to compute,
# most of all for S waves and with the option ``stress_drop``.
