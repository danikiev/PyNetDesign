r"""
15.1 Known source mechanism
===========================
This is an example of computing magnitude sensitivity for events with a known source
mechanism (option ``source_mechanism``).

Test case 15:

* Geometry: 4 surface stations, from :cite:t:`HalloEisner2013`, and the DAS cable in the vertical borehole of test case 3, as two networks
* Velocity model: homogeneous, Vp = 4300 m/s, Vp/Vs = 1.73, Qp = 100, Qs = 50, rho = 2600 kg/m^3
* Processing: detectable magnitude of each station for one event, with an unknown mechanism and with a strike-slip fault; magnitude sensitivity of the stations for the P wave, with an unknown mechanism, two strike-slip faults and a normal fault, and of the cable for the P and the S wave (grid slices).
"""

###############################################################################
# Load all necessary packages
# ---------------------------

import pynetdesign.visualization as pndvis
import pynetdesign.modelling as pndmod
import numpy as np
import matplotlib.pyplot as plt

# sphinx_gallery_thumbnail_number = 4

#%%

###############################################################################
# Input
# -----

###############################################################################
# Read geometries
# ^^^^^^^^^^^^^^^

stations_df = pndmod.io.read_geometry('../data/homo/test_15/TMPL_net_geometryA.txt')
cable_df = pndmod.io.read_geometry('../data/homo/test_03/TMPL_net_geometryA.txt')

print(stations_df)
print(stations_df.attrs)
print(cable_df)
print(cable_df.attrs)

###############################################################################
# Read velocity model
# ^^^^^^^^^^^^^^^^^^^

velocity_file_path = '../data/homo/test_15/TMPL_velocity_model.txt'
velocity_df = pndmod.io.read_velocity(velocity_file_path)

print(velocity_df)
print(velocity_df.attrs)

#%%

###############################################################################
# Source mechanism
# ----------------
# An event does not radiate the same wave in all directions. A receiver near a
# nodal plane of the source mechanism records a weak wave, so it needs a larger
# event. By default, the mechanism is unknown, and every receiver gets the average
# radiation over all orientations of the fault (Section :ref:`radiation_pattern` of
# the methodology).
#
# A known mechanism is a dictionary. The names in it say what its numbers are: the
# angles of a fault in degrees, or the components of a moment tensor. The four
# dictionaries below are the same normal fault. The rake can be a number or a name,
# and the tensor can have the axes up, south and east, as in earthquake catalogues,
# or north, east and down.

same_mechanism = [
    dict(strike=30, dip=60, rake=-90),
    dict(strike=30, dip=60, rake='normal'),
    dict(Mrr=-0.866, Mtt=0.217, Mpp=0.650, Mrt=-0.250, Mrp=-0.433, Mtp=0.375),
    dict(Mnn=0.217, Mee=0.650, Mdd=-0.866, Mne=-0.375, Mnd=-0.250, Med=0.433),
]

for mechanism in same_mechanism:
    print(mechanism)
    print(pndmod.utils.source_moment_tensor(mechanism).round(2))

###############################################################################
# This example uses four mechanisms. ``plot_source_mechanism`` draws their beach
# balls, the lower half of a sphere around the event, seen from above. In the gray
# areas, the P wave pushes the ground away from the event, and in the white areas, it
# pulls the ground towards the event. The P wave is zero on the lines between them,
# the nodal planes.

mechanisms = {
    'Unknown': 'unknown',
    'Strike-slip, strike 0°': dict(strike=0, dip=90, rake='left-lateral'),
    'Strike-slip, strike 45°': dict(strike=45, dip=90, rake='left-lateral'),
    'Normal, strike 45°, dip 45°': dict(strike=45, dip=45, rake='normal'),
}

fig, axs = plt.subplots(1, 4, figsize=(16, 4.5))
for ax, (name, mechanism) in zip(axs, mechanisms.items()):
    pndvis.mechanism.plot_source_mechanism(mechanism, ax=ax)
    ax.set_title(name)
plt.show()

###############################################################################
# The mechanism is one of the detection parameters.

params = {name: pndmod.classes.DetectionParameters(min_SNR_p=2,
                                                   min_SNR_s=2,
                                                   min_stations_p=3,
                                                   min_stations_s=3,
                                                   source_mechanism=mechanism)
          for name, mechanism in mechanisms.items()}

#%%

###############################################################################
# One event below four stations
# -----------------------------
# The beach ball can also show the directions in which the waves leave an event
# towards the stations. The stations are above the event, so each of them is at the
# opposite point of the lower half: station A, north of the event, is in the south.
# Stations A and B are near a nodal plane.

event = np.array([[250.0, 1300.0, 2600.0]])

_ = pndvis.mechanism.plot_source_mechanism(mechanisms['Strike-slip, strike 0°'],
                                           event_coords=event[0],
                                           geometry_df=stations_df)

###############################################################################
# With the known mechanism, stations A and B need a larger event than with an unknown
# one, and stations C and D a smaller one. An event must be detected on 3 stations, so
# station A or B must detect it too, and the network detects only larger events (dashed
# lines).

fig, ax = plt.subplots(figsize=(8, 4))
rows = np.arange(len(stations_df))
for name, color, marker in (('Unknown', '0.45', 'o'), ('Strike-slip, strike 0°', '#d95f02', 'D')):
    mw_stations = pndmod.core.get_mag_sensitivity_local(event, stations_df, velocity_df, params[name],
                                                        wave_mode='P')[0, 0]
    mw_network = pndmod.core.get_mag_sensitivity(event, stations_df, velocity_df, params[name], wave_mode='P')[0]
    print(f"{name}: stations {mw_stations.round(2)}, network {mw_network:.2f}")
    ax.plot(mw_stations, rows, marker, color=color, ms=9, label=name)
    ax.axvline(mw_network, color=color, ls='--')
ax.set_yticks(rows, stations_df['Name'])
ax.invert_yaxis()
ax.set_xlabel('smallest $M_w$ that the station detects, P wave')
ax.set_ylabel('station')
ax.grid(True, color='0.9')
ax.legend()
plt.show()

#%%

###############################################################################
# Maps of the four stations
# -------------------------
# The maps show the smallest magnitude that 3 of the 4 stations detect with the P wave,
# for events at the depth of 2600 m. With the strike-slip fault along the north, they
# get bands of low sensitivity: north and south of stations A and B, and west and east
# of stations C and D. There, two stations are near a nodal plane. In the middle of a
# band, these two stations record no P wave, so the events have no magnitude (gray).
# Figure 1 of :cite:t:`HalloEisner2013` shows the same bands.

def plot_maps(names, maps, geometry_df, title, clb_range):
    """Maps side by side, each with the beach ball of its mechanism"""
    _, axes, _ = pndvis.sensitivity.plot_sensitivity_comparison(sensitivity_data=maps,
                                                                panel_titles=names,
                                                                xi=gx,
                                                                yi=gy,
                                                                geometry_dfs=[geometry_df] * len(names),
                                                                plot_title=title,
                                                                clb_title="$M_w$",
                                                                clb_range=clb_range,
                                                                use_warnings=False)
    for ax, name in zip(axes, names):
        pndvis.mechanism.plot_source_mechanism(mechanisms[name], plot_labels=False,
                                               ax=ax.inset_axes([0.01, 0.85, 0.14, 0.14]))

gx = np.arange(-4800, 4800 + 100, 100)
gy = np.arange(-3900, 4900 + 100, 100)
grid_points = pndmod.utils.generate_grid(x=gx, y=gy, z=np.array([2600.0]))

mw_maps = {name: pndmod.core.get_mag_sensitivity(grid_points, stations_df, velocity_df, params[name], wave_mode='P')
           for name in mechanisms}
for name in list(mechanisms)[1:]:
    change = mw_maps[name] - mw_maps['Unknown']
    print(f"{name} minus unknown: median {np.nanmedian(change):+.2f}, from {np.nanmin(change):+.2f} "
          f"to {np.nanmax(change):+.2f}, {np.isnan(change).sum()} of {change.size} grid points without a magnitude")

names = ['Unknown', 'Strike-slip, strike 0°']
plot_maps(names, [mw_maps[name] for name in names], stations_df,
          title="Four stations, P wave, depth 2600 m", clb_range=(-0.7, 0.5))

###############################################################################
# With another strike, the bands have other directions. A normal fault has inclined
# nodal planes, so its bands do not lie on the line of two stations, but beside it, as in
# Figure 2 of :cite:t:`HalloEisner2013`.

names = ['Strike-slip, strike 45°', 'Normal, strike 45°, dip 45°']
plot_maps(names, [mw_maps[name] for name in names], stations_df,
          title="Four stations, P wave, depth 2600 m", clb_range=(-0.7, 0.5))

#%%

###############################################################################
# Maps of the vertical DAS cable
# ------------------------------
# All channels of a vertical cable are in the same horizontal direction from the event,
# so they are on a vertical nodal plane together. With the strike-slip fault, the cable
# records no P wave from the events exactly north, south, west and east of it (gray).

gx = np.arange(-3000, 3000 + 100, 100)
gy = np.arange(-2700, 2700 + 100, 100)
grid_points = pndmod.utils.generate_grid(x=gx, y=gy, z=np.array([1500.0]))

names = ['Unknown', 'Strike-slip, strike 0°']
plot_maps(names, [pndmod.core.get_mag_sensitivity(grid_points, cable_df, velocity_df, params[name], wave_mode='P')
                  for name in names], cable_df,
          title="Vertical DAS cable from 0 to 1000 m, P wave, depth 1500 m", clb_range=(0.0, 2.4))

###############################################################################
# The cable does not record the S wave of these events either: they send only an SH wave
# to the cable, whose horizontal motion does not stretch a vertical fiber.

plot_maps(names, [pndmod.core.get_mag_sensitivity(grid_points, cable_df, velocity_df, params[name], wave_mode='S')
                  for name in names], cable_df,
          title="Vertical DAS cable from 0 to 1000 m, S wave, depth 1500 m", clb_range=(0.0, 2.4))
