"""Known source mechanism (#31).

With ``source_mechanism``, the fault angles or a moment tensor of the events, every receiver gets the radiation in the
direction of its ray at the event, in place of the average over all orientations of the fault. The tests compare it with
records of Pyrocko, with Eq. 4 of Hallo and Eisner (2013), and with noise levels that have the same effect.
"""
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pynetdesign.modelling.classes import DetectionParameters
from pynetdesign.modelling.core import get_mag_sensitivity, get_mag_sensitivity_local
from pynetdesign.modelling.homo import calculate_M0, mag_sensitivity_grid
from pynetdesign.modelling.io import combine_geometry
from pynetdesign.modelling.utils import (RAKES, phase_radiation_pattern, retrieve_min_amps, source_moment_tensor,
                                         source_radiation)
from pynetdesign.visualization.mechanism import plot_source_mechanism

ANGLES = ("strike", "dip", "rake")
UP_SOUTH_EAST = ("Mrr", "Mtt", "Mpp", "Mrt", "Mrp", "Mtp")
NORTH_EAST_DOWN = ("Mnn", "Mee", "Mdd", "Mne", "Mnd", "Med")
STRIKE_SLIP = dict(strike=0, dip=90, rake="left-lateral")
PHASES = ("P", "SV", "SH")
# Events of Mw 0 with random faults in a homogeneous full space without attenuation (density 2300 kg/m3, vp 4300 m/s,
# vp/vs 1.73), with a corner frequency of 20 Hz, from Pyrocko (moment_tensor, and ahfullgreen in the far field): the
# strike, dip and rake, the moment tensor in both axes, and, for three stations each, the position east, north and below
# the event (m) and the peaks of the displacement (m) of P, SV and SH
PYROCKO = [
    ((74, 63, 68), (0.750107, -0.869992, 0.119885, 0.476996, 0.313698, 0.084311),
     (-0.869992, 0.119885, 0.750107, -0.084311, 0.476996, -0.313698),
     [((-634, 707, 1481), 1.359086e-08, 1.952935e-08, 1.483584e-08),
      ((1611, -546, -1145), 8.628607e-09, 3.100922e-08, 1.233510e-10),
      ((-1231, -2082, 1384), 4.991400e-09, 2.317741e-08, 2.803720e-08)]),
    ((99, 78, 18), (0.125689, 0.164858, -0.290546, 0.309758, 0.151140, 0.904163),
     (0.164858, -0.290546, 0.125689, -0.904163, 0.309758, -0.151140),
     [((924, 1673, 2093), 4.969104e-10, 1.835017e-08, 3.067045e-08),
      ((-768, -203, 2639), 8.585359e-10, 8.286132e-09, 2.464183e-08),
      ((-1394, -461, -835), 9.025983e-09, 2.853736e-08, 2.671724e-08)]),
    ((178, 84, -59), (-0.178215, 0.035947, 0.142268, 0.024542, 0.839804, -0.517185),
     (0.035947, 0.142268, -0.178215, 0.517185, 0.024542, -0.839804),
     [((657, -518, 1484), 1.203136e-08, 3.423112e-08, 2.705591e-08),
      ((-89, 1626, -564), 1.185294e-09, 7.928297e-09, 5.739565e-08),
      ((-557, 238, 1526), 5.376484e-09, 4.354214e-08, 3.448668e-08)]),
    ((218, 69, -102), (-0.654508, 0.436421, 0.218088, 0.388814, 0.618681, 0.364491),
     (0.436421, 0.218088, -0.654508, -0.364491, 0.388814, -0.618681),
     [((-1754, 543, -1242), 6.360552e-09, 4.567612e-08, 1.151160e-08),
      ((-1294, 556, 1703), 6.076287e-09, 4.216593e-08, 1.764881e-08),
      ((-366, 1775, -437), 3.719991e-09, 5.131868e-08, 1.124188e-08)]),
]
NETWORK = [[0.0, 1500.0, 0.0], [0.0, 0.0, 0.0], [-1400.0, -900.0, 0.0], [1500.0, -1000.0, 0.0], [900.0, 1200.0, 200.0]]


def velocity(qp=100.0, qs=50.0):
    velocity_df = pd.DataFrame({"Vp": [4300.0], "VpVsRatio": [1.73], "Qp": [qp], "Qs": [qs], "Rho": [2300.0]})
    velocity_df.attrs["model_type"] = "homo"
    return velocity_df


def stations(coords, noise=1e-7, noise_type="velocity", **attrs):
    geometry_df = pd.DataFrame(np.asarray(coords, dtype=float), columns=["X", "Y", "Z"])
    geometry_df["NoiseLevel"] = noise
    geometry_df.attrs.update(noise_type=noise_type, _is_combined=False, **attrs)
    return geometry_df


def cable(depths):
    """A vertical DAS cable."""
    return stations([[0.0, 0.0, z] for z in depths], noise=5e-10, noise_type="strain rate", gauge_length=10.0)


def parameters(**options):
    return DetectionParameters(**{**dict(min_SNR_p=2, min_SNR_s=2, min_stations_p=3, min_stations_s=3), **options})


# The input

@pytest.mark.parametrize("angles, up_south_east, north_east_down, _", PYROCKO)
def test_angles_and_both_tensors_give_the_same_mechanism(angles, up_south_east, north_east_down, _):
    """Whatever the order of the names and the unit of the tensor. The components of Pyrocko have six digits."""
    tensor = source_moment_tensor(dict(zip(ANGLES, angles)))
    np.testing.assert_allclose(tensor, tensor.T, rtol=0.0, atol=1e-15)
    assert np.sum(tensor**2) == pytest.approx(2.0, rel=1e-12)
    np.testing.assert_array_equal(source_moment_tensor(dict(zip(ANGLES[::-1], angles[::-1]))), tensor)
    for names, values in ((UP_SOUTH_EAST, up_south_east), (NORTH_EAST_DOWN, north_east_down)):
        for unit in (1.0, 3e15, 1e-200):
            mechanism = {name: unit * value for name, value in zip(names[::-1], values[::-1])}
            np.testing.assert_allclose(source_moment_tensor(mechanism), tensor, rtol=0.0, atol=2e-6)


@pytest.mark.parametrize("name, rake", RAKES.items())
def test_names_of_the_rake(name, rake):
    expected = source_moment_tensor(dict(strike=30, dip=60, rake=rake))
    for text in (name, f" {name.upper()} "):
        np.testing.assert_array_equal(source_moment_tensor(dict(strike=30, dip=60, rake=text)), expected)


@pytest.mark.parametrize("mechanism, message", [
    ("known", "Invalid source_mechanism 'known'"),
    ([30, 60, -90], "strike, dip, rake"),
    ({}, "Mrr, Mtt, Mpp, Mrt, Mrp, Mtp"),
    (dict(strike=30, dip=60), "strike, dip, rake"),
    (dict(strike=30, dip=60, rake=-90, slip=1.0), "strike, dip, rake"),
    (dict(Mxx=1, Myy=0, Mzz=-1, Mxy=0, Mxz=0, Myz=0), "Mnn, Mee, Mdd, Mne, Mnd, Med"),
    (dict(strike=30, dip=60, rake="strike-slip"), "Invalid rake 'strike-slip'.*'normal', 'reverse'"),
    (dict(strike=30, dip=120, rake=0), "Invalid dip 120"),
    (dict(strike=30, dip=-10, rake=0), "Invalid dip -10"),
    (dict(strike=np.nan, dip=60, rake=0), "Invalid strike nan"),
    (dict(strike=30, dip="60", rake=0), "Invalid dip '60'"),
    (dict(zip(NORTH_EAST_DOWN, (1, np.inf, 0, 0, 0, 0))), "Invalid Mee inf"),
    (dict(zip(UP_SOUTH_EAST, 6 * [0.0])), "all components of the moment tensor are zero"),
])
def test_wrong_input_gives_an_error(mechanism, message):
    with pytest.raises(ValueError, match=message):
        source_moment_tensor(mechanism)
    with pytest.raises(ValueError, match=message):
        parameters(source_mechanism=mechanism).validate()
    with pytest.raises(ValueError, match=message):
        get_mag_sensitivity(np.array([[100.0, 0.0, 1000.0]]), stations(NETWORK), velocity(),
                            parameters(source_mechanism=mechanism))


def test_unknown_mechanism_is_the_default():
    params = parameters(source_mechanism=None)
    params.validate()
    assert params.source_mechanism == parameters().source_mechanism == "unknown"
    assert source_moment_tensor() is source_moment_tensor(None) is source_moment_tensor(" Unknown ") is None
    assert source_radiation("unknown", np.zeros((1, 3)), np.ones((1, 3))) == {
        phase: phase_radiation_pattern(phase) for phase in PHASES}
    grid = np.array([[100.0, 200.0, 1000.0], [-900.0, 500.0, 2100.0]])
    expected = get_mag_sensitivity(grid, stations(NETWORK), velocity(), parameters())
    for unknown in (None, "unknown", "Unknown"):
        np.testing.assert_array_equal(
            get_mag_sensitivity(grid, stations(NETWORK), velocity(), parameters(source_mechanism=unknown)), expected)


def test_known_mechanism_excludes_fixed_radiation_factors():
    """The factor of a phase is either one number or that of the mechanism."""
    geometry_df = stations(NETWORK)
    min_amps_p, min_amps_s = retrieve_min_amps(geometry_df=geometry_df, SNR_p=2, SNR_s=2)
    kwargs = dict(grid_coords=np.array([[100.0, 200.0, 1000.0]]), velocity_df=velocity(), geometry_df=geometry_df,
                  min_amps_p=min_amps_p, min_amps_s=min_amps_s, min_stations_p=3, min_stations_s=3)
    for factor in (dict(rad_pattern_p=0.52), dict(rad_pattern_s=0.63), dict(rad_patterns={"SV": 0.5})):
        assert np.isfinite(mag_sensitivity_grid(**kwargs, **factor)).all()
        with pytest.raises(ValueError, match="either source_mechanism or"):
            mag_sensitivity_grid(**kwargs, **factor, source_mechanism=STRIKE_SLIP)


# The radiation

@pytest.mark.parametrize("angles, up_south_east, north_east_down, records", PYROCKO)
def test_records_of_an_independent_program_give_the_magnitude_of_the_event(angles, up_south_east, north_east_down,
                                                                           records):
    """Each station has the peak of its record as the noise level, so with an SNR of 1 its detectable magnitude is that
    of the event, Mw 0: for P, SV and SH, and for each way to give the mechanism."""
    event = np.array([[250.0, -100.0, 3500.0]])
    options = dict(min_SNR_p=1, min_SNR_s=1, f_p_corner=20.0, f_s_corner=20.0, fs_mode="off")
    for i, phase in enumerate(PHASES):
        geometry_df = stations([event[0] + record[0] for record in records], noise=[record[1 + i] for record in records],
                               noise_type="displacement")
        for names, values in ((ANGLES, angles), (UP_SOUTH_EAST, up_south_east), (NORTH_EAST_DOWN, north_east_down)):
            mw = get_mag_sensitivity_local(event, geometry_df, velocity(qp=1e7, qs=1e7),
                                           parameters(source_mechanism=dict(zip(names, values)), **options),
                                           wave_mode=phase)[0 if phase == "P" else 1, 0]
            np.testing.assert_allclose(mw, 0.0, rtol=0.0, atol=5e-4)


def test_receivers_on_a_nodal_plane_record_nothing():
    """The vertical fault strikes north. Exactly north of a receiver, the event sends it neither P nor SV, only SH, which
    a vertical cable does not record: with an unknown mechanism, the cable detects both events with P and with S."""
    events = np.array([[0.0, -1500.0, 1200.0], [-800.0, -1500.0, 1200.0]])
    das, station = cable([300.0, 600.0, 900.0]), stations([[0.0, 0.0, 0.0]])
    known = parameters(source_mechanism=STRIKE_SLIP)
    for wave_mode in ("P", "S"):
        assert np.isfinite(get_mag_sensitivity(events, das, velocity(), parameters(), wave_mode=wave_mode)).all()
        network = get_mag_sensitivity(events, das, velocity(), known, wave_mode=wave_mode)
        np.testing.assert_array_equal(np.isnan(network), [True, False])
    for geometry_df in (das, station):
        p, s = get_mag_sensitivity_local(events, geometry_df, velocity(), known)
        assert np.isnan(p[0]).all() and np.isfinite(p[1]).all() and np.isfinite(s[1]).all()
        assert np.isnan(s[0]).all() == (geometry_df is das)
    sv, sh, better = [get_mag_sensitivity_local(events, station, velocity(), known, wave_mode=mode)[1, :, 0]
                      for mode in ("SV", "SH", "S")]
    assert np.isnan(sv[0]) and better[0] == sh[0] and better[1] == min(sv[1], sh[1])


def test_unfavourable_distance_of_two_stations_above_a_normal_fault():
    """Eq. 4 of Hallo and Eisner (2013): an event at the depth d on a normal fault with the dip delta sends no P wave to
    two stations 2 d / (sin(2 delta) sin(alpha)) apart, in the direction alpha from the strike."""
    depth = 2600.0
    for strike, dip, alpha in ((0.0, 45.0, 90.0), (0.0, 60.0, 90.0), (30.0, 70.0, 50.0)):
        direction, dip_angle = np.radians(strike + alpha), np.radians(dip)
        # The fault reaches the surface on the left of the strike and the other nodal plane on its right
        offsets = np.array([-depth / np.tan(dip_angle), depth * np.tan(dip_angle)]) / np.sin(np.radians(alpha))
        assert np.diff(offsets) == pytest.approx(2 * depth / (np.sin(2 * dip_angle) * np.sin(np.radians(alpha))))
        coords = np.array([[x * np.sin(direction), x * np.cos(direction), 0.0] for x in (*offsets, 0.0)])
        mw = get_mag_sensitivity_local(np.array([[0.0, 0.0, depth]]), stations(coords), velocity(),
                                       parameters(source_mechanism=dict(strike=strike, dip=dip, rake="normal")),
                                       wave_mode="P")[0, 0]
        np.testing.assert_array_equal(np.isnan(mw), [True, True, False])


def test_explosion_has_the_same_p_wave_in_all_directions_and_no_s_wave():
    events = np.array([[0.0, 0.0, 1000.0], [700.0, 200.0, 1500.0]])
    radiation = source_radiation(dict(zip(NORTH_EAST_DOWN, (2, 2, 2, 0, 0, 0))), np.array(NETWORK), events)
    np.testing.assert_allclose(radiation["P"], np.sqrt(2 / 3), rtol=1e-12)
    assert np.isnan(radiation["SV"]).all() and np.isnan(radiation["SH"]).all()


@pytest.mark.parametrize("wave_mode", PHASES)
@pytest.mark.parametrize("options", [{}, dict(stress_drop=1e6), dict(f_p=20.0, f_s=15.0), dict(fs_factor="plane_wave")])
def test_mechanism_has_the_effect_of_other_noise_levels(wave_mode, options):
    """For one event and one phase, a radiation factor R in place of the average is a noise level that is the average / R
    times larger, also with the corner frequency from the magnitude."""
    event, mechanism = np.array([[210.0, 340.0, 1500.0]]), dict(strike=25, dip=70, rake=-60)
    radiation = source_radiation(mechanism, np.array(NETWORK), event)[wave_mode][0]
    assert radiation.min() < 0.5 * phase_radiation_pattern(wave_mode) < radiation.max()
    noise = 1e-7 * phase_radiation_pattern(wave_mode) / radiation
    known, scaled = [get_mag_sensitivity_local(event, stations(NETWORK, noise=levels), velocity(),
                                               parameters(source_mechanism=value, **options), wave_mode=wave_mode)
                     for value, levels in ((mechanism, 1e-7), ("unknown", noise))]
    np.testing.assert_allclose(known, scaled, rtol=0.0, atol=1e-7)


def test_ways_to_give_the_mechanism_have_the_same_maps():
    """Of a cable and stations in one network."""
    grid = np.array([[300.0, -200.0, 500.0], [1200.0, 800.0, 1300.0], [-500.0, 1000.0, 2200.0]])
    network = combine_geometry(cable(np.arange(100.0, 1201.0, 100.0)), stations(NETWORK), names=["cable", "stations"])
    angles = dict(strike=30, dip=60, rake="normal")
    xx, yy, zz, xy, yz, xz = source_moment_tensor(angles)[[0, 1, 2, 0, 1, 0], [0, 1, 2, 1, 2, 2]]
    expected, *others, unknown = [get_mag_sensitivity(grid, network, velocity(), parameters(source_mechanism=mechanism))
                                  for mechanism in (angles, dict(zip(NORTH_EAST_DOWN, (yy, xx, zz, xy, yz, xz))),
                                                    dict(zip(UP_SOUTH_EAST, (zz, yy, xx, yz, -xz, -xy))), "unknown")]
    assert np.abs(expected - unknown).max() > 0.05
    for mw in others:
        np.testing.assert_allclose(mw, expected, rtol=0.0, atol=1e-9)


def test_seismic_moment_with_a_radiation_factor_for_each_ray():
    args = dict(density=2300.0, v=4300.0, Q=100.0, r=np.array([900.0, 1500.0]), amps=np.array([1e-7, 2e-7]),
                amps_type="velocity")
    m0 = calculate_M0(**args, rad_pattern=np.array([0.25, np.nan]))
    assert m0[0] == pytest.approx(calculate_M0(**args, rad_pattern=1.0)[0] / 0.25, rel=1e-12)
    assert np.isnan(m0[1])


# The beach ball

@pytest.fixture
def _no_show(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    plt.close("all")
    yield
    plt.close("all")


def _filled(ax, x, y):
    """Whether the point of the beach ball is in a filled area."""
    return any(path.contains_point((x, y)) for path in ax.collections[0].get_paths())


@pytest.mark.parametrize("mechanism, filled, white", [
    # The P wave of a left-lateral fault along the north pushes to the north-east and to the south-west
    (STRIKE_SLIP, [(0.5, 0.5), (-0.5, -0.5)], [(0.5, -0.5), (-0.5, 0.5)]),
    (dict(strike=0, dip=90, rake="right-lateral"), [(0.5, -0.5), (-0.5, 0.5)], [(0.5, 0.5), (-0.5, -0.5)]),
    # Straight down: white for a normal fault and filled for a reverse fault
    (dict(strike=70, dip=45, rake="normal"), [(0.95 * np.cos(1.2), -0.95 * np.sin(1.2))], [(0.0, 0.0)]),
    (dict(strike=70, dip=45, rake="reverse"), [(0.0, 0.0)], [(0.95 * np.cos(1.2), -0.95 * np.sin(1.2))]),
])
def test_filled_areas_of_the_beach_ball(mechanism, filled, white, _no_show):
    fig, ax = plt.subplots()
    assert plot_source_mechanism(mechanism, ax=ax) == (fig, ax)
    assert all(_filled(ax, *point) for point in filled) and not any(_filled(ax, *point) for point in white)


def test_directions_to_the_receivers_on_the_beach_ball(_no_show):
    """A horizontal ray to the north is at the top of the circle and a vertical one in the center; a ray upwards is at the
    opposite point."""
    geometry_df = stations([[100.0, 1200.0, 1500.0], [100.0, 200.0, 0.0], [100.0, 1700.0, 0.0], [1600.0, 200.0, 0.0]])
    geometry_df["Name"] = ["north", "above", "up", None]
    size = np.sqrt(0.5) / np.sqrt(1 + np.sqrt(0.5))
    for labels, texts in ((True, ["N", "north", "above", "up"]), (False, [])):
        _, ax = plot_source_mechanism("unknown", [100.0, 200.0, 1500.0], geometry_df, plot_labels=labels)
        np.testing.assert_allclose(ax.collections[-1].get_offsets(), [[0, 1], [0, 0], [0, -size], [-size, 0]], atol=1e-12)
        assert [text.get_text() for text in ax.texts] == texts


def test_beach_ball_makes_a_figure_only_without_axes(_no_show):
    fig, ax = plot_source_mechanism(dict(strike=30, dip=60, rake=-90), [0.0, 0.0, 1500.0], cable([100.0, 200.0]))
    assert plt.get_fignums() == [fig.number] and ax.figure is fig
    plot_source_mechanism(dict(zip(NORTH_EAST_DOWN, (1, 1, 1, 0, 0, 0))), ax=fig.add_axes([0, 0, 0.2, 0.2]))
    assert plt.get_fignums() == [fig.number]
    for kwargs in (dict(event_coords=[0.0, 0.0, 1500.0]), dict(geometry_df=cable([100.0, 200.0]))):
        with pytest.raises(ValueError, match="both event_coords and geometry_df"):
            plot_source_mechanism("unknown", **kwargs)
    assert plt.get_fignums() == [fig.number]
