"""Tests for combined geometries: the common origin of geometries in latitude and longitude, their names, copies, parts
and sorted versions of them, and several cables in one DAS geometry."""
import numpy as np
import pandas as pd
import pytest

import pynetdesign.modelling as pndmod
from pynetdesign.modelling.io import (combine_geometry, get_geometry_names, global2local, is_combined_geometry,
                                      read_geometry, recover_geometry)
from pynetdesign.modelling.utils import _station_reference_vectors

VELOCITY_DF = pd.DataFrame({"Depth": [0.0], "Vp": [4300.0], "VpVsRatio": [1.73], "Qp": [100.0], "Qs": [50.0],
                            "Rho": [2300.0], "Ep": [0.0], "Dt": [0.0], "Gm": [0.0], "Vs": [4300.0 / 1.73]})
VELOCITY_DF.attrs.update(model_type="homo", model_anisotropy="isotropic")
# Not on the axis of a cable, where S has no threshold
GRID = np.array([[x, 130.0, z] for x in (-500.0, 400.0, 1300.0) for z in (90.0, 700.0, 1500.0)])


def synthetic_geometry(coords, noise_type="velocity", noise=5e-9, gauge_length=None):
    geometry_df = pd.DataFrame(np.asarray(coords, dtype=float), columns=["X", "Y", "Z"])
    geometry_df["NoiseLevel"] = noise
    geometry_df.attrs.update(noise_type=noise_type, noise_unit="", _is_combined=False)
    if gauge_length is not None:
        geometry_df.attrs["gauge_length"] = gauge_length
    return geometry_df


def well(x, bottom=1000.0):
    return [[x, 0.0, z] for z in np.arange(0.0, bottom + 1.0, 10.0)]


def sensitivity_map(geometry_df, wave_mode="PS", **params):
    params = pndmod.classes.DetectionParameters(min_SNR_p=2, min_SNR_s=2, min_stations_p=2, min_stations_s=2, **params)
    return pndmod.core.get_mag_sensitivity(GRID, geometry_df, VELOCITY_DF, params, wave_mode=wave_mode)


class TestCommonOrigin:
    """Geometries in latitude and longitude get the origin of the first one (#33)."""

    @staticmethod
    def global_geometry(tmp_path, name, latitudes, longitudes):
        path = tmp_path / name
        path.write_text("Latitude(WGS84) Longitude(WGS84) Elevation(m) NoiseLevel(m/s)\n"
                        + "\n".join(f"{lat:.9f} {lon:.9f} 0 5e-9" for lat, lon in zip(latitudes, longitudes)))
        return read_geometry(str(path))

    def test_positions(self, tmp_path):
        """The second geometry, about 70 km east and 110 km north, gets the coordinates of its degrees relative to
        the first reference point, with the scale of X at the latitude of that point."""
        first = self.global_geometry(tmp_path, "first.txt", [50.98, 51.02], [12.97, 13.03])
        latitudes, longitudes = np.array([52.0, 52.0, 52.03]), np.array([14.0, 14.1, 14.0])
        second = self.global_geometry(tmp_path, "second.txt", latitudes, longitudes)
        combined = combine_geometry(first, second, names=["first", "second"])

        x, y, _, _ = global2local(latitudes, longitudes, 51.0, 13.0)
        np.testing.assert_allclose(combined.recover("second")[["X", "Y"]], np.stack([x, y], axis=1), atol=1e-6)
        pd.testing.assert_frame_equal(combined.recover("first"), first)
        for name in ("first", "second"):
            attrs = combined.recover(name).attrs
            assert (attrs["reference_latitude"], attrs["reference_longitude"]) == pytest.approx((51.0, 13.0), abs=1e-12)
        # The input stays as it was
        assert second.attrs["reference_latitude"] == pytest.approx(latitudes.mean())

    def test_a_well_beside_the_stations(self, tmp_path):
        """The example of the issue: a well 8 km east of the middle of four stations."""
        stations = self.global_geometry(tmp_path, "stations.txt", [51.0, 51.0, 51.03, 51.03], [13.0, 13.05, 13.0, 13.05])
        combined = combine_geometry(stations, self.global_geometry(tmp_path, "well.txt", [51.015] * 2, [13.139] * 2))
        np.testing.assert_allclose(combined.loc["df1", ["X", "Y"]], [[7984.0, 0.0]] * 2, atol=1.0)

    def test_local_coordinates_need_a_reference_point(self, tmp_path):
        """Degrees and metres can only be combined if the attributes give the position of the origin of the metres."""
        stations = self.global_geometry(tmp_path, "stations.txt", [50.98, 51.02], [12.97, 13.03])
        cable = synthetic_geometry(well(100.0), noise_type="strain rate", gauge_length=10.0)
        with pytest.raises(ValueError, match=r"\['cable'\] have local coordinates"):
            combine_geometry(stations, cable, names=["stations", "cable"])
        cable.attrs.update(reference_latitude=51.0, reference_longitude=13.1)
        x, y, _, _ = global2local([51.0], [13.1], 51.0, 13.0)
        combined = combine_geometry(stations, cable, names=["stations", "cable"])
        np.testing.assert_allclose(combined.recover("cable")[["X", "Y"]], cable[["X", "Y"]] + [x[0], y[0]], atol=1e-6)


class TestCopiesAndParts:
    """pandas does not pass the attached methods on to a copy, a part or a sorted version (#34)."""

    @pytest.fixture
    def combined_df(self):
        """Three stations, deeper than the first channels of the cable, and a cable with another type of data."""
        stations = synthetic_geometry([[-800.0, 0.0, 305.0], [900.0, 200.0, 45.0], [1500.0, -300.0, 505.0]])
        cable = synthetic_geometry(well(0.0), noise_type="strain rate", noise=1e-9, gauge_length=10.0)
        return combine_geometry(stations, cable, names=["stations", "cable"])

    @pytest.mark.parametrize("change", [lambda df: df.copy(), lambda df: df.sort_values("Z"), lambda df: df.iloc[::-1]],
                             ids=["copy", "sorted", "reversed"])
    def test_the_same_map(self, combined_df, change):
        """The rows of the geometries can be mixed: each receiver keeps its data type, gauge length and geometry."""
        changed = change(combined_df)
        assert is_combined_geometry(changed)
        assert sorted(get_geometry_names(changed)) == ["cable", "stations"]
        for name in ("stations", "cable"):
            assert recover_geometry(changed, name).attrs == combined_df.recover(name).attrs
        for gd_mode in ("single", "any", "all"):
            expected = sensitivity_map(combined_df, gd_mode=gd_mode)
            assert np.isfinite(expected).all()
            np.testing.assert_allclose(sensitivity_map(changed, gd_mode=gd_mode), expected, rtol=1e-12)

    @pytest.mark.parametrize("fs_factor", ["constant", "plane_wave"])
    def test_mixed_rows_with_both_free_surface_factors(self, combined_df, fs_factor):
        expected = sensitivity_map(combined_df, fs_factor=fs_factor)
        np.testing.assert_allclose(sensitivity_map(combined_df.sort_values("Z"), fs_factor=fs_factor), expected, rtol=1e-9)

    def test_a_part_gives_the_map_of_the_combined_parts(self, combined_df):
        parts = [combined_df.recover(name) for name in ("stations", "cable")]
        parts = [part[part["Z"] < 400.0].reset_index(drop=True) for part in parts]
        np.testing.assert_array_equal(sensitivity_map(combined_df[combined_df["Z"] < 400.0]),
                                      sensitivity_map(combine_geometry(*parts)))

    def test_the_methods_of_a_combined_geometry(self, combined_df):
        assert combined_df.get_names() == get_geometry_names(combined_df) == ["stations", "cable"]
        pd.testing.assert_frame_equal(combined_df.recover("cable"), recover_geometry(combined_df, "cable"))
        with pytest.raises(ValueError, match="No DataFrame named 'other'"):
            recover_geometry(combined_df, "other")

    def test_names_must_be_different(self):
        station = synthetic_geometry([[0.0, 0.0, 0.0]])
        for names in (["a", "a"], {0: "df1"}):
            with pytest.raises(ValueError, match="names of the geometries must be different"):
                combine_geometry(station, station, names=names)


class TestSeveralCables:
    """In a DAS geometry with several cables, only the channels of a cable give its directions (#35)."""

    @pytest.mark.parametrize("wave_mode", ["P", "SV", "PS"])
    @pytest.mark.parametrize("cables", [[well(0.0), well(500.0)],
                                        [[[x, y, 1.0] for x in np.arange(-500.0, 501.0, 10.0)] for y in (0.0, 300.0)]],
                             ids=["two wells", "two parallel cables"])
    def test_one_file_gives_the_map_of_two_files(self, cables, wave_mode):
        kwargs = dict(noise_type="strain rate", noise=1e-9, gauge_length=10.0)
        one = synthetic_geometry(cables[0] + cables[1], **kwargs)
        two = combine_geometry(*(synthetic_geometry(cable, **kwargs) for cable in cables))
        params = pndmod.classes.DetectionParameters(min_SNR_p=2, min_SNR_s=2, min_stations_p=1, min_stations_s=1)
        args = VELOCITY_DF, params, wave_mode
        np.testing.assert_allclose(pndmod.core.get_mag_sensitivity(GRID, one, *args),
                                   pndmod.core.get_mag_sensitivity(GRID, two, *args), rtol=1e-12)

    def test_directions(self):
        """An isolated channel keeps the direction to its neighbour, and a cable with a bend of 90 degrees has the
        directions along the cable."""
        wells = np.array(well(0.0, 100.0) + well(500.0, 100.0))
        np.testing.assert_allclose(_station_reference_vectors(wells), np.tile([0.0, 0.0, 10.0], (len(wells), 1)))
        isolated = np.vstack([wells, [[2000.0, 0.0, 0.0]]])
        np.testing.assert_allclose(_station_reference_vectors(isolated)[-1], [1500.0, 0.0, -100.0])
        bend = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [20.0, 0.0, 10.0], [20.0, 0.0, 20.0]])
        np.testing.assert_allclose(_station_reference_vectors(bend),
                                   [[10.0, 0.0, 0.0]] * 3 + [[0.0, 0.0, 10.0]] * 2)
