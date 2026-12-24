"""Tests for combined geometries: the common origin of geometries in latitude and longitude."""
import numpy as np
import pandas as pd
import pytest

from pynetdesign.modelling.io import combine_geometry, global2local, read_geometry


def synthetic_geometry(coords, noise_type="velocity", noise=5e-9, gauge_length=None):
    geometry_df = pd.DataFrame(np.asarray(coords, dtype=float), columns=["X", "Y", "Z"])
    geometry_df["NoiseLevel"] = noise
    geometry_df.attrs.update(noise_type=noise_type, noise_unit="", _is_combined=False)
    if gauge_length is not None:
        geometry_df.attrs["gauge_length"] = gauge_length
    return geometry_df


def well(x, bottom=1000.0):
    return [[x, 0.0, z] for z in np.arange(0.0, bottom + 1.0, 10.0)]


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
