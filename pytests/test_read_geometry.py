import pytest
import pandas as pd
import numpy as np
import tempfile
import os
import warnings
from pathlib import Path

from pynetdesign.modelling.io import read_geometry

# Sample files shipped with the repository, resolved from this file rather than from
# the working directory, so that the tests pass wherever pytest is invoked from
REPO_ROOT = Path(__file__).resolve().parents[1]

# Define paths to existing sample files with expected values
EXISTING_FILES = [
    (str(REPO_ROOT / "data/stations/local_geometry.txt"), None, "m/s", "velocity","local"),
    (str(REPO_ROOT / "data/stations/global_geometry.txt"), None, "m/s^2", "acceleration","global")
]

@pytest.fixture(params=[
    ("""Name Latitude(WGS84) Longitude(WGS84) Elevation NoiseLevel(m/s^2) GaugeLength=1.5(m)
    A    37.7749        -122.4194        10.5       0.001
    B    34.0522        -118.2437        20.0       0.002
    C    40.7128        -74.0060         15.3       0.0015
    """, 1.5, "m/s^2", "acceleration","global"),
    ("""Name Latitude(WGS84) Longitude(WGS84) Elevation(m) NoiseLevel(1/s) GaugeLength=2.0(cm)
    D    35.6895        139.6917         12.0       0.0005
    E    51.5074        -0.1278          25.0       0.0008
    """, 0.02, "1/s", "strain rate","global"),
    ("""Name Latitude(WGS84) Longitude(WGS84) Elevation(ft) NoiseLevel(m) GaugeLength=3.5(ft)
    F    -33.8688       151.2093         5.0        0.003
    G    48.8566        2.3522           18.0       0.0012
    """, 1.0668, "m", "displacement","global")
] + EXISTING_FILES)

def sample_geometry_file(request):
    """Creates temporary sample geometry files for testing or uses existing files."""
    if isinstance(request.param, tuple):
        file_path, expected_gauge_length, expected_noise_unit, expected_noise_type, expected_coordinate_system = request.param
    else:
        file_path = request.param
        expected_gauge_length = None
        expected_noise_unit = None
        expected_noise_type = None

    if os.path.exists(file_path):
        yield file_path, expected_gauge_length, expected_noise_unit, expected_noise_type, expected_coordinate_system
    else:
        temp_file = tempfile.NamedTemporaryFile(delete=False, mode='w')
        temp_file.write(file_path)
        temp_file.close()
        yield temp_file.name, expected_gauge_length, expected_noise_unit, expected_noise_type, expected_coordinate_system
        os.remove(temp_file.name)  # Cleanup after test

def test_read_geometry(sample_geometry_file):
    """Test the read_geometry function with multiple sample files."""
    file_path, expected_gauge_length, expected_noise_unit, expected_noise_type, expected_coordinate_system = sample_geometry_file
    df = read_geometry(file_path)

    # Check if DataFrame is not empty
    assert isinstance(df, pd.DataFrame), "The function should return a DataFrame."
    assert not df.empty, "DataFrame should not be empty."

    # Check expected columns exist
    expected_columns = {'Name', 'X', 'Y', 'Z', 'NoiseLevel'}
    assert expected_columns.issubset(df.columns), f"Missing expected columns: {expected_columns - set(df.columns)}"

    # Check metadata
    assert df.attrs['_is_combined'] is False, "Geometry should not be marked as combined."    
    #assert 'gauge_length' in df.attrs, "Gauge length should be present in attributes."
    assert 'noise_unit' in df.attrs, "Noise unit should be present in attributes."
    assert 'noise_type' in df.attrs, "Noise type should be present in attributes."
    assert 'coordinate_system' in df.attrs, "Coordinate system should be present in attributes."

    # Check specific expected values if provided
    if expected_gauge_length is not None:
        assert df.attrs['gauge_length'] == pytest.approx(expected_gauge_length, rel=1e-3), "Gauge length is incorrect."
    if expected_noise_unit is not None:
        assert df.attrs['noise_unit'] == expected_noise_unit, "Noise unit is incorrect."
    if expected_noise_type is not None:
        assert df.attrs['noise_type'] == expected_noise_type, "Noise type is incorrect."
    if expected_coordinate_system is not None:
        assert df.attrs['coordinate_system'] == expected_coordinate_system, "Coordinate system is incorrect."


# Files that would be misread without a message (#32)
STATION_HEADER = "Name Northing(m) Easting(m) Elevation(m) NoiseLevel(m/s)\n"


def read_text(tmp_path, content, encoding="utf-8"):
    path = tmp_path / "geometry.txt"
    path.write_text(content, encoding=encoding)
    return read_geometry(str(path))


class TestRows:
    """Every row must have one value for each column of the header."""

    @pytest.mark.parametrize("row", ["ST 2 4000 0 120 5e-9", "\t4000\t0\t120\t5e-9", "ST2 4000 0 120",
                                     "ST2 4000 0 120 5e-9 7"])
    def test_rows_with_another_number_of_values_are_rejected(self, tmp_path, row):
        """A name with a space, an empty name, a missing value and an additional one: the error gives the line."""
        with pytest.raises(ValueError, match="Line 3 of the geometry file"):
            read_text(tmp_path, STATION_HEADER + f"ST1 0 0 120 5e-9\n{row}\n")

    def test_blank_lines_and_names_in_quotes_are_read(self, tmp_path):
        df = read_text(tmp_path, STATION_HEADER + '\n"ST 1" 0 0 120 5e-9\n   \nST2 4000 10 120 6e-9  \n\t\n')
        assert df["Name"].tolist() == ["ST 1", "ST2"]
        np.testing.assert_array_equal(df[["Y", "X", "Z", "NoiseLevel"]], [[0, 0, -120, 5e-9], [4000, 10, -120, 6e-9]])

    @pytest.mark.parametrize("repeated", [False, True], ids=["header only", "also in the rows"])
    @pytest.mark.parametrize("place", [0, 2, 4])
    def test_gauge_length_at_any_place_of_the_header(self, tmp_path, place, repeated):
        """The columns after GaugeLength keep their values, also if the rows repeat the gauge length."""
        header = ["Northing(m)", "Easting(m)", "Elevation(m)", "NoiseLevel(strain)"]
        rows = [["0", "100", "-10", "5e-9"], ["1", "100", "-20", "6e-9"]]
        header.insert(place, "GaugeLength=10(m)")
        for row in rows if repeated else ():
            row.insert(place, "10")
        df = read_text(tmp_path, "\n".join(" ".join(values) for values in [header, *rows]))
        assert df.attrs["gauge_length"] == 10
        np.testing.assert_array_equal(df[["Y", "X", "Z", "NoiseLevel"]], [[0, 100, 10, 5e-9], [1, 100, 20, 6e-9]])

    def test_a_name_with_a_space_is_not_taken_for_a_repeated_gauge_length(self, tmp_path):
        with pytest.raises(ValueError, match="Line 2 of the geometry file has 6 values"):
            read_text(tmp_path, STATION_HEADER.replace("\n", " GaugeLength=10(m)\n") + "CH 1 0 0 10 5e-9\n")

    @pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"], ids=["UTF-8", "byte order mark"])
    def test_text_outside_ascii(self, tmp_path, encoding):
        df = read_text(tmp_path, "Name Northing(m) Easting(m) Elevation(m) NoiseLevel(\u03b5)\n"
                                 "M\u00fcllheim 0 0 0 5e-9\n", encoding=encoding)
        assert df["Name"].tolist() == ["M\u00fcllheim"]
        assert df.attrs["noise_type"] == "strain"


class TestUnits:
    """Units of the coordinates, and degrees below the combined headers of the example files."""

    @pytest.mark.parametrize("unit, metres", [("m", 1), ("km", 1000), ("cm", 0.01), ("mm", 0.001), ("ft", 0.3048),
                                              ("in", 0.0254)])
    def test_known_units(self, tmp_path, unit, metres):
        df = read_text(tmp_path, f"Northing({unit}) Easting({unit}) Elevation({unit}) NoiseLevel(m/s)\n"
                                 "4000 3000 -2 5e-9\n")
        np.testing.assert_allclose(df[["Y", "X", "Z"]], np.array([[4000, 3000, 2]]) * metres)

    @pytest.mark.parametrize("unit", ["feet", "yd", "KM", "M", "UTM"])
    def test_unknown_units_are_rejected(self, tmp_path, unit):
        with pytest.raises(ValueError, match=f"Unrecognized unit for coordinate columns: {unit}"):
            read_text(tmp_path, f"Northing({unit}) Easting({unit}) Elevation({unit}) NoiseLevel(m/s)\n"
                                "4000 3000 -2 5e-9\n")

    @pytest.mark.parametrize("columns, row, warns", [
        ("Latitude(WGS84)/Northing(m) Longitude(WGS84)/Easting(m)", "50.1091 18.9215", True),
        ("Latitude(WGS84)/Northing(m) Longitude(WGS84)/Easting(m)", "0 0", False),
        ("Latitude(WGS84)/Northing(m) Longitude(WGS84)/Easting(m)", "1470.5 18.9215", False),
        ("Northing(m) Easting(m)", "50.1091 18.9215", False)])
    def test_warning_about_degrees_read_as_metres(self, tmp_path, columns, row, warns):
        """Degrees below a combined header give a warning; a cable at the origin and other columns do not."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            df = read_text(tmp_path, f"{columns} Elevation(m) NoiseLevel(m/s)\n{row} 0 5e-9\n{row} -10 5e-9\n")
        assert ["look like degrees" in str(w.message) for w in caught] == [True] * warns
        assert df["Y"].iloc[0] == float(row.split()[0])


class TestNoiseLevels:
    """Noise levels and gauge lengths must be positive; a receiver without a noise level records nothing."""

    @pytest.mark.parametrize("noise", ["0", "-5e-9", "inf"])
    def test_noise_that_is_not_positive_is_rejected(self, tmp_path, noise):
        with pytest.raises(ValueError, match="NoiseLevel values must be positive"):
            read_text(tmp_path, STATION_HEADER + f"ST1 0 0 120 5e-9\nST2 4000 0 120 {noise}\n")

    def test_a_missing_noise_level_gives_a_warning(self, tmp_path):
        with pytest.warns(UserWarning, match="1 of 2 receivers have no noise level"):
            df = read_text(tmp_path, STATION_HEADER + "ST1 0 0 120 5e-9\nST2 4000 0 120 NaN\n")
        assert np.isnan(df["NoiseLevel"].iloc[1])

    def test_a_gauge_length_of_zero_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="GaugeLength must be positive"):
            read_text(tmp_path, "Northing(m) Easting(m) Elevation(m) NoiseLevel(1/s) GaugeLength=0(m)\n0 0 -10 5e-9\n")
