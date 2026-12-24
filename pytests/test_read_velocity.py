"""Tests for the reader of the velocity model."""
import pytest

from pynetdesign.modelling.io import read_velocity


def test_s_wave_velocity(tmp_path):
    """The table has the S-wave velocity, Vp / VpVsRatio, and each column has a description and a unit."""
    path = tmp_path / "velocity_model.txt"
    path.write_text("Depth(m) Vp(m/s) Vp/Vs Qp Qs density(kg/m^3) Ep(anisotropy) Dt(anisotropy) Gm(anisotropy)\n"
                    "0 2370 2 100 100 2500 0 0 0\n")
    velocity_df = read_velocity(str(path))
    assert velocity_df.at[0, "Vs"] == 1185.0
    assert set(velocity_df.columns) == set(velocity_df.attrs["parameter_descriptions"])
    assert set(velocity_df.columns) == set(velocity_df.attrs["parameter_units"])


@pytest.mark.parametrize("row, n_values", [("0 2370 2 100 2500 0 0 0", 8), ("0 2370 2 100 100 2500 0 0 0 9", 10)],
                         ids=["missing", "additional"])
def test_rows_with_another_number_of_values_are_rejected(tmp_path, row, n_values):
    """Without Qs, the density would become Qs, and the density 0 (#32). The error gives the line of the file."""
    path = tmp_path / "velocity_model.txt"
    header = "Depth(m) Vp(m/s) Vp/Vs Qp Qs density(kg/m^3) Ep(anisotropy) Dt(anisotropy) Gm(anisotropy)\n"
    path.write_text(header + "\n" + row + "\n")
    with pytest.raises(ValueError, match=f"Line 3 of the velocity file has {n_values} values, but the header has 9"):
        read_velocity(str(path))
    path.write_text(header + "\n0 2370 2 100 100 2500 0 0 0\n")
    assert read_velocity(str(path)).at[0, "Rho"] == 2500
