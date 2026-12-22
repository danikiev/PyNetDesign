"""Tests for the reader of the velocity model."""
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
