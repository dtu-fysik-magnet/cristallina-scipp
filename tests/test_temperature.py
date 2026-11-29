"""Temperatures from the dilution fridge's LakeShore channels, and every reading's statistics over a run's steps."""

import numpy as np
import plopp as pp
import pytest
import scipp as sc
from sfdata import SFScanInfo

import cristallina_scipp as cs
from cristallina_scipp import testing


def test_every_lakeshore_channel_is_read_at_every_step(tmp_path):
    scan = SFScanInfo(str(testing.rocking_scan(tmp_path, temperature=(1.0, 1.2))))
    readings = cs.run_readings(scan)
    t = {k: v for k, v in readings.items() if k.startswith("temperature")}
    assert set(t) == {"temperature_A", "temperature_7", "temperature_8", "temperature_setpoint"}
    assert all(v.unit == "K" and v.dims == ("step",) and v.shape == (len(scan),) for v in t.values())
    assert np.allclose(t["temperature_8"].values, np.linspace(1.0, 1.2, len(scan)))
    assert np.isclose(cs.run_metadata(scan)["temperature_8"].value, 1.1)
    ends = cs.run_readings(scan, steps=(0, -1))["temperature_8"].values
    assert np.allclose(ends, [1.0, 1.2])


def test_named_thermometers_replace_channel_names(tmp_path):
    scan = SFScanInfo(str(testing.rocking_scan(tmp_path, temperature=(1.0, 1.0))))
    meta = cs.run_metadata(scan, {"sample": "8", "stick": "SARES31-DIL-LS1:7_KELVIN"})
    assert np.isclose(meta["temperature_sample"].value, 1.0) and "temperature_8" not in meta
    assert "temperature_stick" in meta and "temperature_7" not in meta and "temperature_A" in meta
    with pytest.warns(UserWarning, match="3_KELVIN not in"):
        assert np.isnan(cs.run_metadata(scan, {"cold_plate": "3"})["temperature_cold_plate"].value)


CATALOGUE = """raw = "raw"
[temperatures]
sample = "8"
[rois]
"peak" = { left = 0, right = 64, bottom = 22, top = 38 }
[groups."warming"]
runs = "1-2"
roi = "peak"
"""


def test_series_keep_readings_per_step_and_their_statistics(tmp_path):
    testing.rocking_scan(tmp_path / "raw", run=1, temperature=(2.0, 2.4))
    testing.rocking_scan(tmp_path / "raw", run=2)  # channel 8 not recorded: NaN, not an error
    (tmp_path / "experiment.toml").write_text(CATALOGUE)
    cat = cs.Catalogue.load(tmp_path / "experiment.toml")
    with pytest.warns(UserWarning, match="8_KELVIN not in"):  # a named thermometer is expected in every run
        out = cat.series("warming", cutoff=7.0, i0_cutoff=2.5)

    mean = out["summary"].coords["temperature_sample"].values
    assert np.isclose(mean[0], 2.2) and np.isnan(mean[1])
    stats = out["readings"]["temperature_sample"]
    assert stats.dims == ("run", "statistic") and stats.unit == "K"
    assert np.isclose(stats["statistic", sc.scalar("min")].values[0], 2.0)
    assert np.isclose(stats["statistic", sc.scalar("max")].values[0], 2.4)
    assert np.isclose(stats["statistic", sc.scalar("std")].values[0], np.linspace(2.0, 2.4, 41).std())
    assert np.isnan(stats["statistic", sc.scalar("max")].values[1])
    assert np.allclose(out["readings"]["field"]["statistic", sc.scalar("std")].values, 0)  # same names, any reading
    assert out["readings"]["field"].dtype == sc.DType.vector3
    curve = out["curves"]["1"]
    assert np.allclose(curve.coords["temperature_sample"].values, np.linspace(2.0, 2.4, curve.sizes["step"]))
    assert out["settings"]["temperatures"] == "sample=8"
    pp.plot(out["summary"]["integral"], coords=["temperature_sample"])  # means plot as coordinates

    table = cat.overview()  # first and last steps only
    assert np.isclose(table.loc[1, "temperature_sample"], 2.2) and table.loc[2, "status"] == "missing PVs"

    (tmp_path / "experiment.toml").write_text(CATALOGUE.replace('sample = "8"', "sample = 8"))
    with pytest.raises(ValueError, match="temperatures.sample"):
        cs.Catalogue.load(tmp_path / "experiment.toml")


def test_vector_statistics_are_per_component():
    from cristallina_scipp.series import STATISTICS, _statistics

    b = np.array([[0, 1, 2], [0, 3, 1], [np.nan] * 3])  # a step without a reading is left out
    stats = dict(zip(STATISTICS, _statistics(b)))
    assert np.allclose(stats["mean"], [0, 2, 1.5]) and np.allclose(stats["std"], [0, 1, 0.5])
    assert np.allclose(stats["min"], [0, 1, 1]) and np.allclose(stats["max"], [0, 3, 2])  # corners, not readings
    assert np.isnan(_statistics(np.full((2, 3), np.nan))).all() and _statistics(np.full(2, np.nan)).shape == (4,)
