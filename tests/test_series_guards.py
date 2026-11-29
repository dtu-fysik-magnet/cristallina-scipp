"""Guards against results that look fine but are not: double corrections, fits to noise, dropped labels."""

import numpy as np
import pytest
import scipp as sc
from sfdata import SFScanInfo

import cristallina_scipp as cs
from cristallina_scipp import ROI, channels, testing
from cristallina_scipp.corrections import correct_transmission

KW = dict(cutoff=7.0, i0_cutoff=2.5, photon_energy=7.511)
PEAK = ROI(left=0, right=64, bottom=22, top=38, name="peak")


def test_a_correction_applies_once():
    run = sc.array(dims=["run"], values=[1, 2], unit=None)
    ones = sc.ones(dims=["run"], shape=[2])
    summary = sc.Dataset({k: ones.copy() for k in ("integral", "area", "height")},
                         coords={"run": run, "transmission_fe": 0.5 * ones, "transmission_exp": 0.1 * ones})
    series = sc.DataGroup({"summary": summary, "settings": sc.DataGroup({"i0": channels.GASMONITOR})})
    once = correct_transmission(series)
    assert np.allclose(once["summary"]["integral"].values, 20)
    with pytest.raises(ValueError, match="transmission correction is already applied"):
        correct_transmission(once)  # the notebook cell run again


def test_a_run_without_a_peak_has_no_fit_values(tmp_path):
    scans = {55: SFScanInfo(str(testing.rocking_scan(tmp_path, run=55))),
             56: SFScanInfo(str(testing.rocking_scan(tmp_path, run=56, seed=4, scale=0.0)))}  # background only
    with pytest.warns(UserWarning, match="run 56: .*; fit values are NaN"):
        s = cs.run_series(scans, channels.JF, channels.JF_I0, roi=PEAK, **KW)["summary"]
    assert np.isfinite(s["center"].values[0]) and np.isnan(s["center"].values[1])
    assert np.isnan(s["fwhm"].values[1]) and np.isfinite(s["integral"].values[1])  # the integral is still measured


CATALOGUE = """raw = "raw"
[rois]
"peak" = { left = 0, right = 64, bottom = 22, top = 38 }
[groups."cold"]
runs = "1"
roi = "peak"
nominal_temperature = 2.0
[groups."warm"]
runs = "2"
roi = "peak"
nominal_temperatur = 20.0
"""


def test_a_label_on_only_some_groups_is_named(tmp_path):
    for run in (1, 2):
        testing.rocking_scan(tmp_path / "raw", run=run, seed=run)
    (tmp_path / "experiment.toml").write_text(CATALOGUE)
    cat = cs.Catalogue.load(tmp_path / "experiment.toml")
    with pytest.warns(UserWarning) as caught:
        s = cat.series(["cold", "warm"], **KW)["summary"]
    messages = [str(w.message) for w in caught]
    assert "label 'nominal_temperature' is not a coordinate: warm lack it" in messages
    assert "label 'nominal_temperatur' is not a coordinate: cold lack it" in messages
    assert "nominal_temperature" not in s.coords
