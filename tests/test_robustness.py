"""Scans run downwards, steps without pulses, and ROIs past the detector's edge."""

import h5py
import numpy as np
import pytest
import scipp as sc
from sfdata import SFScanInfo

import cristallina_scipp as cs
from cristallina_scipp import ROI, channels, testing
from cristallina_scipp.peaks import integrate

KW = dict(cutoff=7.0, i0_cutoff=2.5, photon_energy=7.511)
PEAK = ROI(left=0, right=64, bottom=22, top=38, name="peak")


def test_a_downward_scan_integrates_like_an_upward_one():
    x = np.linspace(-1, 1, 41)
    y = 5 + 2 * x + 100 * np.exp(-0.5 * (x / 0.1) ** 2)
    up = sc.DataArray(sc.array(dims=["step"], values=y, variances=y, unit="counts"),
                      coords={"readback": sc.array(dims=["step"], values=x, unit="deg")})
    def reorder(i):
        return sc.DataArray(sc.array(dims=["step"], values=y[i], variances=y[i], unit="counts"),
                            coords={"readback": sc.array(dims=["step"], values=x[i], unit="deg")})
    down, shuffled = reorder(np.arange(41)[::-1]), reorder(np.random.default_rng(0).permutation(41))
    a = [integrate(c, coord="readback") for c in (up, down, shuffled)]
    assert a[0]["area"].value > 0
    for other in a[1:]:
        assert np.isclose(other["area"].value, a[0]["area"].value)
        assert np.isclose(other["area"].variance, a[0]["area"].variance)
    assert np.allclose(a[1]["background"].values, a[0]["background"].values[::-1])  # in the caller's order


def test_rois_must_be_on_the_detector(tmp_path):
    with pytest.raises(ValueError, match="0 <= left"):
        PEAK.expand(x=5)
    with pytest.raises(ValueError, match="0 <= bottom"):
        PEAK.shift(y=-30)
    scan = SFScanInfo(str(testing.rocking_scan(tmp_path)))
    with pytest.raises(ValueError, match="past the detector's edge"):
        cs.reduce_scan(scan, channels.JF, roi=ROI(left=50, right=70, bottom=22, top=38))


def test_a_step_without_pulses_is_left_out_not_fatal(tmp_path):
    path = testing.rocking_scan(tmp_path)
    scan = SFScanInfo(str(path))
    i0_file = next((path.parents[1] / "data").glob(f"acq0006.{channels.JF_I0}.h5"))
    with h5py.File(i0_file, "r+") as f:  # I0 recorded other pulses than the detector: none match
        f[f"data/{channels.JF_I0}/pulse_id"][...] += 10**6
    with pytest.warns(UserWarning, match="step 5: no pulse in both"):
        stack = cs.reduce_scan(scan, channels.JF, channels.JF_I0, roi=PEAK, **KW)
    assert stack.coords["n_pulses"].values[5] == 0 and np.isnan(stack.values[5]).all()

    with pytest.warns(UserWarning, match=r"run 55: steps \[5\] have no pulses"):
        out = cs.run_series({55: scan}, channels.JF, channels.JF_I0, roi=PEAK, **KW)
    s = out["summary"]
    assert np.isfinite(s["integral"].values[0]) and np.isfinite(s["center"].values[0])
    assert np.isnan(out["curves"]["55"].values[5])  # the stored curve keeps the step
