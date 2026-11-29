"""Smaller fixes from the v0.1.0 review: batched pixel energies, zero-count weights, angle units, version."""

from importlib.metadata import version

import numpy as np
import pytest
import scipp as sc
from sfdata import SFScanInfo

import cristallina_scipp as cs
from cristallina_scipp import testing
from cristallina_scipp.peaks import fit_peaks


def test_pixel_energies_read_in_batches(tmp_path):
    scan = SFScanInfo(str(testing.fluorescence_energy_scan(tmp_path, run=45)))
    whole, batched = cs.pixel_energies(scan, range(3), batch_size=10_000), cs.pixel_energies(scan, range(3), batch_size=3)
    assert sc.identical(whole, batched) and whole.sum().value > 0
    edges = sc.linspace("energy", 5000.0, 7000.0, 21, unit="eV")  # bins in any energy unit
    assert cs.pixel_energies(scan, 0, bins=edges).coords["energy"].unit == sc.Unit("keV")


def test_zero_count_points_keep_their_weight():
    x = np.linspace(-1, 1, 81)
    expected = 2 + 40 * np.exp(-0.5 * (x / 0.1) ** 2)
    counts = np.random.default_rng(1).poisson(expected).astype(float)
    assert (counts == 0).any()  # the tails have empty points
    da = sc.DataArray(sc.array(dims=["x"], values=counts, variances=counts, unit="counts"),
                      coords={"x": sc.array(dims=["x"], values=x, unit="deg")})
    result = fit_peaks(da)["result"]
    assert np.all(result.weights > 0) and np.all(np.isfinite(result.weights))


def test_pixel_hkl_needs_an_angle():
    pytest.importorskip("cristallina")
    from cristallina_scipp.rsm import pixel_hkl

    stack = sc.DataArray(sc.zeros(dims=["step", "y", "x"], shape=[2, 2, 2]),
                         coords={"readback": sc.array(dims=["step"], values=[1.0, 2.0], unit=None),
                                 "y": sc.arange("y", 2, unit=None), "x": sc.arange("x", 2, unit=None)})
    with pytest.raises(ValueError, match="readback has no unit"):
        pixel_hkl(stack, sample=None, detector=None, energy=7511.0)
    stack.coords["readback"].unit = "mm"
    with pytest.raises(sc.UnitError):
        pixel_hkl(stack, sample=None, detector=None, energy=7511.0)


def test_version_is_the_installed_one():
    assert cs.__version__ == version("cristallina-scipp")
