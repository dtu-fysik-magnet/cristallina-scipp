"""Background from bands beside the ROI, as the beamline notebooks' background="bands"."""

import numpy as np
import pytest

import cristallina_scipp as cs
from cristallina_scipp import channels, testing

KW = dict(cutoff=7.0, i0_cutoff=2.5, photon_energy=7.511)


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    cat = cs.Catalogue.load(testing.example_experiment(tmp_path_factory.mktemp("exp")))
    run = cat.runs("energy 0T")[0]
    return {run: cat.scan(run)}, run, cat.rois["peak A"]


@pytest.mark.parametrize("bottom", [None, 3])  # the catalogue's ROI, and one whose lower band is cut at row 0
def test_bands_are_subtracted_per_step(experiment, bottom):
    scans, run, roi = experiment
    if bottom is not None:
        roi = cs.ROI(roi.left, roi.right, bottom, bottom + roi.height)
    out = cs.run_series(scans, channels.JF, channels.JF_I0, roi=roi, background="bands", bg_height=5, bg_gap=2,
                        n_edge=0, **KW)
    lo = max(0, roi.bottom - 7)
    big = cs.reduce_scan(scans[run], channels.JF, channels.JF_I0, roi=cs.ROI(roi.left, roi.right, lo, roi.top + 7),
                         **KW).values
    y = np.arange(lo, roi.top + 7)
    band = ((y >= roi.bottom - 7) & (y < roi.bottom - 2)) | ((y >= roi.top + 2) & (y < roi.top + 7))
    inside = (y >= roi.bottom) & (y < roi.top)
    expected = big[:, inside].sum(axis=(1, 2)) - big[:, band].mean(axis=(1, 2)) * inside.sum() * roi.width
    curve = out["curves"][str(run)]
    np.testing.assert_allclose(curve.values * curve.coords["i0"].values, expected)
    assert out["settings"]["background"] == "bands" and out["settings"]["bg_height"] == 5
    assert out["summary"].coords["roi_bottom"].values[0] == roi.bottom


def test_bands_need_an_roi(experiment):
    scans, _, _ = experiment
    with pytest.raises(ValueError, match="needs an ROI"):
        cs.run_series(scans, channels.JF, channels.JF_I0, background="bands", **KW)
