"""reduce_scan reading the butler's joblib cache, written here by cristallina's own functions as the butler does."""

import numpy as np
import pytest
import scipp as sc
from sfdata import SFScanInfo

import cristallina_scipp as cs
from cristallina_scipp import channels, testing
from cristallina_scipp.cache import ButlerCache

analysis = pytest.importorskip("cristallina.analysis")
joblib = pytest.importorskip("joblib")

KW = dict(cutoff=1.5, upper_cutoff=None, i0_cutoff=0.6)


def butler(scan, cachedir, cutoff=1.5, i0_cutoff=0.5, steps=None):
    """What calculate_JF_stacks caches for each step: the detector sum and the per-pulse I0 crops."""
    memory = joblib.Memory(cachedir, verbose=0, compress=2)
    stack_sum = memory.cache(analysis.perform_image_stack_sum.func, ignore=["batch_size"])
    roi_crop = memory.cache(analysis.perform_image_roi_crop.func, ignore=["batch_size"])
    for i in range(len(scan)) if steps is None else steps:
        files = [f for f in scan.files[i] if "JF" in f]
        stack_sum(files, channel=channels.JF, lower_cutoff_threshold=cutoff, upper_cutoff_threshold=None)
        roi_crop(files, channel=channels.JF_I0, lower_cutoff=i0_cutoff)


@pytest.fixture
def scan(tmp_path):
    return SFScanInfo(str(testing.rocking_scan(tmp_path / "p12345" / "raw")))


def test_cached_steps_match_the_raw_files_and_the_rest_are_read(scan, tmp_path):
    butler(scan, tmp_path / "cachedir", steps=range(0, len(scan), 2))  # the butler has done every other step
    roi = cs.ROI(left=5, right=40, bottom=10, top=50)
    raw = cs.reduce_scan(scan, channels.JF, channels.JF_I0, roi=roi, **KW)
    cached = cs.reduce_scan(scan, channels.JF, channels.JF_I0, roi=roi, cache=tmp_path / "cachedir", **KW)

    assert cached.coords["from_cache"].values.tolist() == [i % 2 == 0 for i in range(len(scan))]
    assert not raw.coords["from_cache"].values.any()
    assert sc.allclose(cached.data, raw.data, rtol=sc.scalar(1e-6))
    assert np.allclose(cached.coords["i0"].values, raw.coords["i0"].values)
    assert (cached.coords["n_pulses"].values == raw.coords["n_pulses"].values).all()
    assert raw.sum().value > 0


def test_the_cache_is_used_only_where_it_matches(scan, tmp_path):
    butler(scan, tmp_path / "cachedir", steps=[0])
    cache = ButlerCache(tmp_path / "cachedir")
    reduce = lambda **kw: cs.reduce_scan(scan, channels.JF, channels.JF_I0, cache=cache, **{**KW, **kw})  # noqa: E731
    assert reduce().coords["from_cache"].values[0]
    for other in (dict(cutoff=1.6), dict(upper_cutoff=1.8), dict(i0_cutoff=0.4), dict(i0_cutoff=None)):
        with pytest.warns(UserWarning, match="no step came from the cache") as warned:  # cutoffs it can't reproduce
            assert not reduce(**other).coords["from_cache"].values.any(), other
    assert "holds JF16T03V02 above 1.5 keV; JF20T01V01 I0 crops above 0.5 keV" in str(warned[-1].message)
    assert reduce(i0_cutoff=0.9).coords["from_cache"].values[0]  # I0 crops cut at 0.5 can be cut again higher


def test_a_series_picks_up_steps_the_butler_finishes_later(scan, tmp_path):
    cache = ButlerCache(tmp_path / "cachedir")
    reduce = lambda: cs.reduce_scan(scan, channels.JF, channels.JF_I0, cache=cache, **KW)  # noqa: E731
    with pytest.warns(UserWarning, match="holds nothing for this run"):
        assert not reduce().coords["from_cache"].values.any()
    butler(scan, tmp_path / "cachedir")
    assert reduce().coords["from_cache"].values.all()


def test_series_settings_record_the_cache(scan, tmp_path):
    butler(scan, tmp_path / "cachedir")
    series = cs.run_series({55: scan}, channels.JF, channels.JF_I0, cache=tmp_path / "cachedir", **KW)
    assert series["settings"]["cache"] == str(tmp_path / "cachedir")
    assert series["curves"]["55"].coords["from_cache"].values.all()


def test_a_catalogue_cache_is_used_by_its_series(scan, tmp_path):
    butler(scan, tmp_path / "cachedir")
    (tmp_path / "p.toml").write_text('raw = "p12345/raw"\ncache = "cachedir"\n'
                                     '[rois]\n"peak" = { left = 5, right = 40, bottom = 10, top = 50 }\n'
                                     '[groups."rocking"]\nruns = "55"\nroi = "peak"\n')
    cat = cs.Catalogue.load(tmp_path / "p.toml")
    assert cat.cache == tmp_path / "cachedir"
    assert cat.series("rocking", **KW)["curves"]["55"].coords["from_cache"].values.all()


def test_an_entry_without_its_output_is_a_miss(scan, tmp_path):
    butler(scan, tmp_path / "cachedir", steps=[0, 1])
    sums = sorted((tmp_path / "cachedir").rglob("perform_image_stack_sum/*/output.pkl"))
    sums[0].unlink()  # metadata.json stays, as when joblib's output is gone or not yet written
    cached = cs.reduce_scan(scan, channels.JF, channels.JF_I0, cache=ButlerCache(tmp_path / "cachedir"), **KW)
    assert cached.coords["from_cache"].values[:2].sum() == 1
