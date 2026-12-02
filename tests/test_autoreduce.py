import h5py
import numpy as np
import pytest
import scipp as sc
from sfdata import SFScanInfo

import cristallina_scipp as cs
from cristallina_scipp import autoreduce, channels, testing
from cristallina_scipp.autoreduce import ReducedCache

WINDOWS = {"bragg": (1.5, None), "fluorescence": (1.5, 1.8)}
KW = dict(cutoff=1.5, upper_cutoff=1.8, i0_cutoff=0.6)


@pytest.fixture
def reduced(tmp_path):
    """A rocking scan in which I0 misses a pulse in step 10, reduced into tmp_path / "reduced"."""
    path = testing.fluorescence_energy_scan(tmp_path / "p12345" / "raw")
    autoreduce.reduce_run(path, tmp_path / "reduced", WINDOWS, i0_cutoffs=(0.6, 0.9))
    return SFScanInfo(str(path)), tmp_path / "reduced"


def test_a_series_from_the_reduced_cache_matches_the_raw_files(reduced):
    scan, folder = reduced
    roi = cs.ROI(left=5, right=40, bottom=10, top=50)
    for kw in (KW, {**KW, "upper_cutoff": None, "i0_cutoff": 0.9}):
        raw = cs.reduce_scan(scan, channels.JF, channels.JF_I0, roi=roi, **kw)
        cached = cs.reduce_scan(scan, channels.JF, channels.JF_I0, roi=roi, cache=folder, **kw)
        assert cached.coords["from_cache"].values.all()
        assert sc.allclose(cached.data, raw.data, rtol=sc.scalar(1e-6))
        assert np.allclose(cached.coords["i0"].values, raw.coords["i0"].values)
        assert (cached.coords["n_pulses"].values == raw.coords["n_pulses"].values).all()
    assert raw.coords["n_pulses"].values[10] < raw.coords["n_pulses"].values[0]  # matched pulses, both ways


def test_settings_not_stored_are_read_from_the_raw_files(reduced):
    scan, folder = reduced
    for other in (dict(cutoff=1.6), dict(i0_cutoff=0.7)):
        with pytest.warns(UserWarning, match="the cache holds JF16T03V02 above 1.5 keV"):
            stack = cs.reduce_scan(scan, channels.JF, channels.JF_I0, cache=folder, **{**KW, **other})
        assert not stack.coords["from_cache"].values.any()


def test_readings_come_from_the_reduced_cache_without_opening_pv_files(reduced, monkeypatch):
    from cristallina_scipp import series

    scan, folder = reduced
    raw = cs.run_readings(scan)
    monkeypatch.setattr(series, "_open_h5", None)  # any PV file opened would fail
    cached = cs.run_readings(scan, cache=ReducedCache(folder))
    assert raw.keys() == cached.keys()
    for name in raw:
        assert sc.allclose(cached[name], raw[name], equal_nan=True), name


def test_caches_are_tried_in_order(reduced, tmp_path):
    from test_cache import butler

    scan, folder = reduced
    butler(scan, tmp_path / "cachedir", cutoff=1.5, i0_cutoff=0.5)
    kw = {**KW, "upper_cutoff": None}
    tiers = cs.reduce_scan(scan, channels.JF, channels.JF_I0, cache=[folder, tmp_path / "cachedir"], **kw)
    ours = cs.reduce_scan(scan, channels.JF, channels.JF_I0, cache=folder, **kw)
    assert sc.identical(tiers, ours)  # ours first: matched pulses where I0 missed one in step 10
    butlers = cs.reduce_scan(scan, channels.JF, channels.JF_I0, cache=tmp_path / "cachedir", **kw)
    assert butlers.coords["from_cache"].values.all()
    differs = ~np.isclose(butlers.values, ours.values, rtol=1e-6).all(axis=(1, 2))
    assert differs.tolist() == [i == 10 for i in range(len(scan))]  # the butler's detector sum keeps I0's missed pulse


def test_reduce_run_skips_steps_already_written(reduced, monkeypatch):
    scan, folder = reduced
    with h5py.File(folder / "run0045.h5") as h5:
        assert sorted(h5) == [f"acq{i + 1:04}" for i in range(len(scan))]
    calls = []
    monkeypatch.setattr(autoreduce, "reduce_step", lambda *a, **k: calls.append(a))
    autoreduce.reduce_run(scan.fname, folder, WINDOWS, i0_cutoffs=(0.6, 0.9))
    assert calls == []  # same files, same settings: nothing to redo


def test_the_command_line(reduced, tmp_path, monkeypatch, capsys):
    scan, _ = reduced
    run = tmp_path / "p12345" / "raw" / "run0045"
    monkeypatch.setattr("sys.argv", ["autoreduce", str(run), str(tmp_path / "cli"), "--window", "fluorescence=1.5:1.8",
                                     "--i0-cutoffs", "0.6"])
    autoreduce.main()
    assert capsys.readouterr().out.strip() == str(tmp_path / "cli" / "run0045.h5")
    cached = cs.reduce_scan(scan, channels.JF, channels.JF_I0, cache=tmp_path / "cli", **KW)
    assert cached.coords["from_cache"].values.all()


@pytest.mark.filterwarnings("ignore:run 45:UserWarning")  # an edge, not a peak: the fit gives up
def test_a_catalogue_lists_its_caches_in_order(reduced, tmp_path):
    scan, folder = reduced
    (tmp_path / "p.toml").write_text('raw = "p12345/raw"\ncache = ["reduced", "cachedir"]\n'
                                     '[rois]\n"peak" = { left = 5, right = 40, bottom = 10, top = 50 }\n'
                                     '[groups."energy"]\nruns = "45"\nroi = "peak"\n')
    cat = cs.Catalogue.load(tmp_path / "p.toml")
    assert cat.cache == [folder, tmp_path / "cachedir"]
    series = cat.series("energy", n_edge=2, **KW)
    assert series["curves"]["45"].coords["from_cache"].values.all()
