import os
from pathlib import Path

import h5py
import numpy as np
import pytest
import scipp as sc
from sfdata import SFScanInfo

import cristallina_scipp as cs
from cristallina_scipp import autoreduce, channels, testing
from cristallina_scipp.autoreduce import ReducedCache
from cristallina_scipp.cache import ButlerCache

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
    second = ButlerCache(tmp_path / "cachedir")
    tiers = cs.reduce_scan(scan, channels.JF, channels.JF_I0, cache=[folder, second], **kw)
    ours = cs.reduce_scan(scan, channels.JF, channels.JF_I0, cache=folder, **kw)
    assert sc.identical(tiers, ours)  # ours first: matched pulses where I0 missed one in step 10
    assert not second._seen  # ours held every step: the butler's cache was never indexed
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
    renamed = {"elastic": WINDOWS["bragg"], "fluo": WINDOWS["fluorescence"]}
    autoreduce.reduce_run(scan.fname, folder, renamed, i0_cutoffs=(0.6, 0.9))
    assert calls == []  # windows are their cutoffs: a new name is not a new window
    autoreduce.reduce_run(scan.fname, folder, WINDOWS, i0_cutoffs=(0.6, 0.9))
    with h5py.File(folder / "run0045.h5", "a") as h5:  # as if written with an integer cutoff
        h5["acq0001"].attrs["i0_cutoffs"] = "[0.6, 0.9]".replace("0.6", "6e-1")
    autoreduce.reduce_run(scan.fname, folder, WINDOWS, i0_cutoffs=(0.6, 0.9))
    assert calls == []  # the same numbers, written differently


def test_a_new_window_is_added_and_the_others_kept(reduced, monkeypatch):
    scan, folder = reduced
    with h5py.File(folder / "run0045.h5") as h5:
        before = h5["acq0001/fluorescence/value"][()]
    asked = []
    step = autoreduce.reduce_step
    monkeypatch.setattr(autoreduce, "reduce_step", lambda data, windows, *a, **k: asked.append(dict(windows))
                        or step(data, windows, *a, **k))
    wider = {"fluorescence": (1.4, 1.9), "bragg": WINDOWS["bragg"]}  # "fluorescence" taken by 1.5-1.8
    autoreduce.reduce_run(scan.fname, folder, wider, i0_cutoffs=(0.6, 0.9))
    assert asked and all(w == {"fluorescence": (1.4, 1.9)} for w in asked)  # only the missing one is summed
    with h5py.File(folder / "run0045.h5") as h5:
        assert sorted(h5["acq0001"]) == ["bragg", "fluorescence", "fluorescence 1.4-1.9", "i0", "pulse_id",
                                         "pv_means", "pv_names"]
        assert np.array_equal(h5["acq0001/fluorescence/value"][()], before)
    for window, kw in (((1.4, 1.9), dict(cutoff=1.4, upper_cutoff=1.9)), ((1.5, 1.8), KW)):
        raw = cs.reduce_scan(scan, channels.JF, channels.JF_I0, **{**KW, **kw})
        cached = cs.reduce_scan(scan, channels.JF, channels.JF_I0, cache=folder, **{**KW, **kw})
        assert cached.coords["from_cache"].values.all(), window
        assert sc.allclose(cached.data, raw.data, rtol=sc.scalar(1e-6))
    asked.clear()
    autoreduce.reduce_run(scan.fname, folder, wider, i0_cutoffs=(0.6, 0.9))
    assert asked == []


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
                                     '[windows]\nfluorescence = [1.5, 1.8]\n'
                                     '[groups."energy"]\nruns = "45"\nroi = "peak"\n')
    cat = cs.Catalogue.load(tmp_path / "p.toml")
    assert cat.cache == [folder, tmp_path / "cachedir"]
    series = cat.series("energy", n_edge=2, **KW)
    assert series["curves"]["45"].coords["from_cache"].values.all()


def test_images_are_stored_sparse_or_dense_whichever_is_smaller(tmp_path):
    with h5py.File(tmp_path / "x.h5", "w") as h5:
        sparse, dense = np.zeros((40, 30)), np.arange(1, 1201.0).reshape(40, 30)
        sparse[3, 4] = 7.0
        for name, image in (("sparse", sparse), ("dense", dense)):
            autoreduce._store(h5, name, image).attrs.update(lower=1.0, upper=np.nan)
        assert isinstance(h5["sparse"], h5py.Group) and isinstance(h5["dense"], h5py.Dataset)
        for name, image in (("sparse", sparse), ("dense", dense)):
            g = h5.create_group(f"acq000{1 + (name == 'dense')}")
            g.attrs.update(detector="d", i0="m")
            h5.copy(name, g)
            g["i0"], g["pulse_id"], g["pv_names"], g["pv_means"] = [[1.0]], [1], ["pv"], [0.0]
            g["i0"].attrs["cutoffs"] = [0.6]
        for n in ("sparse", "dense"):
            del h5[n]
    (tmp_path / "x.h5").rename(tmp_path / "run0001.h5")
    cache = ReducedCache(tmp_path)
    for acq, image in (("acq0001", sparse), ("acq0002", dense)):
        files = [f"/p12345/raw/run0001/data/{acq}.d.h5"]
        got = cache.step(files, "d", 1.0, None, "m", 0.6, (slice(2, 10), slice(1, 20)))[0]
        assert np.array_equal(got, image[2:10, 1:20])


def test_a_catalogue_group_is_reduced_into_its_cache_or_as_a_slurm_job(reduced, tmp_path, capsys):
    import subprocess

    scan, _ = reduced
    (tmp_path / "p.toml").write_text('raw = "p12345/raw"\ncache = ["ours", "cachedir"]\n'
                                     '[rois]\n"peak" = { left = 5, right = 40, bottom = 10, top = 50 }\n'
                                     '[windows]\nfluorescence = [1.5, 1.8]\n'
                                     '[groups."energy"]\nruns = "45"\nroi = "peak"\n')
    (tmp_path / "cachedir" / "cristallina").mkdir(parents=True)  # the butler's: never written to
    options = ["--i0-cutoffs", "0.6"]  # the windows are the catalogue's
    autoreduce.main(["--catalogue", str(tmp_path / "p.toml"), "--group", "energy", *options])
    assert capsys.readouterr().out.strip() == str(tmp_path / "ours" / "run0045.h5")
    assert cs.reduce_scan(scan, channels.JF, channels.JF_I0, cache=tmp_path / "ours", **KW).coords["from_cache"].values.all()

    autoreduce.main(["--catalogue", str(tmp_path / "p.toml"), "--group", "energy", "--slurm", *options])
    job = tmp_path / "job.sh"
    job.write_text(capsys.readouterr().out.replace(str(tmp_path / "ours"), str(tmp_path / "from_job")))
    assert "#SBATCH --array=0-0" in job.read_text() and "--window fluorescence=1.5:1.8" in job.read_text()
    subprocess.run(["bash", job], env={**os.environ, "SLURM_ARRAY_TASK_ID": "0", "SLURM_CPUS_PER_TASK": "1"},
                   check=True, capture_output=True)  # the task's body, run as SLURM would
    assert (tmp_path / "from_job" / "run0045.h5").is_file()
    assert "export PYTHONPATH=" in job.read_text()  # the job imports this cristallina_scipp, wherever it is installed


def test_runs_are_reduced_in_parallel_processes(reduced, tmp_path):
    scan, folder = reduced
    run = Path(scan.fname).parents[1]
    with pytest.warns(UserWarning, match="run9999"):  # a broken run is reported; the others go on
        done = autoreduce.reduce_runs([run, run.parent / "run9999"], tmp_path, windows={"fluorescence": (1.5, 1.8)},
                                      i0_cutoffs=(0.6,), workers=2, threads=1)
    assert done == [tmp_path / "run0045.h5"]
