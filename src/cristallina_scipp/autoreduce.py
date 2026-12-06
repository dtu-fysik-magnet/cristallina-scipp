"""A cache of our own: each run reduced once to what every series needs, written by a batch job, read by series.

`reduce_run` writes `<out>/runNNNN.h5`, one group per step, named after its files (`acq0001`, ...):

    acq0001/
        <window>      whole-detector sum (keV) over the pulses present in both detector and I0, one per energy
                      window; attrs `lower`, `upper` (keV, NaN for none). Stored sparse if under half its pixels
                      are nonzero, as a group of `index` (flat pixel index) and `value` (float32) with attr
                      `shape`, else as a float32 image without compression (noise doesn't compress)
        i0            I0 per pulse (keV), one row per I0 cutoff; attr `cutoffs` (keV)
        pulse_id      the pulses used
        pv_names      the step's PV channels a series reads, and
        pv_means      their means over the step
        attrs         detector and I0 names, package version, and the step's raw files with sizes and modification times

Any ROI is a crop of a stored sum, and Poisson variances follow from the sum (`to_photons`), so a series reads one
small file per run instead of every frame and PV file. Give the folder to `reduce_scan`, `Catalogue.series` or a
catalogue's `cache` key, before or instead of the butler's cache: `cache=[ours, "<pgroup>/work/cachedir"]`.

Reduce a run, e.g. as a SLURM job once it has finished; steps already written from the same files with the same
settings are skipped, so running it again on a run still being measured adds only the new steps. A rerun with
another window adds that window's sums to the steps and keeps the others; windows are told apart by their cutoffs,
not their names:

    python -m cristallina_scipp.autoreduce /sf/cristallina/data/<pgroup>/raw/run0045 <out> \\
        --window bragg=4.5 --window fluorescence=5.4:6.85 --i0-cutoffs 2 2.5

or every run of catalogue groups, into the catalogue's first `cache` folder that isn't the butler's; `--slurm`
prints a SLURM job array doing the same, one run per task, instead of running it. The windows are then the
catalogue's `[windows]`, the ones its series name:

    python -m cristallina_scipp.autoreduce --catalogue p2xxxx.toml --group rocking --group trx [--slurm]

`--workers 8` reduces 8 runs at once on the cores of one machine; from a notebook,
[`reduce_runs`][cristallina_scipp.autoreduce.reduce_runs] does the same.
"""

import argparse
import io
import json
import os
import shlex
import sys
import threading
import warnings
from pathlib import Path

import h5py
import numpy as np
from sfdata import SFScanInfo

from . import channels
from .cache import step_key
from .load import _frames, _open
from .series import _first_pv_step, _pv_means, _pv_names, _reading_pvs, _version

# ponytail: the March 2026 experiment's settings; a job takes the beamline's from its arguments.
WINDOWS = {"bragg": (7.0, None), "fluorescence": (5.5, 6.8)}  # keV, (lower, upper or None)
I0_CUTOFFS = (2.0, 2.5)  # keV: I0 is stored per pulse for each, since a sum can't be cut again


def reduce_step(data, windows=WINDOWS, detector=channels.JF, i0=channels.JF_I0, i0_cutoffs=I0_CUTOFFS, batch_size=20):
    """Whole-detector sums per window and I0 per pulse per cutoff for one step (`SFDataFiles` or `scan[i]`), over
    the same pulses. The frames are read once whatever the number of windows.

    Returns `{"sums": {window: image or None}, "i0": (cutoff, pulse) array, "pulse_id": array}`.
    """
    sub = data[(detector, i0)]
    sub.drop_missing(show_stats=False)
    det, mon = sub[detector], sub[i0]
    n = det.nvalid
    pulse_id = np.asarray(det.pids, dtype=np.int64)
    if n == 0:
        return {"sums": {w: None for w in windows}, "i0": np.empty((len(i0_cutoffs), 0)), "pulse_id": pulse_id}
    every, batch_size = (slice(None), slice(None)), min(batch_size, n)
    sums = {w: 0.0 for w in windows}
    for frames in _frames(det, n, *every, batch_size):
        for w, (lower, upper) in windows.items():
            keep = frames >= lower if upper is None else (frames >= lower) & (frames <= upper)
            sums[w] = sums[w] + np.sum(frames, axis=0, dtype=np.float64, where=keep)
    per_pulse = [np.stack([np.sum(f, axis=(1, 2), dtype=np.float64, where=f >= c) for c in i0_cutoffs])
                 for f in _frames(mon, n, *every, batch_size)]
    return {"sums": sums, "i0": np.concatenate(per_pulse, axis=1), "pulse_id": pulse_id}


def _sources(files):
    """The step's raw files on disk with size and modification time, as stored in a step's attrs (a missing file
    is left out, so the step is reduced again if it turns up)."""
    return json.dumps({Path(f).name: [os.stat(f).st_size, os.stat(f).st_mtime] for f in sorted(files)
                       if os.path.exists(f)})


def reduce_run(scan_json, out_dir, windows=WINDOWS, detector=channels.JF, i0=channels.JF_I0, i0_cutoffs=I0_CUTOFFS):
    """Reduce every step of a run not yet in `<out_dir>/<run>.h5` from the same files; returns that file's path.

    A step written before from the same files, detectors and I0 cutoffs keeps its sums: only windows whose cutoffs
    it lacks are added, reading its frames once more, and nothing is redone when it has them all. Windows are
    matched by their cutoffs, as series find them; a renamed window is not new. A step whose files or other
    settings changed is reduced again from scratch.
    """
    scan = SFScanInfo(str(scan_json))
    run = Path(scan_json).parents[1].name
    out = Path(out_dir) / f"{run}.h5"
    out.parent.mkdir(parents=True, exist_ok=True)
    settings = {"i0_cutoffs": json.dumps([float(c) for c in i0_cutoffs]), "detector": detector, "i0": i0}
    pvs = [pv for pv, _ in _reading_pvs(_pv_names(_first_pv_step(scan.files))).values()]
    with h5py.File(out, "a") as h5:
        for i, files in enumerate(scan.files):
            name, sources = step_key(files)[2], _sources(files)
            old = h5.get(name)
            if old is not None and _same(old.attrs, {**settings, "sources": sources}):
                stored = _stored_windows(old)
                missing = {w: c for w, c in windows.items() if _cutoffs(c) not in stored.values()}
                if not missing or old["i0"].shape[-1] == 0:  # all there, or no pulse to sum
                    continue
                with _open(scan, i, (detector, i0)) as data:
                    result = reduce_step(data, missing, detector, i0, i0_cutoffs)
                _store_windows(old, result["sums"], missing)
                old.attrs.update(windows=json.dumps(_stored_windows(old)), version=_version())
                h5.flush()
                continue
            with _open(scan, i, (detector, i0)) as data:
                result = reduce_step(data, windows, detector, i0, i0_cutoffs)
            means = _pv_means(files, pvs)
            if old is not None:
                del h5[name]
            group = h5.create_group(name)
            _store_windows(group, result["sums"], windows)
            group["i0"], group["pulse_id"] = result["i0"], result["pulse_id"]
            group["i0"].attrs["cutoffs"] = list(i0_cutoffs)
            group["pv_names"], group["pv_means"] = list(means), list(means.values())
            group.attrs.update(settings, windows=json.dumps(_stored_windows(group)), sources=sources,
                               version=_version())
            h5.flush()  # a reader sees each step as soon as it is written
    return out


def _same(attrs, settings):
    """Whether a step was written with these settings; I0 cutoffs compared as numbers, so 2 and 2.0 agree."""
    if "i0_cutoffs" not in attrs:
        return False
    stored = json.dumps([float(c) for c in json.loads(attrs["i0_cutoffs"])])
    return all((stored if k == "i0_cutoffs" else attrs.get(k)) == v for k, v in settings.items())


def _cutoffs(window):
    lower, upper = window
    return [float(lower), None if upper is None else float(upper)]


def _stored_windows(group):
    """`{dataset name: [lower, upper or None]}` of the window sums a step holds."""
    return {name: _cutoffs((d.attrs["lower"], None if np.isnan(d.attrs["upper"]) else d.attrs["upper"]))
            for name, d in group.items() if "lower" in d.attrs}


def _store_windows(group, sums, windows):
    """Each window's sum in `group`, under its name, or `name lower-upper` if a sum with other cutoffs has it."""
    for w, image in sums.items():
        if image is None:
            continue
        lower, upper = windows[w]
        name = w if w not in group else f"{w} {lower}-{'' if upper is None else upper}"
        d = _store(group, name, image)
        d.attrs.update(lower=lower, upper=np.nan if upper is None else upper)


def reduce_runs(runs, out_dir, windows=WINDOWS, detector=channels.JF, i0=channels.JF_I0, i0_cutoffs=I0_CUTOFFS,
                workers=None, threads=2):
    """[`reduce_run`][cristallina_scipp.autoreduce.reduce_run] on many raw run folders at once, from a notebook.

    Each run goes to one of `workers` processes (default: the cores this process may use, over `threads`), each
    with `threads` numba and OpenMP threads, so they don't all share one core. The workers run the same Python and
    `cristallina_scipp` as the caller. A run that fails (e.g. one still being written) is reported with a
    warning; the others go on. Returns the files written, in the order the runs finished.
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from tqdm.auto import tqdm

    workers = workers or max(1, len(os.sched_getaffinity(0)) // threads)
    limits = {"NUMBA_NUM_THREADS": str(threads), "OMP_NUM_THREADS": str(threads)}
    saved = {k: os.environ.get(k) for k in limits}
    os.environ.update(limits)  # read by each worker as it starts: spawned, so numba is imported afresh there
    done = []
    try:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = {pool.submit(reduce_run, Path(run) / "meta" / "scan.json", out_dir, windows, detector, i0,
                                i0_cutoffs): run for run in runs}
            for job in tqdm(as_completed(jobs), total=len(jobs), desc="runs"):
                try:
                    done.append(job.result())
                except Exception as err:  # noqa: BLE001 -- one bad run doesn't stop the rest
                    warnings.warn(f"{jobs[job]}: {type(err).__name__}: {err}", stacklevel=2)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k)
            else:
                os.environ[k] = v
    return done


class ReducedCache:
    """The folder `reduce_run` writes, read by [`reduce_scan`][cristallina_scipp.reduce_scan] and
    [`run_readings`][cristallina_scipp.series.run_readings] as `cache`.

    Each run's file is read whole into memory the first time a step of it is asked for, and again only after the
    file changed; an image is decoded only when asked for. Its steps are trusted to match their raw files, which `reduce_run` checked when it wrote them.
    """

    def __init__(self, folder):
        self.path = Path(folder)
        self._runs, self._lock = {}, threading.Lock()  # run -> (mtime, {acq: step})

    def __repr__(self):
        return f"ReducedCache({str(self.path)!r})"

    def _step(self, files):
        if (key := step_key(files)) is None:
            return None
        _, run, acq = key
        path = self.path / f"{run}.h5"
        with self._lock:  # threads ask for steps of the same run at once: read it once
            try:
                mtime = path.stat().st_mtime
            except FileNotFoundError:
                return None
            if self._runs.get(run, (None,))[0] != mtime:
                self._runs[run] = (mtime, _read_run(path))
            return self._runs[run][1].get(acq)

    def step(self, files, detector, cutoff, upper_cutoff, i0=None, i0_cutoff=None, region=(slice(None), slice(None))):
        """`(image[region], i0_sum, n_pulses)` of one step, or None if the folder doesn't hold it with these settings."""
        s = self._step(files)
        if s is None or s["detector"] != detector or s["i0"] != i0:
            return None
        stored = s["sums"].get((cutoff, upper_cutoff))
        rows = [r for c, r in zip(s["i0_cutoffs"], s["i0_sums"]) if c == i0_cutoff]
        if stored is None or not rows:
            return None
        if isinstance(stored, h5py.Dataset):
            return stored[region].astype(np.float64), float(rows[0].sum()), len(s["pulse_id"])
        image = np.zeros(stored.attrs["shape"])
        image.flat[stored["index"][()]] = stored["value"][()]
        return image[region], float(rows[0].sum()), len(s["pulse_id"])

    def pv_means(self, files):
        """`{pv: mean}` of one step's readings, or None if the folder doesn't hold the step."""
        s = self._step(files)
        return None if s is None else s["pv_means"]

    def holds(self, files):
        """What the folder holds for one step, for the warning when nothing matched."""
        s = self._step(files)
        if s is None:
            return []
        return [f"{s['detector']} above {lo} keV" + ("" if hi is None else f" and below {hi} keV")
                for lo, hi in s["sums"]] + [f"{s['i0']} I0 above {c} keV" for c in s["i0_cutoffs"]]


def _store(group, name, image):
    """An image as `group[name]`: sparse if that is smaller, since gzip decodes zeros pixel by pixel; else dense."""
    nonzero = np.flatnonzero(image)
    if 2 * nonzero.size >= image.size:  # 8 bytes per sparse pixel against 4 per dense one
        return group.create_dataset(name, data=image.astype(np.float32))
    d = group.create_group(name)
    d.create_dataset("index", data=nonzero.astype(np.int32), compression="gzip", shuffle=True)
    d.create_dataset("value", data=image.flat[nonzero].astype(np.float32), compression="gzip", shuffle=True)
    d.attrs["shape"] = image.shape
    return d


def _read_run(path):
    """Every step of a run file, read whole into memory first: one network transfer instead of one per dataset. The
    images stay h5py groups of the in-memory file, decoded when a step is asked for."""
    def window(d):
        upper = float(d.attrs["upper"])
        return float(d.attrs["lower"]), None if np.isnan(upper) else upper

    h5 = h5py.File(io.BytesIO(path.read_bytes()), "r")  # closed when the run is reloaded and this is collected
    return {acq: {"detector": g.attrs["detector"], "i0": g.attrs["i0"], "pulse_id": g["pulse_id"][()],
                  "sums": {window(d): d for d in g.values() if "lower" in d.attrs},
                  "i0_cutoffs": [float(c) for c in g["i0"].attrs["cutoffs"]], "i0_sums": g["i0"][()],
                  "pv_means": dict(zip(g["pv_names"].asstr()[()], g["pv_means"][()].tolist()))}
            for acq, g in h5.items()}


def _window(text):
    name, _, bounds = text.partition("=")
    lower, _, upper = bounds.partition(":")
    return name, (float(lower), float(upper) if upper else None)


def _catalogue_runs(path, groups):
    """The raw run folders of catalogue groups, the catalogue's own cache folder to reduce them into, and its
    `[windows]`."""
    from .catalogue import Catalogue

    cat = Catalogue.load(path)
    caches = [] if cat.cache is None else cat.cache if isinstance(cat.cache, list) else [cat.cache]
    out = next((Path(c) for c in caches if not (Path(c) / "cristallina").is_dir()), None)
    if out is None:
        raise SystemExit(f"{path}: no `cache` folder of our own to reduce into (only the butler's, or none)")
    runs = sorted({run for g in groups for run in cat.runs(g)})
    return [cat.scan_path(run).parents[1] for run in runs], out, cat.windows


def slurm_job(runs, out, options):
    """A SLURM job array reducing one of `runs` (raw run folders) per task into `out`, with `options` (CLI flags)."""
    # ponytail: no partition, time or account; add them with the beamline's settings
    command = f'{shlex.quote(sys.executable)} -m cristallina_scipp.autoreduce "$RUN" {shlex.join([str(out), *options])}'
    here = shlex.quote(str(Path(__file__).resolve().parents[1]))  # this cristallina_scipp, even from ~/.local
    return "\n".join([
        "#!/bin/bash",
        "#SBATCH --job-name=autoreduce",
        f"#SBATCH --array=0-{len(runs) - 1}",
        "#SBATCH --cpus-per-task=4",
        "#SBATCH --output=autoreduce_%A_%a.log",
        "export NUMBA_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK",
        f"export PYTHONPATH={here}${{PYTHONPATH:+:$PYTHONPATH}}",
        f"RUNS=({' '.join(shlex.quote(str(r)) for r in runs)})",
        "RUN=${RUNS[$SLURM_ARRAY_TASK_ID]}",
        command,
        "",
    ])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, nargs="?", help="raw run folder, e.g. .../raw/run0467")
    parser.add_argument("out", type=Path, nargs="?", help="folder for <run>.h5")
    parser.add_argument("--catalogue", type=Path, help="reduce the runs of its --group(s) into its cache folder")
    parser.add_argument("--group", action="append", default=[], help="catalogue group (repeat for several)")
    parser.add_argument("--slurm", action="store_true", help="print a SLURM job array instead of reducing")
    parser.add_argument("--window", type=_window, action="append", metavar="NAME=LOWER[:UPPER]",
                        help="energy window in keV, e.g. bragg=4.5 or fluorescence=5.4:6.85 (repeat for several; "
                             "default: the catalogue's [windows], or bragg=7 fluorescence=5.5:6.8)")
    parser.add_argument("--i0-cutoffs", type=float, nargs="+", default=I0_CUTOFFS, metavar="KEV")
    parser.add_argument("--workers", type=int, default=1, help="runs reduced at once, in separate processes")
    args = parser.parse_args(argv)
    windows = dict(args.window) if args.window else WINDOWS
    if args.catalogue:
        if args.run or not args.group:
            parser.error("--catalogue takes --group(s) and no run or out folder")
        runs, out, named = _catalogue_runs(args.catalogue, args.group)
        windows = dict(args.window) if args.window else named or WINDOWS
    elif args.run and args.out:
        runs, out = [args.run], args.out
    else:
        parser.error("give a run and an out folder, or --catalogue and --group")
    if args.slurm:
        options = [f for w, (lo, hi) in windows.items() for f in ("--window", f"{w}={lo}" + (f":{hi}" if hi else ""))]
        print(slurm_job(runs, out, [*options, "--i0-cutoffs", *map(str, args.i0_cutoffs)]), end="")
        return
    if args.workers > 1:
        print(*reduce_runs(runs, out, windows, i0_cutoffs=args.i0_cutoffs, workers=args.workers), sep="\n")
        return
    for run in runs:
        print(reduce_run(run / "meta" / "scan.json", out, windows, i0_cutoffs=args.i0_cutoffs))


if __name__ == "__main__":
    main()
