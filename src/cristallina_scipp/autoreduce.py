"""Sketch: per-step reduction for an automatic-processing service (minibutler, apocalypse).

Each step of a run becomes one group of `<out>/runNNNN.h5`, holding what every later analysis needs and nothing it can
recompute cheaply:

    step0007/
        <window>      whole-detector sum (keV, float32) over the pulses present in both detector and I0,
                      one per energy window, e.g. "bragg" (7.0 keV up) and "fluorescence" (5.5-6.8 keV)
        i0            I0 per pulse (keV): the I0 detector summed above `i0_cutoff`
        pulse_id      the pulses used
        attrs         windows, i0_cutoff, detector names, package version, and the step's raw files with their
                      sizes and modification times, so a reader can tell a stale entry from a current one

Any ROI is then a crop of a stored sum, and Poisson variances follow from the sum (`to_photons`), so a series reads
one image per step instead of every frame. The frames are read once per step whatever the number of windows.

    python -m cristallina_scipp.autoreduce /sf/cristallina/data/<pgroup>/raw/run0467 <out_dir>

Steps already written from the same files are skipped, so rerunning on a run still being measured adds only new steps.
"""

import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np
from sfdata import SFScanInfo

from . import channels
from .load import _frames, _open
from .series import _version

# ponytail: the March 2026 experiment's settings; a job would take the beamline's from its arguments.
WINDOWS = {"bragg": (7.0, None), "fluorescence": (5.5, 6.8)}  # keV, (lower, upper or None)
I0_CUTOFF = 2.5  # keV


def reduce_step(data, windows=WINDOWS, detector=channels.JF, i0=channels.JF_I0, i0_cutoff=I0_CUTOFF, batch_size=20):
    """Whole-detector sums per window and I0 per pulse for one step (`SFDataFiles` or `scan[i]`), over the same pulses.

    Returns `{"sums": {window: image}, "i0": per-pulse array, "pulse_id": array}`; sums are None if no pulse is in both.
    """
    sub = data[(detector, i0)]
    sub.drop_missing(show_stats=False)
    det, mon = sub[detector], sub[i0]
    n = det.nvalid
    pulse_id = np.asarray(det.pids, dtype=np.int64)
    if n == 0:
        return {"sums": {w: None for w in windows}, "i0": np.empty(0), "pulse_id": pulse_id}
    every = slice(None), slice(None)
    sums = {w: 0.0 for w in windows}
    batch_size = min(batch_size, n)
    for frames in _frames(det, n, *every, batch_size):
        for w, (lower, upper) in windows.items():
            keep = frames >= lower if upper is None else (frames >= lower) & (frames <= upper)
            sums[w] = sums[w] + np.where(keep, frames, 0).sum(axis=0, dtype=np.float64)
    i0_per_pulse = np.concatenate([np.where(f < i0_cutoff, 0, f).sum(axis=(1, 2), dtype=np.float64)
                                   for f in _frames(mon, n, *every, batch_size)])
    return {"sums": sums, "i0": i0_per_pulse, "pulse_id": pulse_id}


def _sources(files):
    """The step's raw files with size and modification time, as stored in a step's attrs."""
    return json.dumps({Path(f).name: [os.stat(f).st_size, os.stat(f).st_mtime] for f in sorted(files)})


def reduce_run(scan_json, out_dir, windows=WINDOWS, detector=channels.JF, i0=channels.JF_I0, i0_cutoff=I0_CUTOFF):
    """Reduce every step of a run not yet in `<out_dir>/<run>.h5` from the same files; returns that file's path."""
    scan = SFScanInfo(str(scan_json))
    run = Path(scan_json).parents[1].name
    out = Path(out_dir) / f"{run}.h5"
    out.parent.mkdir(parents=True, exist_ok=True)
    settings = {"windows": json.dumps(windows), "i0_cutoff": i0_cutoff, "detector": detector, "i0": i0}
    with h5py.File(out, "a") as h5:
        for i, files in enumerate(scan.files):
            name, sources = f"step{i:04}", _sources(files)
            old = h5.get(name)
            if old is not None and all(old.attrs[k] == v for k, v in {**settings, "sources": sources}.items()):
                continue
            with _open(scan, i, (detector, i0)) as data:
                result = reduce_step(data, windows, detector, i0, i0_cutoff)
            if old is not None:
                del h5[name]
            group = h5.create_group(name)
            for w, image in result["sums"].items():
                if image is not None:
                    group.create_dataset(w, data=image.astype(np.float32), chunks=image.shape, compression="gzip",
                                         shuffle=True)
            group["i0"], group["pulse_id"] = result["i0"], result["pulse_id"]
            group.attrs.update(settings, sources=sources, readback=scan.readbacks[i], version=_version())
            h5.flush()  # a reader sees each step as soon as it is written
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="raw run folder, e.g. .../raw/run0467")
    parser.add_argument("out", type=Path, help="folder for <run>.h5")
    args = parser.parse_args()
    print(reduce_run(args.run / "meta" / "scan.json", args.out))


if __name__ == "__main__":
    main()
