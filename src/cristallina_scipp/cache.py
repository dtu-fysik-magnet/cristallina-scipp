"""Step sums already computed by the beamline's automatic processing, read instead of the raw frames.

At Cristallina, minibutler runs `cristallina.analysis.calculate_JF_stacks` on every new run, and joblib caches its
per-step results under `<pgroup>/work/cachedir`:

    cachedir/cristallina/analysis/perform_image_stack_sum/<hash>/{metadata.json, output.pkl}
        one step's whole-detector sum, after per-pulse energy cutoffs
    cachedir/cristallina/analysis/perform_image_roi_crop/<hash>/{metadata.json, output.pkl}
        one step's I0 detector images, one per pulse, below `lower_cutoff` set to 0

`ButlerCache` only reads these files; it never writes or deletes anything there (joblib's own machinery would clear
the cache when it sees a different version of the function, so it is not used). `metadata.json` records each call's
arguments, which identify the step (its files) and the cutoffs.

A cached step stands in for the raw files only when it matches exactly: the same detector and energy window, no ROI
or pulse subset, and I0 crops cut at or below the I0 cutoff asked for. Two differences from a raw read remain:

- The cache sums every pulse, whatever `max_pulses` asks for.
- `calculate_JF_stacks` drops missing pulses in the detector and in I0 separately, so in a step where one of them
  missed a pulse the other recorded, the two sums are over slightly different pulses. `reduce_scan` reads raw files
  over the same pulses in both.
"""

import ast
import json
import pickle
import re
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

_STEP = re.compile(r"(p\d{5})/(?:raw/)?(run\d{4})/data/(acq\d{4})\.")  # either mount: /sf/.../pXXXXX/raw/runNNNN or
# /gpfs/.../cristallina/pXXXXX/runNNNN


def step_key(files):
    """`(pgroup, run, acq)` of a step's files, or None if their paths don't show it."""
    for f in files:
        if m := _STEP.search(str(f)):
            return m.groups()
    return None


def _value(text):
    """A joblib metadata argument (its repr) as a Python value; `inf` and other non-literals as strings."""
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return {"inf": np.inf}.get(text, text)


def _arguments(entry):
    """An entry's call arguments from its `metadata.json`, or None if it has none (yet)."""
    try:
        meta = json.loads((entry / "metadata.json").read_text())
    except (FileNotFoundError, NotADirectoryError, json.JSONDecodeError):
        return None
    return {k: _value(v) for k, v in meta["input_args"].items()}


class ButlerCache:
    """The joblib cache of `cristallina.analysis` under `cachedir`, e.g. `/sf/cristallina/data/<pgroup>/work/cachedir`.

    Give it to [`reduce_scan`][cristallina_scipp.reduce_scan] as `cache`. Its index of the cache is updated with new
    entries once per `reduce_scan` that reaches it (a cache in front holding every step leaves it alone), so steps
    the butler has finished since are used.
    """

    def __init__(self, cachedir):
        import joblib  # installed with cristallina; only needed here

        self._load = joblib.load
        self.path = Path(cachedir) / "cristallina" / "analysis"
        self._seen = set()
        self._sums = {}  # (step, detector, lower, upper) -> output.pkl
        self._crops = {}  # (step, detector) -> [(lower, output.pkl)]
        self._fresh, self._lock = False, threading.Lock()

    def __repr__(self):
        return f"ButlerCache({str(self.path.parents[1])!r})"

    def expire(self):
        """Index new entries before the next lookup."""
        self._fresh = False

    def _ensure_fresh(self):
        with self._lock:  # reduce_scan looks steps up on several threads
            if not self._fresh:
                self.refresh()
                self._fresh = True

    def refresh(self, threads=32):
        """Index entries added since the last call.

        Each entry's `metadata.json` is a separate small file, and over a network filesystem each read waits on a
        round trip, so `threads` read them side by side: a beamtime's cache holds 100,000 of them.
        """
        for func in ("perform_image_stack_sum", "perform_image_roi_crop"):
            folder = self.path / func
            new = [e for e in (folder.iterdir() if folder.is_dir() else ()) if e not in self._seen]
            with ThreadPoolExecutor(threads) as pool:
                for entry, args in zip(new, pool.map(_arguments, new)):
                    if args is not None:  # joblib writes metadata.json after output.pkl: without it, not yet done
                        self._seen.add(entry)
                        self._add(func, entry, args)

    def _add(self, func, entry, args):
        if (key := step_key(args.get("filesets") or ())) is None or args.get("preview"):
            return
        if any(args.get(k) is not None for k in ("roi", "pid_subset", "alignment_channels")):
            return
        if func == "perform_image_stack_sum":
            window = (args.get("lower_cutoff_threshold"), args.get("upper_cutoff_threshold"))
            self._sums.setdefault((key, args.get("channel"), *window), []).append(entry / "output.pkl")
        elif args.get("upper_cutoff", np.inf) == np.inf:
            crop = (args.get("lower_cutoff"), entry / "output.pkl")
            self._crops.setdefault((key, args.get("channel")), []).append(crop)

    def holds(self, files):
        """What the cache holds for one step, e.g. `["JF16T03V02 above 7.0 keV", "JF20T01V01 I0 crops above 2 keV"]`."""
        self._ensure_fresh()
        key = step_key(files)
        sums = [f"{d} above {lo} keV" + (f" and below {hi} keV" if hi is not None else "")
                for k, d, lo, hi in self._sums if k == key]  # what metadata.json lists, even if output.pkl is gone
        crops = [f"{d} I0 crops above {lo} keV" for (k, d), found in self._crops.items() if k == key for lo, _ in found]
        return sums + crops

    def step(self, files, detector, cutoff, upper_cutoff, i0=None, i0_cutoff=None, region=(slice(None), slice(None))):
        """`(image[region], i0_sum, n_pulses)` of one step from the cache, or None if the cache doesn't hold it.

        `image` is the whole detector and `n_pulses` the number of I0 pulses. Only an image `i0` is cached, and the
        number of pulses comes from it, so without one the step is read from the raw files.
        """
        self._ensure_fresh()
        key = step_key(files)
        crops = [path for lower, path in self._crops.get((key, i0), ())
                 if lower is None or (i0_cutoff is not None and lower <= i0_cutoff)]
        if not crops or (image := self._first(self._sums.get((key, detector, cutoff, upper_cutoff), ()))) is None:
            return None
        if (images := self._first(crops)) is None:
            return None
        kept = None if i0_cutoff is None else images >= i0_cutoff  # cut inside the sum: no copy of ~200 MB of crops
        return image[region].astype(np.float64), float(np.sum(images, dtype=np.float64, where=kept)), len(images)

    def _first(self, paths):
        """The first of `paths` that loads; None if none does (joblib removed it, or it is still being written)."""
        for path in paths:
            try:
                return np.asarray(self._load(path))
            except (FileNotFoundError, EOFError, zlib.error, pickle.UnpicklingError):  # gone, or half written
                continue
        return None
