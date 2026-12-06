"""Run series: one point per run, against energy, field, field angle or transmission.

Most physics runs are short rocking curves at one energy, field and
temperature. [`run_series`][cristallina_scipp.series.run_series] reduces each
run to its normalised ROI curve and measures it three ways (a peak fit, a
background-subtracted integral and moments) so that methods can be compared
on the same data. The runs' metadata become coordinates along `run`:

```python
cat = Catalogue.load("experiment.toml")
series = cat.series("energy 0T", cutoff=7.0, i0_cutoff=2.5, photon_energy=7.511)
pp.plot(series["summary"]["integral"], coords=["photon_energy"])
```
"""

import io
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
import warnings
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import h5py
import numpy as np
import scipp as sc
from tqdm.auto import tqdm

from . import channels
from .load import NoBeam, reduce_scan
from .peaks import fit_peaks, integrate, moments


_KELVIN = re.compile(re.escape(channels.LAKESHORE) + r"(\w+)_KELVIN")


STATISTICS = ("mean", "std", "min", "max")  # of each reading over a run's steps, in series["readings"]
FIELD_ANGLES = ("field_angle", "field_tilt", "field_along_zero")  # added by add_field_angles
RESERVED = {"run", "photon_energy", "mono_energy", "field", "transmission_fe", "transmission_exp", "transmission",
            "roi", "roi_bottom", "roi_top", "roi_left", "roi_right", "scan"}  # a series' own coordinates; FIELD_ANGLES
# only where samples give field_angle_zero, which add_field_angles checks


def reserved(name) -> bool:
    """Whether a label called `name` would clash with a coordinate a series makes itself."""
    return name in RESERVED or name.startswith("temperature_")


def run_readings(scan, temperatures=None, steps=None, cache=None) -> dict[str, sc.Variable]:
    """Energy, field, transmission and temperatures at each step of a run, along `step`.

    A channel missing from the files gives NaN, with a warning. Every
    LakeShore channel the files hold (`channels.LAKESHORE` +
    `<channel>_KELVIN`) is read, because which thermometer is wired to which
    channel changes between beamtimes. `temperatures` names the ones that
    matter for this experiment, e.g. `{"sample": "8", "mixing_chamber": "A"}`;
    a value with a ":" is a full PV name, for a thermometer elsewhere.

    Args:
        scan: The run's `SFScanInfo`.
        temperatures: Names for thermometers, `{name: channel or PV}`.
        steps: Step indices to read (negative counts from the end); all by default.
        cache: As for [`reduce_scan`][cristallina_scipp.reduce_scan]; steps a cache holds the readings of
            (an [`autoreduce.ReducedCache`][cristallina_scipp.autoreduce.ReducedCache]) are not read from the files.

    Returns:
        Variables along `step`: `photon_energy` (undulator, keV), `mono_energy`
            (eV), `field`, the magnet's B as a `vector3` (T) in its own x, y, z
            frame (`sc.norm` gives |B|, `sc.dot` the field along a direction), the front-end and experiment attenuator transmissions
            `transmission_fe` and `transmission_exp` (`channels.ATTENUATORS`)
            and their product `transmission` (compare with the run table's
            "Transm FE" × "Transm EXP"), and for each thermometer
            `temperature_<name>` (K), where `<name>` is the LakeShore channel
            (`temperature_A`) unless `temperatures` names it, plus
            `temperature_setpoint` (K) when recorded.
    """
    from .load import _caches

    caches = [c for c in _caches(cache) if hasattr(c, "pv_means")]
    indices = range(len(scan)) if steps is None else sorted({i % len(scan) for i in steps})

    def cached(i):
        return next((m for c in caches if (m := c.pv_means(scan.files[i])) is not None), None)

    pvs = _reading_pvs(set(cached(indices[0]) or ()) or _pv_names(_first_pv_step(scan.files[i] for i in indices)),
                       temperatures)
    wanted = [pv for pv, _ in pvs.values()]

    def means(i):  # from a cache holding every reading asked for, else from the step's files
        m = cached(i)
        return m if m is not None and all(pv in m for pv in wanted) else _pv_means(scan.files[i], wanted)

    with ThreadPoolExecutor(16) as pool:  # each step's files wait on the network; see _open_h5
        steps_means = list(pool.map(means, indices))
    if lost := [i for i, m in zip(indices, steps_means) if not m]:
        warnings.warn(f"{getattr(scan, 'fname', 'scan')} steps {lost}: no PV file on disk; their readings are NaN",
                      stacklevel=2)
    first = next((n for n, m in enumerate(steps_means) if m), 0)
    values = [[_mean(means, pv, warn=n == first) for pv, _ in pvs.values()] for n, means in enumerate(steps_means)]
    out = {name: sc.array(dims=["step"], values=row, unit=unit)
           for (name, (_, unit)), row in zip(pvs.items(), np.transpose(values))}
    b = [out.pop(f"field_{axis}") for axis in "xyz"]
    out["field"] = sc.vectors(dims=["step"], values=np.stack([v.values for v in b], axis=-1), unit="T")
    out["transmission"] = out["transmission_fe"] * out["transmission_exp"]
    order = ["photon_energy", "mono_energy", "field", "transmission_fe", "transmission_exp", "transmission"]
    return {name: out[name] for name in dict.fromkeys([*order, *out])}


def _reading_pvs(names, temperatures=None):
    """`{reading: (pv, unit)}` that `run_readings` reads, given the channels `names` in a step's files."""
    pvs = {"photon_energy": (channels.FEL_PHOTON_ENERGY, "keV"), "mono_energy": (channels.MONO_ENERGY, "eV"),
           **{f"field_{axis}": (name, "T") for axis, name in zip("xyz", channels.MAGNET)},
           **{f"transmission_{k}": (name, "dimensionless") for k, name in zip(("fe", "exp"), channels.ATTENUATORS)}}
    found = {m[1]: name for name in names if (m := _KELVIN.fullmatch(name))}
    for label, spec in (temperatures or {}).items():
        pv = spec if ":" in spec else f"{channels.LAKESHORE}{spec}_KELVIN"
        found = {k: v for k, v in found.items() if v != pv} | {label: pv}
    if channels.LAKESHORE_SETPOINT in names:
        found["setpoint"] = channels.LAKESHORE_SETPOINT
    return pvs | {f"temperature_{label}": (pv, "K") for label, pv in found.items()}


def _pv_files(files):
    """A step's files but the Jungfrau ones (".JF" in the name, as sfdata tells them apart), those sfdata ignores, and
    those missing from disk (a lost PVDATA file: the step's readings are then NaN)."""
    return [f for f in files if ".JF" not in f and "PVCHANNELS" not in f and os.path.exists(f)]


_IN_MEMORY = 32e6  # bytes: PV files up to this size are copied into memory before h5py opens them


def _open_h5(fn):
    """`h5py.File(fn)`, from a copy in memory if the file is small.

    h5py holds one lock for every HDF5 call, network reads included, so threads opening files directly wait on each
    other; reading the bytes with plain Python runs in parallel, and h5py then parses them in memory.
    """
    if os.path.getsize(fn) <= _IN_MEMORY:
        return h5py.File(io.BytesIO(Path(fn).read_bytes()), "r")
    return h5py.File(fn, "r")


def _first_pv_step(steps_files):
    """The files of the first step with a PV file on disk (none: an empty list)."""
    return next((files for files in steps_files if _pv_files(files)), [])


def _pv_names(files):
    """Every channel in a step's non-detector files."""
    names = set()
    for fn in _pv_files(files):
        with _open_h5(fn) as h5:
            names.update(h5.get("data", h5))
    return names


def _pv_means(files, names):
    """`{name: mean}` of the channels found in a step's non-detector files, read with h5py directly: sfdata would set
    up every one of their hundreds of channels, which over the network takes far longer than reading a few."""
    out = {}
    for fn in _pv_files(files):
        with _open_h5(fn) as h5:
            root = h5.get("data", h5)
            out |= {n: float(np.mean(root[n]["data"][()])) for n in names if n in root}
    return out


def _mean(means, name, warn=True):
    try:
        return means[name]
    except KeyError:
        if warn:
            warnings.warn(f"{name} not in the run's files; using NaN", stacklevel=4)
        return np.nan


def run_metadata(scan, temperatures=None, steps=None) -> dict[str, sc.Variable]:
    """The [`run_readings`][cristallina_scipp.series.run_readings] of a run, averaged over its steps."""
    return {name: v.mean() for name, v in run_readings(scan, temperatures, steps).items()}


def scan_state(path) -> str:
    """Whether a run's `meta/scan.json` can be analysed yet.

    Returns:
        `"ok"`; `"not in raw"` when there is no such file; or `"still being written"`
            when it is not yet valid JSON (on Ra, `scan.json` is written in full only
            when the scan ends).
    """
    path = Path(path)
    if not path.exists():
        return "not in raw"
    try:
        info = json.loads(path.read_text())
        info["scan_files"], info["scan_parameters"]  # noqa: B018 -- present in every finished scan.json
    except (json.JSONDecodeError, KeyError, TypeError):
        return "still being written"
    return "ok"


def run_overview(raw, runs=None, temperatures=None):
    """One row per run in a raw-data folder: what was scanned, and at which energy, field, transmission and temperature.

    Reads each `run*/meta/scan.json` and the PVs of the first and last steps
    ([`run_metadata`][cristallina_scipp.series.run_metadata], their mean),
    which keeps it quick for hundreds of runs. A run without a
    `scan.json` yet, one whose `scan.json` is still being written (see
    [`scan_state`][cristallina_scipp.series.scan_state]), or one with unreadable
    files is listed with its `status` instead of being skipped, so gaps are visible.

    Args:
        raw: Folder that holds the `runNNNN` directories.
        runs: Run numbers to include; all by default.
        temperatures: Names for thermometers, as for `run_metadata`.

    Returns:
        A `pandas.DataFrame` indexed by run, with columns `status`, `scanned`
            (adjustable name), `unit`, `start`, `stop`, `steps`, and the
            `run_metadata` values in their units (`photon_energy` keV,
            `mono_energy` eV, `transmission*`, `temperature_*` K), with the field
            as columns `field_x`, `field_y`, `field_z` and its magnitude `field_norm` (T).
    """
    import pandas as pd
    from sfdata import SFScanInfo

    rows = {}
    for run_dir in sorted(Path(raw).glob("run[0-9][0-9][0-9][0-9]")):
        run = int(run_dir.name[3:])
        if runs is not None and run not in runs:
            continue
        path = run_dir / "meta" / "scan.json"
        state = scan_state(path)
        if state != "ok":
            rows[run] = {"status": "no scan.json" if state == "not in raw" else state}
            continue
        info = json.loads(path.read_text())
        readbacks = [r[0] for r in info.get("scan_readbacks", []) if r]
        row = {"status": "ok", "scanned": ", ".join(info["scan_parameters"]["name"]),
               "unit": ", ".join(info["scan_parameters"]["units"]),
               "start": readbacks[0] if readbacks else np.nan, "stop": readbacks[-1] if readbacks else np.nan,
               "steps": len(info.get("scan_files", []))}
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                meta = run_metadata(SFScanInfo(str(path)), temperatures, steps=(0, -1))
            b = meta.pop("field").value
            row |= {k: v.value for k, v in meta.items()} | dict(zip(("field_x", "field_y", "field_z"), b))
            row["field_norm"] = float(np.linalg.norm(b))
            if caught:
                row["status"] = "missing PVs"
        except Exception as err:  # noqa: BLE001 -- an overview lists broken runs, it does not stop at them
            row["status"] = f"unreadable: {type(err).__name__}"
        rows[run] = row
    table = pd.DataFrame.from_dict(rows, orient="index").rename_axis("run")
    if "steps" in table:
        table["steps"] = table["steps"].astype("Int64")
    return table


PEAK_SIGNIFICANCE = 3.0  # fitted height over its error, below which a run has no peak


PEAK_MEASURES = ("center", "fwhm", "height", "area")


def _peak_names(n_peaks):
    """Summary names of the fitted peaks' measures: `center`, ... for one peak, `center_p0`, ... for several."""
    return [(i, k, k if n_peaks == 1 else f"{k}_p{i}") for i in range(n_peaks) for k in PEAK_MEASURES]


def _peak(curve, shape, run, n_peaks=1):
    """The fitted peaks (`p0`, `p1`, ... from left to right along the readback), each NaN, with a warning naming
    the reason, when it is not a peak in the scan.

    `fit_peaks` always returns a fit (it seeds from the highest point when no
    peak passes its prominence threshold), so on noise it latches onto one
    point: a width below the scan step and a height within its error. Those,
    and a centre on the scan's edge, are rejected.
    """
    x = curve.coords["readback"].values
    step = np.nanmedian(np.abs(np.diff(x)))
    xu, yu = curve.coords["readback"].unit, curve.unit
    nan = lambda unit: sc.scalar(np.nan, variance=np.nan, unit=unit)  # noqa: E731
    none = sc.DataGroup({"center": nan(xu), "fwhm": nan(xu), "height": nan(yu),
                         "area": nan(None if xu is None or yu is None else xu * yu)})
    try:
        fit = fit_peaks(curve, n=n_peaks, shape=shape, coord="readback")
    except ValueError:
        found = "no peak found" if n_peaks == 1 else f"fewer than {n_peaks} peaks found"
        warnings.warn(f"run {run}: {found}; fit values are NaN", stacklevel=3)
        return [none] * n_peaks
    peaks = sorted((fit[f"p{i}"] for i in range(n_peaks)), key=lambda p: p["center"].value)
    out = []
    for i, peak in enumerate(peaks):
        c, w, h = peak["center"], peak["fwhm"], peak["height"]
        if not np.nanmin(x) < c.value < np.nanmax(x):
            problem = "the fitted centre is on the edge of the scan"
        elif not w.value >= step:
            problem = f"the fitted width {w.value:.3g} is below the scan step {step:.3g}"
        elif not h.value > PEAK_SIGNIFICANCE * np.sqrt(h.variance):
            problem = f"the fitted height is not {PEAK_SIGNIFICANCE:g} times its error"
        else:
            out.append(peak)
            continue
        which = "" if n_peaks == 1 else f"peak p{i}: "
        warnings.warn(f"run {run}: {which}{problem}; fit values are NaN", stacklevel=3)
        out.append(none)
    return out


def run_series(scans, detector, i0=None, roi=None, *, labels=None, n_edge=3, shape="lorentzian", n_peaks=1,
               exclude_steps=None, temperatures=None, background=None, bg_height=10, bg_gap=2,
               **reduce_kwargs) -> sc.DataGroup:
    """Reduce each run to one point: integrated intensity, position and width.

    For every run, the detector is summed over the ROI per step
    ([`reduce_scan`][cristallina_scipp.reduce_scan]) and divided by the step's I0,
    giving a curve against the scanned readback (per unit of I0, in I0's own
    unit, which `settings["i0_unit"]` records). That curve is measured three
    ways:

    - `integral`: area above a straight-line background
      ([`integrate`][cristallina_scipp.peaks.integrate]), no clipping,
      variances propagated;
    - `center`, `fwhm`, `height`, `area`: one-peak fit plus linear background
      ([`fit_peaks`][cristallina_scipp.peaks.fit_peaks]), NaN when no peak is found.
      With `n_peaks=2`, `center_p0`, ..., `center_p1`, ... instead, `p0` the
      peak at the lowest readback;
    - `centroid`, `moment_fwhm`: moments of the background-subtracted curve. For
      Lorentzian peaks `moment_fwhm` is much larger than the fitted FWHM,
      because the tails dominate the second moment.

    Args:
        scans: `{run: SFScanInfo}`.
        detector, i0, **reduce_kwargs: As for [`reduce_scan`][cristallina_scipp.reduce_scan];
            pass `photon_energy` for counts with Poisson variances.
        roi: One [`ROI`][cristallina_scipp.ROI] for all runs, or `{run: ROI}`.
        labels: `{run: {name: value}}`, e.g. sample, reflection or field angle
            from a [`Catalogue`][cristallina_scipp.catalogue.Catalogue]. Names
            given for every run become coordinates.
        n_edge: Points at each end used for the integral's background; 0 for none (with `background="bands"`,
            as the beamline notebooks do).
        shape: Peak shape for the fit, `"lorentzian"`, `"gaussian"` or `"voigt"`.
        n_peaks: Number of peaks fitted to each run's curve.
        background: `"bands"` subtracts, at every step, the mean pixel of two bands beside the ROI times the
            ROI's pixel count, as the beamline notebooks' `background="bands"`: `bg_height` rows tall, `bg_gap` rows
            above and below the ROI, over its columns, cut at the detector's edge. Read in the same pass as the
            ROI, from a cache or the raw files. Its counting error is propagated. None (default): no band
            background, only the integral's `n_edge` line.
        exclude_steps: `{run: [step, ...]}`, steps left out of a run (its curve,
            measures and readings), e.g. a step where the beam or a motor
            misbehaved; a catalogue's `[exclude_steps]`.
        temperatures: Names for thermometers, as for
            [`run_metadata`][cristallina_scipp.series.run_metadata].

    Returns:
        A DataGroup with `summary`, a Dataset along `run` (coordinates: `run`,
            the [`run_metadata`][cristallina_scipp.series.run_metadata] (means over each run's steps), the labels,
            and the provenance of each point: the `roi` name and the pixel bounds
            `roi_bottom`, `roi_top`, `roi_left`, `roi_right` actually summed, and
            the `scan` file); `readings`, a Dataset along `run` and `statistic`
            with the mean, std, min and max over each run's steps of every
            [`run_readings`][cristallina_scipp.series.run_readings] value (e.g.
            `series["readings"]["temperature_A"]["statistic", sc.scalar("max")]`);
            `curves`, the normalised curve of each run keyed by run number, with
            the readings of each step as coordinates; and `settings`, the arguments used plus the package
            version and creation time. It saves and loads as one HDF5 file:
            `series.save_hdf5(path)`, `scipp.io.load_hdf5(path)`.
    """
    runs = list(scans)
    if background not in (None, "bands"):
        raise ValueError(f'background={background!r}: give "bands" or None')
    if background and (roi is None or isinstance(roi, dict) and None in roi.values()):
        raise ValueError('background="bands" needs an ROI for every run: the bands are beside it')
    labels = labels or {}
    measures, meta, curves, where, i0_unit, kept = [], [], {}, [], None, []
    for run in tqdm(runs, desc="runs", leave=False):
        r = roi.get(run) if isinstance(roi, dict) else roi
        bands = background == "bands"
        stack, steps = _reduce(scans[run], run, detector, i0, _with_bands(r, bg_height, bg_gap) if bands else r,
                               reduce_kwargs, (exclude_steps or {}).get(run), clip_roi=bands)
        if stack is None:
            continue
        kept.append(run)
        stack, band = _bands(stack, r, bg_height, bg_gap, run) if bands else (stack, None)
        curve = stack.sum(["y", "x"]) if band is None else stack.sum(["y", "x"]) - band
        if i0 is not None:  # per unit of I0, in I0's own unit (keV for the JF I0 detector)
            i0_unit = stack.coords["i0"].unit
            curve = curve / (stack.coords["i0"] / sc.scalar(1.0, unit=i0_unit))
        usable = curve[_usable(stack, run)]  # the stored curve keeps every step, NaN where the beam dropped
        if usable.sizes["step"] < 2 * n_edge + 1:
            warnings.warn(f"run {run}: {usable.sizes['step']} usable steps are too few for n_edge={n_edge}; "
                          "its measures are NaN", stacklevel=2)
            measures.append(_no_measures(usable, n_peaks))
        else:
            integral = integrate(usable, n_edge=n_edge, coord="readback")
            mom = moments(usable - integral["background"].data, "step", coord="readback")
            peaks = _peak(usable, shape, run, n_peaks)
            measures.append({"integral": integral["area"],
                             **{name: peaks[i][k] for i, k, name in _peak_names(n_peaks)},
                             "centroid": mom["centroid"], "moment_fwhm": mom["fwhm"]})
        meta.append(run_readings(scans[run], temperatures, steps=steps, cache=reduce_kwargs.get("cache")))
        curves[str(run)] = curve.assign_coords(meta[-1])
        where.append(_where(r, stack, scans[run]))
    summary, readings = _summary(_any(kept), measures, meta, labels, where)
    bands = {"background": "bands", "bg_height": bg_height, "bg_gap": bg_gap} if background else {}
    settings = _settings(detector=detector, i0=i0, i0_unit=i0_unit, n_edge=n_edge, shape=shape, n_peaks=n_peaks,
                         temperatures=_names(temperatures), **bands, **_excluded(exclude_steps, kept), **reduce_kwargs)
    return sc.DataGroup({"summary": summary, "readings": readings, "curves": sc.DataGroup(curves),
                         "settings": settings})


def _with_bands(roi, height, gap):
    """The ROI grown by `gap + height` rows up and down (cut at row 0), to read its background bands with it."""
    from .load import ROI

    grow = gap + height
    return ROI(roi.cols.start, roi.cols.stop, max(0, roi.rows.start - grow), roi.rows.stop + grow,
               getattr(roi, "name", None))


def _bands(stack, roi, height, gap, run):
    """`(stack cut to the ROI, background per step)`: the mean pixel of the bands `gap` rows below and above the
    ROI and `height` rows tall, times the ROI's pixel count; None, with a warning, if no band row is on the detector."""
    y = stack.coords["y"].values

    def rows(lo, hi):
        return stack[sc.array(dims=["y"], values=(y >= lo) & (y < hi))]

    lo, hi = roi.rows.start, roi.rows.stop
    inside = rows(lo, hi)
    parts = [p for p in (rows(lo - gap - height, lo - gap), rows(hi + gap, hi + gap + height)) if p.sizes["y"]]
    if not parts:
        warnings.warn(f"run {run}: no background band beside the ROI is on the detector; none subtracted",
                      stacklevel=3)
        return inside, None
    return inside, sc.concat(parts, "y").mean(["y", "x"]) * float(inside.sizes["y"] * inside.sizes["x"])


def _reduce(scan, run, detector, i0, roi, reduce_kwargs, exclude=None, clip_roi=False):
    """`(reduce_scan without the steps in exclude, the step indices kept or None for all)`, or `(None, None)` with a
    warning for a run without beam, which a series leaves out."""
    steps = None
    if exclude:
        n = len(scan)
        if bad := sorted(s for s in exclude if not 0 <= s < n):
            raise ValueError(f"run {run}: exclude_steps {bad} are not among its steps 0-{n - 1}")
        steps = [s for s in range(n) if s not in set(exclude)]
    try:
        return reduce_scan(scan, detector, i0, roi=roi, steps=steps, clip_roi=clip_roi, **reduce_kwargs), steps
    except NoBeam as err:
        warnings.warn(f"run {run} left out: {err}", stacklevel=3)
        return None, None


def _excluded(exclude_steps, runs):
    """`{"exclude_steps": "300: 3, 4; 412: 0"}` for the series' settings, empty when no step was left out."""
    text = "; ".join(f"{r}: {', '.join(map(str, sorted(exclude_steps[r])))}"
                     for r in runs if (exclude_steps or {}).get(r))
    return {"exclude_steps": text} if text else {}


def _any(runs):
    if not runs:
        raise NoBeam("no run of the series has a step with beam")
    return runs


def _no_measures(curve, n_peaks=1):
    """NaN for every measure of a run with too few usable steps, with variances where measured ones have them
    (fits always, the integral with photon counts, moments never)."""
    xu, yu = curve.coords["readback"].unit, curve.unit
    area = None if xu is None or yu is None else xu * yu
    nan = lambda unit, var=True: sc.scalar(np.nan, variance=np.nan if var else None, unit=unit)  # noqa: E731
    counted = curve.variances is not None
    units = {"center": xu, "fwhm": xu, "height": yu, "area": area}
    return {"integral": nan(area, counted), **{name: nan(units[k]) for _, k, name in _peak_names(n_peaks)},
            "centroid": nan(xu, False), "moment_fwhm": nan(xu, False)}


def _usable(stack, run):
    """Steps with pulses and a positive I0, as a mask along `step`; a warning names the others."""
    good = stack.coords["n_pulses"].values > 0
    if "i0" in stack.coords:
        good &= stack.coords["i0"].values > 0
    if not good.all():
        warnings.warn(f"run {run}: steps {np.flatnonzero(~good).tolist()} have no pulses or no I0; "
                      "left out of its measures", stacklevel=3)
    return sc.array(dims=["step"], values=good)


def _where(roi, stack, scan):
    """Provenance of one run's point: the ROI name and pixel bounds summed, and the scan file."""
    y, x = stack.coords["y"].values, stack.coords["x"].values
    return {"roi": getattr(roi, "name", None) or "", "roi_bottom": int(y[0]), "roi_top": int(y[-1]) + 1,
            "roi_left": int(x[0]), "roi_right": int(x[-1]) + 1, "scan": str(getattr(scan, "fname", ""))}


def _summary(runs, measures, meta, labels, where):
    """The summary Dataset along `run` and the readings' statistics along `run` and `statistic`.

    `meta` holds each run's readings along `step`; their means are the
    summary's coordinates. A reading missing from some runs is NaN there.
    """
    run = sc.array(dims=["run"], values=runs, unit=None)
    stats = {}
    for name in dict.fromkeys(k for m in meta for k in m):
        some = next(m[name] for m in meta if name in m)
        missing = np.full((len(STATISTICS), *some.values.shape[1:]), np.nan)
        rows = np.stack([_statistics(m[name].values) if name in m else missing for m in meta])
        array = sc.vectors if some.dtype == sc.DType.vector3 else sc.array
        stats[name] = array(dims=["run", "statistic"], values=rows, unit=some.unit)
    readings = sc.Dataset(stats, coords={"run": run, "statistic": sc.array(dims=["statistic"], values=list(STATISTICS))})
    coords = {"run": run} | {name: readings[name].data["statistic", 0].copy() for name in stats}
    clash = sorted({k for r in runs for k in labels.get(r, {})} & ({"run"} | set(stats) | set(where[0])))
    if clash:
        raise ValueError(f"labels {clash} would replace the series' own coordinates; rename them, e.g. to "
                         f"nominal_{clash[0]}")
    shared = set.intersection(*(set(labels.get(r, {})) for r in runs)) if labels else set()
    for name in sorted(set().union(*(labels.get(r, {}) for r in runs)) - shared) if labels else ():
        lacking = sorted({str(labels.get(r, {}).get("group", r)) for r in runs if name not in labels.get(r, {})})
        warnings.warn(f"label {name!r} is not a coordinate: {', '.join(lacking)} lack it", stacklevel=3)
    for name in sorted(shared):
        coords[name] = sc.array(dims=["run"], values=[labels[r][name] for r in runs], unit=None)
    for name in where[0]:
        coords[name] = sc.array(dims=["run"], values=[w[name] for w in where], unit=None)
    summary = sc.Dataset({name: sc.concat([m[name] for m in measures], "run") for name in measures[0]}, coords=coords)
    return summary, readings


def _statistics(values):
    """`STATISTICS` of one reading over a run's steps (NaN if never recorded).

    A vector's (steps × 3) are per component, so its min and max are the corners of the box it stayed in.
    """
    if np.all(np.isnan(values)):
        return np.full((len(STATISTICS), *values.shape[1:]), np.nan)
    lo, hi = np.nanmin(values, axis=0), np.nanmax(values, axis=0)
    mean = np.clip(np.nanmean(values, axis=0), lo, hi)  # clip: rounding can put the mean outside
    return np.stack([mean, np.nanstd(values, axis=0), lo, hi])


def _names(temperatures):
    """Thermometer names as stored in settings: "sample=8, mixing_chamber=A"."""
    return ", ".join(f"{k}={v}" for k, v in (temperatures or {}).items())


def _settings(**settings):
    """Arguments as storable values (None as "none", keV arguments with their unit), plus version and time."""
    settings = {k: "none" if v is None else (str(v) if isinstance(v, sc.Unit) or k == "cache" else v)
                for k, v in settings.items()}
    settings |= {k: sc.scalar(float(v), unit="keV") for k, v in settings.items() if k in _KEV and v != "none"}
    settings |= {"cristallina_scipp": _version(), "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    return sc.DataGroup(settings)


_KEV = {"cutoff", "upper_cutoff", "i0_cutoff", "photon_energy"}  # reduce_scan arguments in keV


def _version():
    try:
        return version("cristallina-scipp")
    except PackageNotFoundError:
        return "unknown"


def split_series(scans, detector, i0=None, roi=None, *, labels=None, axis="x", to_q=None, bins=None,
                 shape="voigt", exclude_steps=None, temperatures=None, **reduce_kwargs) -> sc.DataGroup:
    """One point per run: is the reflection split, and by how much?

    For every run, [`fit_split`][cristallina_scipp.split.fit_split] compares
    one peak with two, either on the detector or in reciprocal space:

    - Detector (default): the ROI image normalised by I0 and summed over the
      other detector axis, `(step, x)` for splitting in 2θ (`axis="x"`) or
      `(step, y)` for tilts out of the scattering plane (`axis="y"`).
    - Reciprocal space: `to_q(run, stack)` adds `strain`, `tilt_1` and
      `tilt_2` coordinates (see
      [`Catalogue.split_series`][cristallina_scipp.catalogue.Catalogue.split_series],
      which builds it from the catalogue), and the
      [`histogram`][cristallina_scipp.rsm.histogram] in those, with `bins`,
      is fitted.

    Args:
        scans, detector, i0, roi, labels, temperatures, **reduce_kwargs: As for
            [`run_series`][cristallina_scipp.series.run_series];
            `photon_energy` is required, since the fits use photon counts.
        axis: Detector axis kept with the scan axis, `"x"` or `"y"`.
        to_q: For reciprocal space, as above.
        bins: Bins for the reciprocal-space histogram; 24 per axis by default.
        shape: Peak shape, `"voigt"`, `"lorentzian"` or `"gaussian"`.

    Returns:
        A DataGroup with `summary`, a Dataset along `run` with `delta_bic`
            (BIC of one peak minus BIC of two, see
            [`fit_split`][cristallina_scipp.split.fit_split]), `split`, `dispersion`, the domain fraction `ratio`, and per axis
            the two-peak `separation_<axis>` and `fwhm_<axis>` and the
            one-peak `center_<axis>`, with the run metadata, labels and
            provenance as coordinates, and `readings` (as `run_series`); `maps`, the data
            fitted for each run; `best_fit`, the two-peak model of each run;
            and `settings`. Separations mean something only where `split`.
    """
    from .rsm import histogram
    from .split import fit_split

    if reduce_kwargs.get("photon_energy") is None:
        raise ValueError("split_series needs photon_energy: the fits use photon counts")
    runs = list(scans)
    labels = labels or {}
    measures, meta, where, maps, best, kept = [], [], [], {}, {}, []
    for run in tqdm(runs, desc="runs", leave=False):
        r = roi.get(run) if isinstance(roi, dict) else roi
        stack, steps = _reduce(scans[run], run, detector, i0, r, reduce_kwargs, (exclude_steps or {}).get(run))
        if stack is None:
            continue
        kept.append(run)
        stack = stack[_usable(stack, run)]
        if to_q is not None:
            if "i0" not in stack.coords:
                stack.coords["i0"] = sc.ones(dims=["step"], shape=[stack.sizes["step"]])
            data = histogram(to_q(run, stack), **(bins or {"strain": 24, "tilt_1": 24, "tilt_2": 24}))
            fit = fit_split(data, exposure="exposure", coupling=False, shape=shape)
        else:
            norm = stack if i0 is None else stack / (stack.coords["i0"] / sc.scalar(1.0, unit=stack.coords["i0"].unit))
            data = norm.sum({"x": "y", "y": "x"}[axis])
            fit = fit_split(data, coords={"step": "readback"}, shape=shape)
        two, one = fit["two"], fit["one"]
        m = {"delta_bic": sc.scalar(float(fit["delta_bic"])), "split": sc.scalar(fit["split"]),
             "dispersion": sc.scalar(float(two["dispersion"])), "ratio": two["ratio"]}
        for name in two["separation"]:
            m |= {f"separation_{name}": two["separation"][name], f"fwhm_{name}": two["fwhm"][name],
                  f"center_{name}": one["center"][name]}
        measures.append(m)
        meta.append(run_readings(scans[run], temperatures, steps=steps, cache=reduce_kwargs.get("cache")))
        where.append(_where(r, stack, scans[run]))
        maps[str(run)], best[str(run)] = data, two["best_fit"]
    summary, readings = _summary(_any(kept), measures, meta, labels, where)
    settings = _settings(detector=detector, i0=i0, shape=shape, temperatures=_names(temperatures),
                         space="reciprocal" if to_q else f"detector {axis}",
                         **_excluded(exclude_steps, kept), **reduce_kwargs)
    return sc.DataGroup({"summary": summary, "readings": readings, "maps": sc.DataGroup(maps), "best_fit": sc.DataGroup(best),
                         "settings": settings})


def add_field_angles(series, zero, ninety, *, min_field=0.01) -> sc.DataGroup:
    """Field direction of every run, relative to the sample, from the measured field vector.

    `zero` and `ninety` are directions in the vector magnet's own x, y, z
    frame (the frame of the `field` vector's x, y, z), not
    in the crystal's basis: the field direction at which the angle is 0°, and
    one at which it is +90°. If the sample's c axis lies along the magnet's z
    and its b axis along y, `zero=(0, 0, 1)` and `ninety=(0, 1, 0)` give the
    angle of B from c towards b. The sample sits fixed in the magnet, which
    rotates with it in a rocking scan, so these do not change during a run.

    With ẑ = `zero` and n̂ = `ninety` made perpendicular to it:

    - `field_angle` (deg) = atan2(B·n̂, B·ẑ), signed, in the plane of ẑ and n̂;
    - `field_tilt` (deg): the angle of B out of that plane;
    - `field_along_zero` (T) = B·ẑ, the signed field along `zero`.

    The angles are NaN where |B| < `min_field` (T), where the direction means
    nothing. `zero` and `ninety` may also be one vector per run, shape
    `(runs, 3)`, for series that combine samples mounted differently.

    Returns:
        A copy of the series with the three coordinates added to `summary` and
            the directions recorded in `settings`.
    """
    summary = series["summary"]
    if clash := [name for name in FIELD_ANGLES if name in summary.coords]:
        raise ValueError(f"the series already has a {clash[0]} coordinate (a catalogue label?); rename the label, "
                         f"e.g. to nominal_{clash[0]}")
    b = summary.coords["field"].to(unit="T").values
    a = np.broadcast_to(np.asarray(zero, dtype=float), b.shape)
    t = np.broadcast_to(np.asarray(ninety, dtype=float), b.shape)
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    t = t - np.sum(t * a, axis=-1, keepdims=True) * a
    norm = np.linalg.norm(t, axis=-1, keepdims=True)
    if np.any(norm < 1e-9):
        raise ValueError("ninety is parallel to zero")
    t = t / norm
    n = np.cross(a, t)
    ba, bt, bn = (np.sum(b * v, axis=-1) for v in (a, t, n))
    weak = np.linalg.norm(b, axis=-1) < min_field
    out = series.copy()
    out["summary"] = summary.copy()
    for name, values in (("field_angle", np.arctan2(bt, ba)), ("field_tilt", np.arctan2(bn, np.hypot(ba, bt)))):
        out["summary"].coords[name] = sc.array(dims=["run"], values=np.where(weak, np.nan, np.degrees(values)),
                                               unit="deg")
    out["summary"].coords["field_along_zero"] = sc.array(dims=["run"], values=ba, unit="T")
    out["settings"] = series["settings"].copy()
    fmt = lambda v: "; ".join(" ".join(f"{x:g}" for x in row) for row in np.unique(np.atleast_2d(v), axis=0))  # noqa: E731
    out["settings"]["field_angle_zero"], out["settings"]["field_angle_90"] = fmt(zero), fmt(ninety)
    return out
