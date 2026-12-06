"""sfdata -> scipp adapters.

sfdata (with jungfrau_utils) still does the file handling, pulse-id matching and
Jungfrau gain/pedestal/geometry corrections; these functions only wrap the
results as labelled scipp objects.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from dataclasses import dataclass, field, replace

import warnings

import h5py
import jungfrau_utils
import numpy as np
import scipp as sc
from sfdata import SFDataFiles

from . import channels


class NoBeam(ValueError):
    """No step of a run has a pulse in every detector read: there is nothing to reduce."""


@dataclass
class ROI:
    """Rectangular region of interest, as `cristallina.utils.ROI`.

    Rows are `bottom:top` and columns `left:right`; the name is ignored when
    comparing ROIs. Any object with `.rows`/`.cols` slices works where a ROI
    is expected, so cristallina's own ROIs can be passed too.
    """

    left: int
    right: int
    bottom: int
    top: int
    name: str | None = field(default=None, compare=False)

    def __post_init__(self):  # negative bounds would count from the far edge in numpy slicing
        if not (0 <= self.left < self.right and 0 <= self.bottom < self.top):
            raise ValueError(f"ROI {self.name or ''} needs 0 <= left < right and 0 <= bottom < top, got "
                             f"left={self.left}, right={self.right}, bottom={self.bottom}, top={self.top}")

    @property
    def rows(self):
        return slice(self.bottom, self.top)

    @property
    def cols(self):
        return slice(self.left, self.right)

    @property
    def width(self):
        return self.right - self.left

    @property
    def height(self):
        return self.top - self.bottom

    def shift(self, x=0, y=0) -> "ROI":
        """A copy moved `x` pixels right and `y` pixels up."""
        return replace(self, left=self.left + x, right=self.right + x, bottom=self.bottom + y, top=self.top + y)

    def expand(self, x=0, y=0) -> "ROI":
        """A copy grown by `x` pixels left and right and `y` pixels up and down; an error past pixel 0."""
        return replace(self, left=self.left - x, right=self.right + x, bottom=self.bottom - y, top=self.top + y)

_DIMS = {1: ("pulse",), 2: ("pulse", "x"), 3: ("pulse", "y", "x")}


def channel(ch, unit=None, dims=None) -> sc.DataArray:
    """One sfdata channel as a DataArray with a `pulse_id` coordinate.

    Reads the whole channel; for Jungfrau images prefer [`reduce_scan`][cristallina_scipp.reduce_scan].

    Args:
        ch: An `sfdata` channel, e.g. `data["SARFE10-PBIG050-EVR0:CALCI"]`.
        unit: Unit of the values (sfdata files carry none).
        dims: Dimension labels; by default `pulse`, then `x` (spectra) or
            `y, x` (images).

    Returns:
        A DataArray with an int64 `pulse_id` coordinate (Jungfrau files store
            unsigned, beam-synchronous files signed pulse ids; casting lets scipp
            check that they line up).
    """
    data = np.asarray(ch.data)
    dims = dims or _DIMS[data.ndim]
    return sc.DataArray(
        sc.array(dims=dims, values=data, unit=unit),
        coords={"pulse_id": sc.array(dims=[dims[0]], values=np.asarray(ch.pids, dtype=np.int64), unit=None)},
    )


def step(data, names, units=None) -> sc.DataGroup:
    """Pulse-aligned channels of one acquisition/step as a DataGroup.

    Pulses missing from any of `names` are dropped, so all entries share the
    same `pulse_id`. Don't include PV channels here: they have one entry per
    change, and aligning on them drops nearly every pulse. Read them with
    [`channel`][cristallina_scipp.channel] instead.

    Args:
        data: An `SFDataFiles` or a scan step (`scan[i]`).
        names: Channel names.
        units: Optional `{name: unit}`.
    """
    units = units or {}
    sub = data[tuple(names)]
    sub.drop_missing(show_stats=False)
    return sc.DataGroup({n: channel(sub[n], units.get(n)) for n in names})


@contextmanager
def _open(scan, i, names=()):
    """`with scan[i]`, minus jungfrau_utils' two-line notice for every converted file it opens.

    With `names` that are all Jungfrau detectors (each in its own `acqNNNN.<detector>.h5`), only
    their files are opened: opening a step's other files, which hold hundreds of channels, can take
    longer over the network than reading the frames.
    """
    verbose, jungfrau_utils.verbose = jungfrau_utils.verbose, False
    try:
        fns = getattr(scan, "files", None)
        own = {Path(f).stem.rsplit(".", 1)[-1]: f for f in fns[i]} if fns and names else {}
        if names and set(names) <= set(own):
            data = SFDataFiles(*(own[n] for n in names))
        else:
            data = scan[i]
    finally:
        jungfrau_utils.verbose = verbose
    with data:
        yield data


def _ndim(ch):
    # ponytail: sfdata's SFChannelJF.shape calls juf.handler, which is None for
    # converted files; jungfrau_utils' File.get_shape_out handles both cases.
    # Drop once sfdata uses juf.get_shape_out().
    juf = getattr(ch, "juf", None)
    return 1 + len(juf.get_shape_out()) if juf is not None else ch.ndim


def _converted(ch):
    """`(data, conversion_factor)` of a converted Jungfrau channel, read from the file's layout through `juf.file`
    as sfdata itself does (`data/<detector>/...`); None for anything else, such as raw files, which need
    jungfrau_utils' gain and pedestal corrections."""
    juf = getattr(ch, "juf", None)
    group = juf.file.get(f"data/{ch.name}") if juf is not None else None
    if group is None:
        return None
    meta = group["meta"] if isinstance(group.get("meta"), h5py.Group) else group
    return (group["data"], meta["conversion_factor"][()]) if "conversion_factor" in meta else None


def _frames(ch, left, rows, cols, batch_size):
    """The ROI of the first `left` valid pulses, in keV, in batches.

    For a converted file only the ROI is copied and converted, where jungfrau_utils converts whole frames and sfdata
    copies them again: a quarter of a series' time on the 1.5M. Each chunk is one frame, so a whole frame is still
    read and decompressed either way.
    """
    if (direct := _converted(ch)) is None:
        for _, batch in ch.in_batches(batch_size, n=-(-left // batch_size)):
            yield batch[:left, rows, cols]
            left -= len(batch)
        return
    dset, factor = direct
    indices = np.arange(dset.shape[0])[ch.valid][:left]
    for start in range(0, len(indices), batch_size):
        idx = indices[start:start + batch_size]
        block = dset[idx[0]:idx[-1] + 1, rows, cols][idx - idx[0]]
        yield block if np.isnan(factor).any() else np.multiply(block, factor, dtype=np.float32)


def _batched_sum(ch, lower, upper, rows, cols, batch_size, max_pulses=None):
    """Sum over the (first `max_pulses`) pulses, with per-pulse cutoffs, read in batches. Scalars for 1-D channels."""
    if _ndim(ch) == 1:
        return np.sum(ch.data[:max_pulses], dtype=np.float64)
    total = 0.0
    left = ch.nvalid if max_pulses is None else min(max_pulses, ch.nvalid)
    for im in _frames(ch, left, rows, cols, min(batch_size, left)):
        if lower is not None:
            im = np.where(im < lower, 0, im)
        if upper is not None:
            im = np.where(im > upper, 0, im)
        total = total + im.sum(axis=0, dtype=np.float64)
    return total


def _unit(name):
    try:
        return sc.Unit(name) if name else None
    except Exception:  # scan.json units are free text
        return None


def reduce_scan(
    scan,
    detector,
    i0=None,
    roi=None,
    cutoff=None,
    upper_cutoff=None,
    i0_cutoff=None,
    photon_energy=None,
    readbacks=None,
    readback_unit=None,
    i0_unit=None,
    batch_size=100,
    max_pulses=None,
    cache=None,
    steps=None,
    clip_roi=False,
) -> sc.DataArray:
    """Pulse-summed detector image per scan step, dims `(step, y, x)`.

    Mirrors `cristallina.analysis.perform_image_stack_sum` (per-pulse cutoffs
    in keV, batched reading). Unlike `calculate_JF_stacks`, the detector and
    `i0` are summed over the *same* pulses: pulses missing from either are
    dropped from both.

    Args:
        scan: An `SFScanInfo`, or any sequence of `SFDataFiles` with
            `readbacks` given explicitly.
        detector: Image channel, e.g. `channels.JF`.
        i0: Optional normalisation channel. Either a beam-synchronous scalar,
            like the gas monitor, or an image detector, like
            `channels.JF_I0`, which is summed over all pixels
            after `i0_cutoff`.
        roi: A [`ROI`][cristallina_scipp.ROI] (anything with `.rows`/`.cols`).
        cutoff: Pixel values below this (keV) are set to 0 in each pulse.
        upper_cutoff: Pixel values above this (keV) are set to 0. Together with
            `cutoff` this is an energy window, e.g. 5.5-6.8 keV for
            fluorescence.
        i0_cutoff: Lower cutoff (keV) for an image `i0`.
        photon_energy: Energy (keV) of the *detected* photons. For Bragg peaks
            this is the incident energy; for a fluorescence window, the emission
            line. If given, the result is in photon counts with Poisson
            variances.
        readbacks: Override `scan.readbacks`.
        readback_unit: Override the unit from `scan.parameters["units"]`.
        i0_unit: Unit of `i0`. Defaults to keV for an image `i0` and
            dimensionless for a scalar channel.
        batch_size: Pulses per read.
        max_pulses: Use only the first this many pulses of each step, the same
            ones in the detector and `i0`. The files hold one frame per chunk,
            so an ROI does not make reading faster, but this does: e.g. 5 of
            100 pulses for a quick look while setting up. `n_pulses` records
            how many were used.
        clip_roi: Cut the ROI at the detector's edge instead of failing, e.g. for background bands beside an
            ROI near the edge; the `y` and `x` coords say which pixels were summed.
        steps: Step indices to reduce, in order (default: all). The other steps' files are not opened, so a step
            whose files are missing or broken can be left out.
        cache: Step sums computed already, read instead of the raw frames where
            they match: a [`ButlerCache`][cristallina_scipp.cache.ButlerCache], the
            folder of one (e.g. `/sf/cristallina/data/<pgroup>/work/cachedir`), or
            a list of caches, tried in order. Anything with
            `step(files, detector, cutoff, upper_cutoff, i0, i0_cutoff)` works. A
            cached step uses all of its pulses, whatever `max_pulses`; the
            `from_cache` coord says which steps came from a cache.

    A step with no pulse in both the detector and `i0` (the beam dropped) is
    kept, with NaN image and I0 and `n_pulses` 0, and a warning; series
    leave such steps out.

    Returns:
        A DataArray with coords `readback` and `n_pulses` (step), `i0`
            (step, only if given), `y`/`x` pixel indices, and a scalar
            `scanned` holding the scanned adjustable's name. `da / da.coords["i0"]`
            is the normalised signal.
    """
    params = getattr(scan, "parameters", {}) or {}
    readbacks = np.asarray(scan.readbacks if readbacks is None else readbacks, dtype=float)
    if readbacks.ndim == 2:  # multi-adjustable scans: take the first adjustable
        readbacks = readbacks[:, 0]
    steps = list(range(len(scan))) if steps is None else list(steps)  # the others' files are never opened
    readbacks = readbacks[steps]
    if readback_unit is None:
        readback_unit = _unit((params.get("units") or [None])[0])

    rows, cols = (roi.rows, roi.cols) if roi is not None else (slice(None), slice(None))
    names = (detector,) if i0 is None else (detector, i0)
    caches = _caches(cache)
    images, i0_sums, n_pulses, from_cache = [], [], [], []
    i0_image = False

    def cached(i):  # the first cache holding step i, its image cropped to the ROI; None if none does
        hits = (c.step(scan.files[i], detector, cutoff, upper_cutoff, i0, i0_cutoff, (rows, cols)) for c in caches)
        return next((h for h in hits if h is not None), None)

    # ponytail: 4 threads (zlib and numpy release the GIL), about the cores one raw read decompresses on
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(cached, steps)) if caches and getattr(scan, "files", None) else []
    for n, i in enumerate(steps):
        hit = found[n] if found else None
        from_cache.append(hit is not None)
        if hit is not None:
            image, i0_sum, n = hit
            images.append(image)
            i0_sums.append(i0_sum)
            n_pulses.append(n)
            i0_image = True  # only image I0s are cached
            continue
        with _open(scan, i, names) as data:
            sub = data[names]
            sub.drop_missing(show_stats=False)
            n_pulses.append(min(sub[detector].nvalid, max_pulses or sub[detector].nvalid))
            if i0 is not None:
                i0_image = i0_image or _ndim(sub[i0]) > 1
            if n_pulses[-1] == 0:  # the beam dropped, or the detectors share no pulses
                warnings.warn(f"{getattr(scan, 'fname', 'scan')} step {i}: no pulse in both "
                              f"{' and '.join(names)}; its image and I0 are NaN", stacklevel=2)
                images.append(None)
                i0_sums.append(np.nan)
                continue
            images.append(_batched_sum(sub[detector], cutoff, upper_cutoff, rows, cols, batch_size, max_pulses))
            if i0 is not None:
                i0_sums.append(np.sum(_batched_sum(sub[i0], i0_cutoff, None, slice(None), slice(None), batch_size,
                                                   max_pulses)))

    if caches and not any(from_cache):
        warnings.warn(_no_cache_hit(scan, caches, detector, cutoff, upper_cutoff, i0_cutoff), stacklevel=2)
    shapes = {np.shape(im) for im in images if im is not None}
    if not shapes:
        raise NoBeam(f"{getattr(scan, 'fname', 'scan')}: no step has a pulse in both {' and '.join(names)}")
    (shape,) = shapes
    values = np.stack([np.full(shape, np.nan) if im is None else im for im in images])
    _, ny, nx = values.shape
    y0, x0 = rows.start or 0, cols.start or 0
    if roi is not None and not clip_roi and (rows.stop - y0, cols.stop - x0) != (ny, nx):
        raise ValueError(f"ROI {getattr(roi, 'name', None) or roi} reaches past the detector's edge "
                         f"({ny} x {nx} pixels of it are on the detector)")
    coords = {
        "readback": sc.array(dims=["step"], values=readbacks, unit=readback_unit),
        "n_pulses": sc.array(dims=["step"], values=n_pulses, unit=None),
        "from_cache": sc.array(dims=["step"], values=from_cache),
        "y": sc.arange("y", y0, y0 + ny, unit=None),
        "x": sc.arange("x", x0, x0 + nx, unit=None),
        "scanned": sc.scalar((params.get("name") or [""])[0]),
    }
    if i0 is not None:
        if i0_unit is None:
            i0_unit = "keV" if i0_image else "dimensionless"
        coords["i0"] = sc.array(dims=["step"], values=i0_sums, unit=i0_unit)
    da = sc.DataArray(sc.array(dims=["step", "y", "x"], values=values, unit="keV"), coords=coords)
    return da if photon_energy is None else to_photons(da, photon_energy)


def _no_cache_hit(scan, caches, detector, cutoff, upper_cutoff, i0_cutoff):
    """Why a run asked to use a cache read none of it: what was asked, and what the cache holds for the run."""
    asked = f"{detector} above {cutoff} keV" + (f" and below {upper_cutoff} keV" if upper_cutoff is not None else "")
    held = sorted({w for c in caches if hasattr(c, "holds") for f in getattr(scan, "files", ()) for w in c.holds(f)})
    return (f"{getattr(scan, 'fname', 'scan')}: no step came from the cache; all were read from the raw files. Asked "
            f"for {asked} with I0 above {i0_cutoff} keV; the cache holds {'; '.join(held) or 'nothing for this run'}")


_BUTLER = {}  # folder -> cache, so a series indexes a butler cache once and then only its new entries


def _folder_cache(path):
    from .autoreduce import ReducedCache
    from .cache import ButlerCache

    key = path.resolve()
    if key not in _BUTLER:
        _BUTLER[key] = ButlerCache(path) if (path / "cristallina").is_dir() else ReducedCache(path)
    return _BUTLER[key]


def _caches(cache):
    """`cache` as a list of caches, each to look for new entries before its next lookup: a folder becomes a `ButlerCache` (a joblib cache, with a
    `cristallina` folder) or an `autoreduce.ReducedCache` (anything else)."""
    caches = [] if cache is None else list(cache) if isinstance(cache, (list, tuple)) else [cache]
    caches = [_folder_cache(Path(c)) if isinstance(c, (str, Path)) else c for c in caches]
    for c in caches:
        getattr(c, "expire", lambda: None)()
    return caches


def to_photons(da, photon_energy) -> sc.DataArray:
    """Convert summed keV to photon counts with Poisson variances.

    Use this after [`crop`][cristallina_scipp.crop] when a full-detector stack is too large to carry
    variances for every pixel.

    Args:
        da: Data in keV, e.g. from [`reduce_scan`][cristallina_scipp.reduce_scan].
        photon_energy: Energy of the detected photons in keV.
    """
    out = da / photon_energy
    out.unit = "counts"
    # ponytail: Poisson on thresholded, gain-corrected counts is approximate;
    # I0 is treated as exact.
    out.variances = np.clip(out.values, 0, None)
    return out


def crop(da, roi) -> sc.DataArray:
    """The part of `da` inside `roi`, matched against the `y`/`x` pixel coords.

    ROIs follow [`ROI`][cristallina_scipp.ROI]: rows `bottom:top`, columns
    `left:right`, in detector pixel indices.
    """
    def label(v):
        return sc.scalar(v, unit=None, dtype=da.coords["y"].dtype)

    return da["y", label(roi.bottom):label(roi.top)]["x", label(roi.left):label(roi.right)]


def scan_means(scan, names, units=None, spread=False, readbacks=None) -> sc.DataGroup:
    """Per-step mean of beam-synchronous or PV channels.

    Replaces the `for step in scan: means.append(np.mean(...))` loops.

    Args:
        scan: An `SFScanInfo` (or sequence of steps with `readbacks`).
        names: Channel names; each may be BS (one value per pulse) or PV (one
            value per change).
        units: Optional `{name: unit}`.
        spread: If False (default) the variances are the squared standard error
            of the mean. If True they are the per-step variance of the channel
            itself, i.e. the beam stability that `mean ± std` plots show.
        readbacks: Override `scan.readbacks`.

    Returns:
        A DataGroup of `(step)` DataArrays with `readback` and `n` coords.
    """
    units = units or {}
    params = getattr(scan, "parameters", {}) or {}
    readbacks = np.asarray(scan.readbacks if readbacks is None else readbacks, dtype=float)
    if readbacks.ndim == 2:
        readbacks = readbacks[:, 0]
    stats = {n: ([], [], []) for n in names}
    for i in range(len(scan)):
        with _open(scan, i) as data:
            for n in names:
                v = np.asarray(data[n].data, dtype=float).ravel()
                mean, var, count = stats[n]
                mean.append(v.mean())
                var.append(v.var(ddof=1) if v.size > 1 else 0.0)
                count.append(v.size)
    rb = sc.array(dims=["step"], values=readbacks, unit=_unit((params.get("units") or [None])[0]))
    out = {}
    for n, (mean, var, count) in stats.items():
        var, count = np.asarray(var), np.asarray(count)
        out[n] = sc.DataArray(
            sc.array(dims=["step"], values=mean, variances=var if spread else var / count, unit=units.get(n)),
            coords={"readback": rb, "n": sc.array(dims=["step"], values=count, unit=None)},
        )
    return sc.DataGroup(out)


def roi_intensities(da, rois) -> sc.DataArray:
    """Sum `da` over each ROI, stacked along a new `roi` dimension.

    See [`crop`][cristallina_scipp.crop] for the ROI convention; works on full images or on an
    ROI-cropped [`reduce_scan`][cristallina_scipp.reduce_scan] result alike.
    """
    out = sc.concat([crop(da, r).sum(["y", "x"]) for r in rois], "roi")
    out.coords["roi"] = sc.array(dims=["roi"], values=[r.name for r in rois])
    return out


def pixel_energies(scan, step, detector=channels.JF, threshold=2.5, bins=None, batch_size=100) -> sc.DataArray:
    """Histogram of the energies of the pixels hit in one or more steps, over every pulse.

    The fluorescence line, the elastic line (at the incident energy) and the
    noise peak show up as separate peaks, so this is how to choose the
    `cutoff` and `upper_cutoff` windows of
    [`reduce_scan`][cristallina_scipp.reduce_scan]: compare a step below an
    absorption edge with one above it. Frames are read `batch_size` pulses at
    a time, so memory does not grow with the number of pulses.

    Args:
        scan: An `SFScanInfo`.
        step: Step index, or several (e.g. `range(5)`), histogrammed together.
        detector: Jungfrau channel (values in keV).
        threshold: Pixel values at or below this (keV) are not counted as hits.
        bins: Bin edges (a Variable along `energy`) or a number of bins
            from `threshold` to 10 keV; 150 by default.
        batch_size: Pulses per read.

    Returns:
        Hits per energy bin, with an `energy` bin-edge coordinate (keV).
    """
    if bins is None or isinstance(bins, int):
        bins = sc.linspace("energy", threshold, 10.0, (bins or 150) + 1, unit="keV")
    edges = bins.to(unit="keV", dtype="float64").values
    counts = np.zeros(edges.size - 1)
    for i in [step] if isinstance(step, (int, np.integer)) else step:
        with _open(scan, i, (detector,)) as data:
            ch = data[detector]
            if ch.nvalid == 0:
                continue
            for _, batch in ch.in_batches(batch_size):
                v = np.asarray(batch).ravel()
                counts += np.histogram(v[v > threshold], bins=edges)[0]
    return sc.DataArray(sc.array(dims=["energy"], values=counts, unit="counts"),
                        coords={"energy": bins.to(unit="keV", dtype="float64")})
