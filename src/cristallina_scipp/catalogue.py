"""Run catalogue: an experiment's run groups, ROIs and geometry in one TOML file.

One file, kept next to the data and shared by everyone, replaces run lists
retyped in each notebook, per-notebook ROI dictionaries and geometry modules.
Only what cannot be read from the data files goes in it: what each group of
runs was for, the ROIs, the detector calibration, and which thermometer is
which. Energy, field, transmission and temperatures are read from the runs themselves
([`run_metadata`][cristallina_scipp.series.run_metadata]).

```toml
raw = "/sf/cristallina/data/p2xxxx/raw"   # relative paths are relative to this file

[rois]
"peak A" = { left = 370, right = 500, bottom = 700, top = 760 }

[[geometry]]                              # detector calibration, by run range
runs = "1-780"
x0 = 416.81
y0 = 775.27
d0 = 0.568
z0 = 0.2
stt0 = -0.09935076

[temperatures]                            # names for LakeShore channels (wiring changes)
sample = "8"
mixing_chamber = "A"

[groups."energy 0T"]
runs = "467-486, 525-533"                 # inclusive ranges
roi = "peak A"
sample = "S1"
reflection = "A"
note = "energy scan at 0 T"
```

Every group needs a `roi`, `"full"` for the whole detector. Any other key
besides `runs` is a label: it becomes a coordinate of the
[`run_series`][cristallina_scipp.series.run_series] result.
`roi` can also map run ranges to ROI names, for peaks that move with field:
`roi = { "781-786" = "600 0T", "787-789" = "600 0.6T" }`.

`[windows]` names the detector's energy windows (keV, a lower cutoff and an
optional upper one), and a group's `window` key picks one for its series instead
of `[reduce]`'s `cutoff` and `upper_cutoff`; `cristallina-catalogue import-pgroup`
writes them from the pgroup module, and autoreduction fills the cache with all of them:

```toml
[windows]
bragg = [4.5]
fluorescence = [5.4, 6.85]

[groups."edge scan"]
runs = "45"
roi = "full"
window = "fluorescence"
```

A catalogue can also be a folder of TOML files, read as one: people working
on different series then edit different files. For keeping it in git during
an experiment, see `cristallina-catalogue setup` and the how-to.
"""

import hashlib
import subprocess
import tomllib
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from .load import ROI
from . import channels
from .series import reserved, scan_state

SECTIONS = {"raw", "cache", "reduce", "windows", "exclude_steps", "rois", "geometry", "groups", "samples", "temperatures"}
REDUCE_KEYS = {"cutoff", "upper_cutoff", "i0_cutoff", "photon_energy", "max_pulses"}  # defaults for every series
GEOMETRY_KEYS = {"x0", "y0", "d0", "z0", "stt0"}  # required in each [[geometry]] entry, besides runs
GEOMETRY_OPTIONAL = {"pixel_size"}
SAMPLE_KEYS = {"lattice", "surface_normal", "alpha0", "ov0", "chi0", "offset", "field_angle_zero", "field_angle_90",
               "note"}
LATTICE_KEYS = {"a", "b", "c", "alp", "bet", "gam"}


def _cache_paths(folder, cache):
    """A catalogue's `cache`: one folder or a list of them, tried in order, relative to the catalogue's folder."""
    if cache is None:
        return None
    return folder / cache if isinstance(cache, str) else [folder / c for c in cache]


def _files(path):
    if path.is_dir():
        files = sorted(path.glob("*.toml"))
        if not files:
            raise ValueError(f"{path} holds no .toml files")
        return files
    return [path]


def _merge(files):
    """One document from several catalogue files; a name defined twice, or an unknown section, is an error."""
    doc, origin = {"reduce": {}, "windows": {}, "exclude_steps": {}, "rois": {}, "groups": {}, "samples": {}, "temperatures": {},
                   "geometry": []}, {}
    for f in files:
        try:
            part = tomllib.loads(f.read_text())
        except tomllib.TOMLDecodeError as err:
            raise ValueError(f"{f.name}: {err}") from None
        unknown = set(part) - SECTIONS
        if unknown:
            raise ValueError(f"{f.name}: unknown section(s) {sorted(unknown)}; expected {sorted(SECTIONS)}")
        for key in ("raw", "cache"):
            if key in part:
                if key in doc and doc[key] != part[key]:
                    raise ValueError(f"{f.name}: {key} = {part[key]!r}, but {origin[key]} says {doc[key]!r}")
                doc[key], origin[key] = part[key], f.name
        for section in ("reduce", "windows", "exclude_steps", "rois", "groups", "samples", "temperatures"):
            for name, value in part.get(section, {}).items():
                if name in doc[section]:
                    what = f"{section}.{name}" if section in ("reduce", "windows", "exclude_steps") else f"{section[:-1]} {name!r}"
                    raise ValueError(f"{f.name}: {what} is also defined in {origin[section, name]}")
                if section == "temperatures" and not isinstance(value, str):
                    raise ValueError(f"{f.name}: temperatures.{name} = {value!r}; give a LakeShore channel or a PV name")
                doc[section][name], origin[section, name] = value, f.name
        for entry in part.get("geometry", []):
            origin["geometry", len(doc["geometry"])] = f.name
            doc["geometry"].append(entry)
    return doc, origin


def _keys(where, table, required, optional):
    """Refuse keys the code would not read (a typo would silently mean the default) and missing required ones."""
    if not isinstance(table, dict):
        raise ValueError(f"{where} should be a table, got {table!r}")
    unknown, missing = set(table) - required - optional, required - set(table)
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {sorted(unknown)}; expected {sorted(required | optional)}")
    if missing:
        raise ValueError(f"{where}: missing {sorted(missing)}")


def _digest(files, single):
    if single:
        return hashlib.sha256(files[0].read_bytes()).hexdigest()
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def _git_commit(folder):
    """The commit of the git checkout holding `folder`, with "+modified" for uncommitted changes; "" outside git."""
    git = ["git", "-c", "safe.directory=*", "-C", str(folder)]  # a checkout shared by the group is owned by one person
    try:
        commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run([*git, "status", "--porcelain", "--", "."], capture_output=True, text=True,
                               check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""
    return commit + ("+modified" if dirty else "")


def parse_runs(spec) -> list[int]:
    """Run numbers from `"467-486, 525-533, 540"` (ranges inclusive), an int, or a list of either.

    En and em dashes count as hyphens (they come with text pasted from the elog), and a trailing
    comma is ignored; a range running backwards, or a spec listing no runs, is an error.
    """
    if isinstance(spec, bool) or not isinstance(spec, (int, str, list)):
        raise ValueError(f"runs = {spec!r}: expected a run number, a string like \"467-486, 540\", or a list")
    if isinstance(spec, int):
        return [spec]
    if isinstance(spec, list):
        runs = [r for item in spec for r in parse_runs(item)]
    else:
        runs = []
        for part in spec.replace("\u2013", "-").replace("\u2014", "-").split(","):
            if not part.strip():
                continue
            lo, _, hi = part.strip().partition("-")
            try:
                lo, hi = int(lo), int(hi or lo)
            except ValueError:
                raise ValueError(f"runs = {spec!r}: {part.strip()!r} is not a run or a range of runs") from None
            if lo > hi:
                raise ValueError(f"runs = {spec!r}: {part.strip()!r} runs backwards")
            runs.extend(range(lo, hi + 1))
    if not runs:
        raise ValueError(f"runs = {spec!r} lists no runs")
    return runs


@dataclass
class Catalogue:
    """The run groups, ROIs and geometry of one experiment.

    Load with [`Catalogue.load`][cristallina_scipp.catalogue.Catalogue.load].
    """

    raw: Path
    cache: Path | list[Path] | None = None  # caches series read first, in order (cache.ButlerCache, autoreduce)
    reduce: dict = field(default_factory=dict)  # default cutoffs etc. of every series; a call's own keywords win
    windows: dict[str, tuple[float, float | None]] = field(default_factory=dict)  # name -> (lower, upper) keV
    exclude_steps: dict[int, list[int]] = field(default_factory=dict)  # run -> steps every series leaves out
    rois: dict[str, ROI] = field(default_factory=dict)
    groups: dict[str, dict] = field(default_factory=dict)
    samples: dict[str, dict] = field(default_factory=dict)
    temperatures: dict[str, str] = field(default_factory=dict)  # thermometer name -> LakeShore channel or PV
    geometry_ranges: list[tuple[set[int], dict]] = field(default_factory=list)
    path: Path | None = None
    sha256: str | None = None  # of the file(s) as loaded, recorded in saved series
    commit: str = ""  # git commit of the catalogue's checkout, "+modified" if it has uncommitted changes

    @classmethod
    def load(cls, path) -> "Catalogue":
        """Read a catalogue: one TOML file, or a folder whose `*.toml` files are read as one.

        Fails, naming the file, on invalid TOML, unknown sections, a name
        defined in two files, run ranges covered by two `[[geometry]]`
        entries, runs of a group without an ROI, and unknown or missing keys
        in `[[geometry]]` and `[samples]` entries.
        """
        path = Path(path).resolve()
        files = _files(path)
        doc, origin = _merge(files)
        folder = path if path.is_dir() else path.parent
        rois = {}
        for name, limits in doc["rois"].items():
            try:
                rois[name] = ROI(**limits, name=name)
            except (TypeError, ValueError) as err:
                raise ValueError(f"{origin['rois', name]}: ROI {name!r}: {err}; give left, right, bottom, top") from None
        geometry = []
        for i, entry in enumerate(doc["geometry"]):
            entry = dict(entry)
            where = f"{origin['geometry', i]}: [[geometry]] entry {i + 1} (runs = {entry.get('runs')!r})"
            _keys(where, entry, GEOMETRY_KEYS | {"runs"}, GEOMETRY_OPTIONAL)
            runs = set(parse_runs(entry.pop("runs")))
            for other, _ in geometry:
                if runs & other:
                    raise ValueError(f"runs {sorted(runs & other)[:5]} are in two [[geometry]] entries")
            geometry.append((runs, entry))
        for name, spec in doc["samples"].items():
            where = f"{origin['samples', name]}: sample {name!r}"
            _keys(where, spec, set(), SAMPLE_KEYS)
            if "lattice" in spec:
                _keys(f"{where} lattice", spec["lattice"], LATTICE_KEYS, set())
        if doc["reduce"]:
            _keys(f"{origin[('reduce', next(iter(doc['reduce'])))]}: [reduce]", doc["reduce"], set(), REDUCE_KEYS)
            for name, value in doc["reduce"].items():
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"{origin['reduce', name]}: reduce.{name} = {value!r}; give a number (keV, or "
                                     "pulses for max_pulses); leave a key out for none")
        windows = {}
        for name, bounds in doc["windows"].items():
            if not (isinstance(bounds, list) and len(bounds) in (1, 2)
                    and all(isinstance(b, (int, float)) and not isinstance(b, bool) for b in bounds)
                    and (len(bounds) == 1 or bounds[0] < bounds[1])):
                raise ValueError(f"{origin['windows', name]}: windows.{name} = {bounds!r}; give [lower] or "
                                 "[lower, upper] in keV, lower below upper")
            windows[name] = (float(bounds[0]), float(bounds[1]) if len(bounds) == 2 else None)
        exclude = {}
        for spec, steps in doc["exclude_steps"].items():
            where = f"{origin['exclude_steps', spec]}: exclude_steps.{spec}"
            if not isinstance(steps, list) or not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0
                                                      for i in steps):
                raise ValueError(f"{where} = {steps!r}; give a list of step numbers, counting from 0")
            for run in parse_runs(spec):
                if run in exclude:
                    raise ValueError(f"{where}: run {run} is also in another exclude_steps entry")
                exclude[run] = sorted(set(steps))
        pvs = {}
        for name, spec in doc["temperatures"].items():  # each becomes temperature_<name> on every series
            where = f"{origin['temperatures', name]}: temperatures.{name}"
            if not name.isidentifier() or name == "setpoint":
                raise ValueError(f"{where}: use a name like sample or mixing_chamber (setpoint is the heater's)")
            pv = spec if ":" in spec else f"{channels.LAKESHORE}{spec}_KELVIN"
            if pv in pvs:
                raise ValueError(f"{where} and temperatures.{pvs[pv]} both name {spec!r}")
            pvs[pv] = name
        groups = doc["groups"]
        cat = cls(raw=folder / doc.get("raw", "."), cache=_cache_paths(folder, doc.get("cache")), reduce=doc["reduce"],
                  windows=windows, exclude_steps=exclude, rois=rois,
                  groups=groups, samples=doc["samples"],
                  temperatures=doc["temperatures"],
                  geometry_ranges=geometry,
                  path=path, sha256=_digest(files, not path.is_dir()), commit=_git_commit(folder))
        for name, group in groups.items():  # fail on load, not halfway through a series
            where = f"{origin['groups', name]}: group {name!r}"
            if "runs" not in group:
                raise ValueError(f"{where} has no runs")
            if clash := sorted(k for k in cat.labels(name) if k == "group" or reserved(k)):
                raise ValueError(f"{where}: {clash} would replace coordinates the series makes itself; rename them, "
                                 f"e.g. to nominal_{clash[0]}")
            if "window" in group and group["window"] not in windows:
                raise ValueError(f"{where}: window = {group['window']!r} is not in [windows] "
                                 f"{sorted(windows) or '(none defined)'}")
            if "roi" not in group:  # a misspelt roi key would otherwise become a label, and sum the whole detector
                raise ValueError(f'{where} has no roi; name one, or write roi = "full" for the whole detector')
            try:
                for run in cat.runs(name):
                    cat.roi(name, run)
            except (KeyError, ValueError) as err:
                raise ValueError(f"{where}: {err.args[0]}") from None
        return cat

    def runs(self, group) -> list[int]:
        """Run numbers of a group, in catalogue order."""
        return parse_runs(self.groups[group]["runs"])

    def labels(self, group) -> dict:
        """A group's labels: every key except `runs`, `roi` and `window`."""
        return {k: v for k, v in self.groups[group].items() if k not in ("runs", "roi", "window")}

    def _window(self, groups, window, kwargs):
        """`(cutoff and upper_cutoff of the window, its name)` for a series of `groups`: `window` if given, else
        the groups' own, which must agree; `({}, None)` for `[reduce]`'s cutoffs."""
        if window is None:
            named = {self.groups[g].get("window") for g in groups} or {None}
            if len(named) > 1:
                raise ValueError(f"the groups use different windows {sorted(map(str, named))}; give window= "
                                 "to choose one")
            window = named.pop()
        if window is None:
            return {}, None
        if window not in self.windows:
            raise ValueError(f"window={window!r} is not in [windows] {sorted(self.windows) or '(none defined)'}")
        if given := sorted({"cutoff", "upper_cutoff"} & set(kwargs)):
            raise ValueError(f"window {window!r} sets the cutoffs; give {given} or a window, not both")
        lower, upper = self.windows[window]
        return {"cutoff": lower, "upper_cutoff": upper}, window

    def roi(self, group, run) -> ROI | None:
        """The ROI for `run` in `group`, or None for `roi = "full"` (the whole detector)."""
        spec = self.groups[group]["roi"]
        if spec == "full":
            return None
        if isinstance(spec, dict):
            names = [name for runs, name in spec.items() if run in parse_runs(runs)]
            if not names:
                raise KeyError(f"group {group!r} has no ROI for run {run}")
            spec = names[0]
        if spec not in self.rois:
            raise KeyError(f"group {group!r} uses ROI {spec!r}, which [rois] does not define")
        return self.rois[spec]

    def geometry(self, run) -> dict:
        """Calibration for `run`: keyword arguments for
        [`geometry_from_step`][cristallina_scipp.angles.geometry_from_step]."""
        for runs, params in self.geometry_ranges:
            if run in runs:
                return dict(params)
        raise KeyError(f"no [[geometry]] entry covers run {run}")

    def scan_path(self, run) -> Path:
        """Path of a run's `meta/scan.json`."""
        return self.raw / f"run{run:04}" / "meta" / "scan.json"

    def scan(self, run):
        """A run's `SFScanInfo`."""
        from sfdata import SFScanInfo

        return SFScanInfo(str(self.scan_path(run)))

    def stack(self, run, group=None, *, margin=0.3, detector=None, i0=None, window=None, **kwargs):
        """One run's detector images per step, `(step, y, x)`, to look at with
        [`plot_views`][cristallina_scipp.plot.plot_views] or `plopp.slicer`.

        Reduced as a series reduces it: the catalogue's `[reduce]` values, its caches and
        `[exclude_steps]`, and without the steps where the beam dropped.

        Args:
            run: The run number.
            group: Crop to this group's ROI for the run, grown by `margin` of its size on
                each side and cut at the detector's edge. By default, the whole detector.
            margin: Fraction of the ROI's width and height added on each side.
            window: A `[windows]` name; by default the group's, as for
                [`series`][cristallina_scipp.catalogue.Catalogue.series].
            detector, i0: Default to `channels.JF` and `channels.JF_I0`.
            **kwargs: Passed to [`reduce_scan`][cristallina_scipp.reduce_scan]; they win over `[reduce]`.
        """
        from .series import _reduce, _usable

        roi = None if group is None else self.roi(group, run)
        if roi is not None:
            dx, dy = round(margin * roi.width), round(margin * roi.height)
            roi = ROI(max(0, roi.left - dx), roi.right + dx, max(0, roi.bottom - dy), roi.top + dy, roi.name)
        cutoffs, _ = self._window([] if group is None else [group], window, kwargs)
        kwargs = {**self.reduce, "cache": self.cache, **cutoffs, **kwargs}
        stack, _ = _reduce(self.scan(run), run, detector or channels.JF, channels.JF_I0 if i0 is None else i0, roi,
                           kwargs, self.exclude_steps.get(run), clip_roi=True)
        if stack is None:
            raise ValueError(f"run {run} has no step with beam")
        return stack[_usable(stack, run)]

    def overview(self, runs=None):
        """[`run_overview`][cristallina_scipp.series.run_overview] of `raw`, with each run's group(s).

        `group` is empty for runs no group lists, which is what to look at
        when bringing the catalogue up to date; a run in two groups shows both,
        separated by "; ". Runs a group lists but `raw` lacks appear with status
        "not in raw".
        """
        from .series import run_overview

        table = run_overview(self.raw, runs, self.temperatures)
        groups = {}
        for name in self.groups:
            for run in self.runs(name):
                groups.setdefault(run, []).append(name)
        listed = set(groups) if runs is None else set(groups) & set(runs)
        for run in sorted(listed - set(table.index)):
            table.loc[run, "status"] = "not in raw"
        table["group"] = [("; ".join(groups.get(run, []))) for run in table.index]
        return table.sort_index()

    def series(self, groups, detector=None, i0=None, *, window=None, **kwargs):
        """[`run_series`][cristallina_scipp.series.run_series] over one group or several.

        Runs are taken in catalogue order, with each group's ROI and labels and
        the group name as a `group` label. A run listed in two of the groups is
        an error: it usually means two ranges overlap by one. The result's
        `settings` also record the catalogue file, the SHA-256 of its contents
        when loaded, and the group names, so a saved series says exactly which
        definitions produced it.

        Args:
            groups: A group name or a list of names, e.g. the groups of one
                field-angle series.
            detector, i0: Default to `channels.JF` and `channels.JF_I0`.
            window: A `[windows]` name, e.g. `"fluorescence"`: its cutoffs replace `[reduce]`'s. By
                default, the groups' `window`, which must be the same for all of them; `settings["window"]`
                records it.
            **kwargs: Passed to `run_series` (cutoffs, `photon_energy`, `n_edge`, ...); the
                catalogue's `[reduce]` values are used for those not given.
        """
        from . import channels
        from .series import run_series

        groups, scans, rois, labels = self._collect(groups)
        cutoffs, window = self._window(groups, window, kwargs)
        kwargs = {**self.reduce, "temperatures": self.temperatures, "cache": self.cache,
                  "exclude_steps": self.exclude_steps, **cutoffs, **kwargs}
        out = run_series(scans, detector or channels.JF, channels.JF_I0 if i0 is None else i0,
                         roi=rois, labels=labels, **kwargs)
        return self._field_angles(self._provenance(out, groups, window))

    def _collect(self, groups):
        groups = [groups] if isinstance(groups, str) else list(groups)
        scans, rois, labels, skipped = {}, {}, {}, {}
        for group in groups:
            for run in self.runs(group):
                if run in scans:
                    raise ValueError(f"run {run} is in group {group!r} and in {labels[run]['group']!r}")
                state = scan_state(self.scan_path(run))
                if state != "ok":
                    skipped.setdefault(state, []).append(run)
                    continue
                scans[run] = self.scan(run)
                rois[run] = self.roi(group, run)
                labels[run] = {"group": group, **self.labels(group)}
        for state, runs in skipped.items():  # live analysis: the newest run of a group is often still being taken
            warnings.warn(f"runs {runs} skipped: {state}", stacklevel=3)
        if not scans:
            raise ValueError(f"no complete run in {', '.join(map(repr, groups))}")
        return groups, scans, rois, labels

    def _provenance(self, out, groups, window=None):
        out["settings"]["catalogue"] = str(self.path or "")
        out["settings"]["catalogue_sha256"] = self.sha256 or ""
        out["settings"]["catalogue_commit"] = self.commit
        out["settings"]["groups"] = ", ".join(groups)
        if window is not None:
            out["settings"]["window"] = window
        return out

    def sample_of(self, run):
        """The `sample` label of the group(s) listing `run`; an error unless there is exactly one."""
        names = {self.groups[g].get("sample") for g in self.groups if run in self.runs(g)} - {None}
        if len(names) != 1:
            raise ValueError(f"run {run}: its groups name {len(names)} samples; need exactly one `sample` label")
        return names.pop()

    def _field_angles(self, out):
        """Add field_angle and field_tilt when the series' samples give their field axes."""
        from .series import add_field_angles

        runs = out["summary"].coords["run"].values
        names = [{self.groups[g].get("sample") for g in self.groups if run in self.runs(g)} - {None} for run in runs]
        names = [n.pop() if len(n) == 1 else None for n in names]
        specs = [self.samples.get(n, {}) for n in names]
        given = ["field_angle_zero" in s for s in specs]
        if not any(given):
            return out
        if not all(given):
            missing = sorted({str(n) for n, g in zip(names, given) if not g})
            raise ValueError(f"samples {missing} give no field_angle_zero, but others in this series do")
        missing = sorted({str(n) for n, s in zip(names, specs) if "field_angle_90" not in s})
        if missing:
            raise ValueError(f"samples {missing} give field_angle_zero but no field_angle_90")
        return add_field_angles(out, [s["field_angle_zero"] for s in specs], [s["field_angle_90"] for s in specs])

    def sample(self, name):
        """A `cristallina.rsm.Sample` from `[samples."name"]` (needs the `[rsm]` extra).

        The section holds the `Sample` arguments: `lattice` (`{a, b, c, alp,
        bet, gam}`, nm and degrees), `surface_normal` (default `[0, 0, 1]`) and
        the mounting offsets `alpha0`, `ov0`, `chi0` (degrees), plus `offset`,
        added to the rocking readback to give `alpha`. A remounted sample is a
        new entry. Optional `field_angle_zero` and `field_angle_90` are the
        field directions, in the magnet's own x, y, z frame, at which the
        field angle is 0° and +90°; series of the sample's runs then get
        `field_angle` and `field_tilt` coordinates (see
        [`add_field_angles`][cristallina_scipp.series.add_field_angles]).
        """
        import numpy as np
        from cristallina import rsm as crsm

        if name not in self.samples:
            raise KeyError(f"sample {name!r} is not in [samples]")
        spec = self.samples[name]
        return crsm.Sample(dict(spec["lattice"]), name, surface_normal=np.array(spec.get("surface_normal", [0, 0, 1])),
                           alpha0=spec.get("alpha0", 0), ov0=spec.get("ov0", 0), chi0=spec.get("chi0", 0))

    def detector(self, run, size=(1030, 1614)):
        """A `cristallina.rsm.Detector` for `run`, at its arm angle, from `[[geometry]]` and the run's first step.

        Distance, direct-beam pixel and 2θ come from
        [`geometry_from_step`][cristallina_scipp.angles.geometry_from_step]
        with the catalogue's calibration for that run; `size` is the full
        detector in pixels (columns, rows), the Jungfrau 1.5M by default.
        """
        from cristallina import rsm as crsm

        from .angles import geometry_from_step
        from .load import _open

        with _open(self.scan(run), 0) as step:
            g = geometry_from_step(step, **self.geometry(run))
        det = crsm.Detector(R_m=g["distance"], px_size_um=g["pixel_size"] * 1e6, center_pixel=(g["x0"], g["y0"]),
                            detector_size_px=tuple(size))
        det.move_angles(gamma=g["two_theta"])
        return det

    def to_q(self, run, stack, reflection, toward=(0, 0, 1)):
        """Add `h`, `k`, `l` and the local `strain`, `tilt_1`, `tilt_2` around `reflection` to a run's stack.

        The sample is the one named by the `sample` label of the run's group
        (see [`sample`][cristallina_scipp.catalogue.Catalogue.sample]); the
        detector comes from [`detector`][cristallina_scipp.catalogue.Catalogue.detector];
        the energy is the run's monochromator readback.
        """
        from .rsm import local_coords, pixel_hkl
        from .series import run_metadata

        name = self.sample_of(run)
        energy = run_metadata(self.scan(run), steps=(0,))["mono_energy"].to(unit="eV").value
        sample = self.sample(name)
        hkl = pixel_hkl(stack, sample, self.detector(run), energy, offset=self.samples[name].get("offset", 0.0))
        return local_coords(hkl, reflection, sample.sample_dict, toward=toward)

    def split_series(self, groups, reflection=None, *, toward=(0, 0, 1), axis="x", bins=None, shape="voigt",
                     detector=None, i0=None, window=None, **kwargs):
        """[`split_series`][cristallina_scipp.series.split_series] over catalogue groups.

        Without `reflection`, each run's detector projection along `axis` is
        fitted. With `reflection` (e.g. `(2, 0, 0)`), each run is mapped to
        strain and tilts around it with the catalogue's `[samples]` and
        `[[geometry]]` (see [`to_q`][cristallina_scipp.catalogue.Catalogue.to_q])
        and fitted in reciprocal space. `settings` record the catalogue, as for
        [`series`][cristallina_scipp.catalogue.Catalogue.series], and the reflection; `window` is as there.
        """
        from . import channels
        from .series import split_series

        groups, scans, rois, labels = self._collect(groups)
        to_q = None if reflection is None else (lambda run, stack: self.to_q(run, stack, reflection, toward))
        cutoffs, window = self._window(groups, window, kwargs)
        kwargs = {**self.reduce, "temperatures": self.temperatures, "cache": self.cache,
                  "exclude_steps": self.exclude_steps, **cutoffs, **kwargs}
        out = split_series(scans, detector or channels.JF, channels.JF_I0 if i0 is None else i0, roi=rois,
                           labels=labels, axis=axis, to_q=to_q, bins=bins, shape=shape, **kwargs)
        if reflection is not None:
            out["settings"]["reflection"] = " ".join(str(i) for i in reflection)
            out["settings"]["toward"] = " ".join(str(i) for i in toward)
        return self._field_angles(self._provenance(out, groups, window))


def check(path, raw=True) -> tuple[list[str], list[str]]:
    """Errors (the catalogue does not load) and warnings (it loads, but something looks wrong).

    Warnings: runs listed in two groups; groups naming a `sample` that
    `[samples]` does not define (when it defines any); runs no `[[geometry]]`
    entry covers (when there are any); and, with `raw`, runs a group lists
    that the raw folder does not have (yet), or a raw folder that does not exist.
    """
    try:
        cat = Catalogue.load(path)
    except (ValueError, KeyError, TypeError) as err:
        return [f"{type(err).__name__}: {err}"], []
    warnings, seen = [], {}
    for group in cat.groups:
        for run in cat.runs(group):
            if run in seen:
                warnings.append(f"run {run} is in groups {seen[run]!r} and {group!r}")
            seen.setdefault(run, group)
    if cat.samples:
        for group, spec in cat.groups.items():
            if "sample" in spec and str(spec["sample"]) not in cat.samples:
                warnings.append(f"group {group!r} names sample {spec['sample']!r}, which [samples] does not define")
    if cat.geometry_ranges:
        covered = set().union(*(runs for runs, _ in cat.geometry_ranges))
        uncovered = sorted(set(seen) - covered)
        if uncovered:
            warnings.append(f"{len(uncovered)} listed run(s) have no [[geometry]] entry: "
                            f"{uncovered[:10]}{' ...' if len(uncovered) > 10 else ''}")
    if raw and not cat.raw.is_dir():
        warnings.append(f"raw folder {cat.raw} does not exist; the runs were not looked for")
    elif raw:
        missing = sorted(r for r in seen if not (cat.raw / f"run{r:04}").exists())
        if missing:
            warnings.append(f"{len(missing)} listed run(s) not in {cat.raw}: {missing[:10]}{' ...' if len(missing) > 10 else ''}")
    return [], warnings


PRE_RECEIVE = """#!/bin/sh
# Refuse a push whose catalogue does not load (installed by cristallina-catalogue setup).
zero=0000000000000000000000000000000000000000
while read old new ref; do
  [ "$new" = "$zero" ] && continue
  [ -x "{python}" ] || {{ echo "push refused: the catalogue check needs {python}, which this account cannot run;" \
    "rerun cristallina-catalogue setup --python with an interpreter everyone can use"; exit 1; }}
  tmp=$(mktemp -d) || exit 1
  git archive "$new" | tar -x -C "$tmp"
  "{python}" -m cristallina_scipp.catalogue check --no-raw "$tmp"
  status=$?
  rm -rf "$tmp"
  [ $status -eq 0 ] || {{ echo "push refused: the catalogue does not load (see above)"; exit 1; }}
done
"""

POST_RECEIVE = """#!/bin/sh
# Update the read-only checkout that notebooks load (installed by cristallina-catalogue setup).
# The push is already accepted; if the update fails, say so to the pusher (stderr reaches them), since
# notebooks would otherwise keep loading the old catalogue without a word.
unset GIT_DIR GIT_WORK_TREE
if out=$(cd "{deploy}" 2>&1 && git -c safe.directory='*' pull -q --ff-only origin main 2>&1); then
  cd "{deploy}" && chmod a-w -- *.toml 2>/dev/null
else
  echo "WARNING: your push is in, but {deploy}, which notebooks load, was NOT updated:" >&2
  echo "$out" >&2
  echo "Fix it with: git -C {deploy} pull --ff-only origin main" >&2
fi
exit 0
"""

STARTER = """# Run catalogue. Edit in your own clone, then commit and push; see the cristallina-scipp how-to.
raw = "../../raw"   # relative to this folder: <pgroup>/work/catalogue -> <pgroup>/raw

[rois]

[groups]
"""


def _git(*args, cwd=None):
    import os

    env = dict(os.environ)
    ident = subprocess.run(["git", "config", "user.email"], capture_output=True, text=True, cwd=cwd).stdout.strip()
    extra = [] if ident else ["-c", f"user.name={env.get('USER', 'catalogue')}", "-c",
                              f"user.email={env.get('USER', 'catalogue')}@localhost"]
    return subprocess.run(["git", "-c", "safe.directory=*", *extra, *args], cwd=cwd, check=True,
                          capture_output=True, text=True).stdout


def setup(work, source=None, python=None) -> Path:
    """Create a shared catalogue repository in `work` and the checkout notebooks load.

    Makes `work/catalogue.git`, a bare repository writable by the group, with
    two hooks: `pre-receive` refuses a push whose catalogue does not load,
    and `post-receive` updates `work/catalogue`, a read-only checkout of
    `main`. Everyone clones the repository, edits, commits and pushes;
    notebooks load `work/catalogue`, and saved series record its commit.

    Args:
        work: The experiment's shared folder, e.g. `/sf/cristallina/data/p2xxxx/work`.
        source: An existing catalogue file or folder to start from; a starter file otherwise.
        python: The interpreter the hook runs the check with, by default this one.
            Every member's push runs it, so it must be one they can all execute,
            with cristallina-scipp installed: a shared environment, not a
            private virtual environment.

    Returns:
        The path of the checkout to load.
    """
    import os
    import shutil
    import sys
    import tempfile

    python = str(Path(python or sys.executable).absolute())
    try:
        check_import = subprocess.run([python, "-c", "import cristallina_scipp"], capture_output=True, text=True)
        problem = (check_import.stderr.strip() or f"exit status {check_import.returncode}") \
            if check_import.returncode else ""
    except OSError as err:
        problem = str(err)
    if problem:
        raise ValueError(f"{python} cannot import cristallina_scipp, so the hook could not check pushes: {problem}")
    work = Path(work).resolve()
    bare, deploy = work / "catalogue.git", work / "catalogue"
    for p in (bare, deploy):
        if p.exists():
            raise FileExistsError(f"{p} exists; refusing to overwrite it")
    _git("init", "-q", "--bare", "--shared=group", "-b", "main", str(bare))
    hooks = {"pre-receive": PRE_RECEIVE.format(python=python),
             "post-receive": POST_RECEIVE.format(deploy=deploy)}
    for name, text in hooks.items():
        (bare / "hooks" / name).write_text(text)
        (bare / "hooks" / name).chmod(0o775)
    with tempfile.TemporaryDirectory() as tmp:
        clone = Path(tmp) / "clone"
        _git("clone", "-q", str(bare), str(clone))
        if source is None:
            (clone / "catalogue.toml").write_text(STARTER)
        else:
            for f in _files(Path(source).resolve()):
                shutil.copy(f, clone / f.name)
        _git("add", ".", cwd=clone)
        _git("commit", "-q", "-m", "Start the run catalogue", cwd=clone)
        _git("push", "-q", "origin", "HEAD:main", cwd=clone)  # the pre-receive hook checks it
    _git("clone", "-q", str(bare), str(deploy))
    _git("config", "core.sharedRepository", "group", cwd=deploy)
    for root, dirs, files in os.walk(deploy):
        for d in dirs:
            os.chmod(Path(root) / d, 0o2775)  # group-writable, new files inherit the group
        for f in files:
            mode = 0o444 if f.endswith(".toml") and Path(root) == deploy else 0o664
            os.chmod(Path(root) / f, mode)
    os.chmod(deploy, 0o2775)
    return deploy


def main(argv=None):
    """`cristallina-catalogue check PATH`, `cristallina-catalogue setup WORK [--from FILE] [--python PYTHON]` or
    `cristallina-catalogue import-pgroup NAME [--reduced FOLDER]`."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(prog="cristallina-catalogue", description="Check or share a run catalogue.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_check = sub.add_parser("check", help="load a catalogue file or folder and report problems")
    p_check.add_argument("path")
    p_check.add_argument("--no-raw", action="store_true", help="do not look for the runs in the raw folder")
    p_setup = sub.add_parser("setup", help="create a shared git repository and read-only checkout in WORK")
    p_setup.add_argument("work")
    p_setup.add_argument("--from", dest="source", help="catalogue file or folder to start from")
    p_setup.add_argument("--python", help="interpreter the hook checks pushes with, one every member can run "
                                          "(default: this one)")
    p_import = sub.add_parser("import-pgroup", help="print a catalogue file from the beamline's pgroup module")
    p_import.add_argument("name", help="the module's name, e.g. p2xxxx")
    p_import.add_argument("--path", help="folder holding the module, if it isn't installed (e.g. .../pgroup_module/src)")
    p_import.add_argument("--reduced", help="our reduced cache folder (default: <pgroup>/work/reduced)")
    args = parser.parse_args(argv)
    if args.command == "import-pgroup":
        from .pgroup import catalogue_toml

        if args.path:
            sys.path.insert(0, args.path)
        print(catalogue_toml(args.name, reduced=args.reduced))
        return 0
    if args.command == "check":
        errors, warnings = check(args.path, raw=not args.no_raw)
        for line in errors:
            print("error:", line)
        for line in warnings:
            print("warning:", line)
        if not errors:
            print(f"ok: {args.path}")
        return 1 if errors else 0
    deploy = setup(args.work, args.source, args.python)
    print(f"checked by:  {args.python or sys.executable}")
    print(f"clone with:  git clone {deploy.parent / 'catalogue.git'}\nload with:   Catalogue.load({str(deploy)!r})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
