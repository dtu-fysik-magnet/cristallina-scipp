"""A catalogue file from the beamline's pgroup module (`work/code/pgroup_module/src/<pgroup>`).

The beamline notebooks import a per-experiment module, e.g. `import p2xxxx as pg`, that holds the experiment's ROIs
(`pg.rois.S8.peak_060_top`), cutoffs (`pg.parameters`) and the butler's jobs (`pg.processors.SCHEDULED_JOBS`).
`catalogue_toml` translates what a catalogue can use into a catalogue file, so both read the same definitions:

    cristallina-catalogue import-pgroup p2xxxx > catalogue/00-pgroup.toml

Run it again whenever the module changes; keep groups in other files of the catalogue folder. Run groups are not in
the module (they live in its notebooks), so they still have to be written.
"""

import importlib
import re
from collections import defaultdict
from datetime import date
from pathlib import Path
from types import ModuleType, SimpleNamespace

DATA_ROOT = Path("/sf/cristallina/data")
_KELVIN = re.compile(r"""DIL-LS1:(\w+)_KELVIN|DIL_TEMP_LS_CH(\w+)""")  # a literal PV, or a cristallina.channels name


def _rois(module):
    """`{name: roi}` of every ROI-like object in `module`, top level or one namespace down, named as notebooks
    type them (`S8.peak_060_top`)."""
    is_roi = lambda obj: all(hasattr(obj, k) for k in ("left", "right", "bottom", "top"))  # noqa: E731
    found = {}
    for name, obj in vars(module).items():
        if name.startswith("_"):
            continue
        if is_roi(obj) and not isinstance(obj, type):
            found[name] = obj
        elif isinstance(obj, SimpleNamespace):
            found |= {f"{name}.{k}": v for k, v in vars(obj).items() if is_roi(v)}
    return found


def _ranges(runs):
    """Sorted run numbers as a catalogue run string, e.g. `"18-31, 45-47"`."""
    runs, parts = sorted(set(runs)), []
    for run in runs:
        if parts and run == parts[-1][1] + 1:
            parts[-1][1] = run
        else:
            parts.append([run, run])
    return ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in parts)


def _optional(package, name):
    """`package.name`, or None if the module isn't there or fails to import (e.g. without the beamline stack)."""
    try:
        return importlib.import_module(f"{package.__name__}.{name}")
    except Exception:  # noqa: BLE001 - any failure means: not available here
        return None


def catalogue_toml(package, reduced=None, data_root=DATA_ROOT) -> str:
    """A catalogue file's text from a pgroup module (imported, or its name).

    It holds `raw`, `cache` (our reduced folder, then the butler's), `[rois]` and `[windows]`: the module's default
    Bragg cutoff as `bragg`, its fluorescence window as `fluorescence`, and the cutoff above that window, as the
    butler's `bragg_cutoff_fluorescence` job uses it. The parameters, the butler's jobs and the thermometers the
    module reads come as comments. `reduced` defaults to `<data_root>/<pgroup>/work/reduced`.
    """
    pkg = importlib.import_module(package) if isinstance(package, str) else package
    pgroup = getattr(pkg, "pgroup", pkg.__name__)
    work = Path(data_root) / pgroup / "work"
    reduced = Path(reduced) if reduced else work / "reduced"
    lines = [f"# Generated from the pgroup module {pkg.__name__} ({Path(pkg.__file__).parent}) on {date.today()}",
             "# by `cristallina-catalogue import-pgroup`. Regenerate it after the module changes, instead of editing;",
             "# write groups in another file of this folder.",
             "",
             f'raw = "{Path(data_root) / pgroup / "raw"}"',
             f'cache = ["{reduced}", "{work / "cachedir"}"]  # ours first, then the butler\'s',
             ""]

    rois = _optional(pkg, "rois")
    lines.append("[rois]")
    for name, r in (_rois(rois) if isinstance(rois, ModuleType) else {}).items():
        note = f"  # {r.name}" if getattr(r, "name", None) else ""
        lines.append(f'"{name}" = {{ left = {r.left}, right = {r.right}, bottom = {r.bottom}, top = {r.top} }}{note}')
    lines.append("")

    windows = {}
    params = _optional(pkg, "parameters")
    if params is not None:
        lines.append(f"# {pkg.__name__}.parameters (the windows are in [windows] below):")
        for name, value in vars(params).items():
            if isinstance(value, defaultdict):  # a default with per-run exceptions
                special = ", ".join(f"run {k}: {v}" for k, v in sorted(value.items())) or "none"
                lines.append(f"#   {name} = {value.default_factory()} keV, except {special}")
            elif not name.startswith("_") and (value is None or isinstance(value, (int, float))):
                lines.append(f"#   {name} = {value}")
        lower = getattr(params, "lower_cutoff_threshold", None)
        upper = getattr(params, "upper_cutoff_threshold", None)
        if isinstance(lower, defaultdict):
            hi = upper.default_factory() if isinstance(upper, defaultdict) else None
            windows["bragg"] = (lower.default_factory(), hi)
        fluo = (getattr(params, "FLUORESCENCE_LOWER_CUTOFF_KEV", None), getattr(params, "FLUORESCENCE_UPPER_CUTOFF_KEV", None))
        if fluo[0] is not None:
            windows["fluorescence"] = fluo
        if fluo[1] is not None:  # the butler's bragg_cutoff_fluorescence: one fluorescence photon is cut
            windows["bragg_cutoff_fluorescence"] = (fluo[1], None)
        lines.append("")

    jobs = getattr(_optional(pkg, "processors"), "SCHEDULED_JOBS", None)
    if jobs:
        lines.append(f"# {pkg.__name__}.processors.SCHEDULED_JOBS, the butler's jobs per run:")
        lines += [f"#   {job}: {'every run' if runs is None else _ranges(runs)}" for job, runs in jobs.items()]
        lines.append("")

    if windows:
        lines += ["# Energy windows (keV, lower and optional upper cutoff). A group's `window = \"name\"` picks one for its",
                  "# series; autoreduce stores a sum for each, all in one pass over the frames, e.g. for a group:",
                  "#   python -m cristallina_scipp.autoreduce --catalogue <this folder> --group <name> "
                  "--i0-cutoffs 2 2.5 [--slurm]",
                  "[windows]",
                  *(f"{w} = [{lo}" + (f", {hi}]" if hi is not None else "]") for w, (lo, hi) in windows.items()),
                  ""]

    sources = "\n".join(p.read_text(errors="replace") for p in Path(pkg.__file__).parent.glob("*.py"))
    channels = sorted({a or b for a, b in _KELVIN.findall(sources)})
    if channels:
        lines += [f"# Thermometers {pkg.__name__} reads: {', '.join(channels)}. Name the ones that matter (ask which is",
                  "# on the sample); unnamed ones still appear as temperature_<channel>:",
                  "# [temperatures]",
                  *(f'# name = "{c}"' for c in channels),
                  ""]
    return "\n".join(lines)
