"""Regenerate notebooks/experiment_template.ipynb (outputs cleared: it is meant to be copied and run on real data).

Usage: python tools/make_template_notebook.py [output path]
"""
import sys

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md(r"""
# Experiment analysis template

One notebook per analysis, all starting from the experiment's shared run catalogue:

1. **Overview**: every run in the raw folder, what it scanned, and which catalogue group it belongs to.
2. **Energy series**: integrated intensity per run across the edge, with propagated errors.
3. **Corrections**: absorption (from a fluorescence energy scan) and, if needed, transmission, each recorded.
4. **Field series**: peak position against field, for one or more field directions.
5. **Temperature**: what the chosen thermometer read during each run of those series.
6. **Saved results**: what a saved series records about how it was made.

Copy this notebook to your own folder and edit only the configuration cell. Every section after the setup cells runs on
its own, in any order: series are computed once and reused, and each section saves what it produces. After editing
the catalogue, rerun the setup cell to pick up the change. If a step needs different code, change it
in cristallina-scipp (or open an issue) rather than in the copy, so everyone gets the fix.

Dry run without data: `CRISTALLINA_SYNTHETIC=1 jupyter lab experiment_template.ipynb` writes a small synthetic
experiment to a temporary folder and uses it instead.
""")

md("## Configuration")

code(r"""
import os
from pathlib import Path

PGROUP = "p2xxxx"
DATA_ROOT = Path(os.environ.get("CRISTALLINA_DATA", "/sf/cristallina/data"))
CATALOGUE = DATA_ROOT / PGROUP / "work" / "catalogue"           # shared checkout (cristallina-catalogue setup)
RESULTS = DATA_ROOT / PGROUP / "work" / "results" / os.environ.get("USER", "me")

# One set of reduction settings for every series that ends up on the same plot. To read from the catalogue's
# cache, use cutoffs it holds (see the comments import-pgroup writes, and docs how-to/fast-series). If the catalogue
# has a [reduce] table, every series already uses it: remove these keys here to use the catalogue's.
REDUCE = dict(
    cutoff=7.0,           # keV: pixel values below are not Bragg photons
    i0_cutoff=2.5,        # keV: the same for the JF I0 detector
    photon_energy=7.511,  # keV: converts to photon counts with Poisson errors
)

ENERGY_GROUP = "energy 0T"                     # catalogue group(s) of the energy series
ENERGY_COORD = "photon_energy"                 # which energy the fluorescence scan's readback follows
FIELD_GROUPS = ["field 0deg", "field 15deg"]   # groups combined in the field series
FIELD_DIRECTION = (0, 0, 1)   # x axis of the field series: B along this direction (magnet x, y, z), signed
TEMPERATURE = None   # thermometer, e.g. "temperature_sample"; None: the catalogue's first [temperatures] name, else temperature_A
TEMPERATURE_TOLERANCE = 0.005   # K, absolute: flag runs whose temperature moved more; set it for the range you measure in
FLUORESCENCE = dict(
    run=45,               # energy scan across the edge, same sample and geometry if possible
    cutoff=5.5, upper_cutoff=6.8,  # keV: the fluorescence window
    i0_cutoff=2.5,
    photon_energy=6.4,    # keV: the emission line, for counts with errors
)

SYNTHETIC = os.environ.get("CRISTALLINA_SYNTHETIC") == "1"
""")

code(r"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipp as sc

import cristallina_scipp as cs
from cristallina_scipp import channels
from cristallina_scipp.corrections import correct_absorption, correct_transmission, fluorescence_yield

import functools

print("cristallina-scipp", cs.__version__)  # recorded in every saved series too

if SYNTHETIC:
    import tempfile

    from cristallina_scipp import testing

    work = Path(tempfile.mkdtemp())
    CATALOGUE = testing.example_experiment(work)
    RESULTS = work / "results"
    print("SYNTHETIC DATA in", work)

pd.set_option("display.max_rows", 500)
cat = cs.Catalogue.load(CATALOGUE)
print(f"{cat.path}\nraw data: {cat.raw}\ngroups: {', '.join(cat.groups)}")

if TEMPERATURE is None:  # a channel the catalogue names is stored under that name only
    TEMPERATURE = "temperature_" + next(iter(cat.temperatures), "A")
print("thermometer:", TEMPERATURE)

missing = [g for g in (ENERGY_GROUP, *FIELD_GROUPS) if g not in cat.groups]
if missing:
    raise KeyError(f"configured groups {missing} are not in the catalogue, which has: {', '.join(cat.groups)}")
if (state := cs.scan_state(cat.scan_path(FLUORESCENCE["run"]))) != "ok":
    raise ValueError(f"fluorescence run {FLUORESCENCE['run']}: {state}")


@functools.cache  # each series is reduced once per catalogue load, whichever section asks first
def series(*groups):
    return cat.series(list(groups), **REDUCE)


def result_path(name):
    return RESULTS / (name.replace(" ", "_").replace("+", "and") + ".h5")


def save(name, result):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = result_path(name)
    result.save_hdf5(path)
    print("saved", path)
    return path
""")

md(r"""
## 1. Run overview

One row per run folder. `group` is empty for runs no catalogue group lists: during the beamtime, that is the list of
runs still to describe. With hundreds of runs, pass a range to look at the latest only, e.g.
`cat.overview(runs=range(300, 400))`. `status` flags runs still being written (`no scan.json`), runs a group lists that are not in
the raw folder, and runs whose files lack expected PVs.
""")

code(r"""
overview = cat.overview()  # or cat.overview(runs=range(first, last + 1))
columns = ["status", "scanned", "unit", "start", "stop", "steps", "photon_energy", "field_norm", "transmission", TEMPERATURE,
           "group"]
overview[[c for c in columns if c in overview]]
""")

code(r"""
print("not in any group:", overview.index[overview["group"] == ""].tolist())
print("in two groups:   ", overview.index[overview["group"].str.contains(";")].tolist())
print("not ok:          ", overview.loc[overview["status"] != "ok", "status"].to_dict())
""")

md(r"""
## 2. Energy series

Each run is reduced to its ROI curve, normalised by I0 per step, and measured three ways: a background-subtracted
`integral` (no clipping), a one-peak fit (`center`, `fwhm`, `height`, `area`) and moments. Look at the run curves
before trusting the numbers.
""")

code(r"""
energy = series(ENERGY_GROUP)
summary = energy["summary"]

fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
for run, curve in energy["curves"].items():
    axs[0].plot(curve.coords["readback"].values, curve.values, ".-", lw=0.8, label=run)
axs[0].set(xlabel=f"readback [{curve.coords['readback'].unit}]", ylabel=f"counts per I0 {energy['settings']['i0_unit']}",
           title="run curves")
axs[0].legend(fontsize="small", ncols=2, title="run")
e = summary.coords[ENERGY_COORD]
for name, marker in (("integral", "o"), ("area", "v")):
    axs[1].errorbar(e.values, summary[name].values, yerr=np.sqrt(summary[name].variances), fmt=marker,
                    label={"integral": "integral", "area": "fit area"}[name])
axs[1].set(xlabel=f"{ENERGY_COORD} [{e.unit}]", ylabel="integrated intensity", title=ENERGY_GROUP)
axs[1].legend();
""")

md(r"""
## 3. Corrections

**Absorption.** For a thick crystal in reflection the intensity goes as |F|²/μ(E), so every reflection weakens above
the edge. `correct_absorption` multiplies by the fluorescence yield y(E)/y(E_ref), with the reference at the low end of
the fluorescence scan. Check the yield curve first: its noise goes into every corrected point.

**Transmission.** Normalising by the JF I0 detector already includes both attenuators; a gas-monitor or PBPS149
normalisation does not, and `correct_transmission` divides by the attenuators after that monitor.
""")

code(r"""
energy = series(ENERGY_GROUP)
fluo_settings = {k: v for k, v in FLUORESCENCE.items() if k != "run"}
fluorescence = fluorescence_yield(cat.scan(FLUORESCENCE["run"]), **fluo_settings)
corrected = correct_absorption(energy, fluorescence, coord=ENERGY_COORD)
if energy["settings"]["i0"] != channels.JF_I0:
    corrected = correct_transmission(corrected)
print("corrections:", corrected["settings"]["corrections"])
save(ENERGY_GROUP + " corrected", corrected)

fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
x = fluorescence.coords["readback"]
axs[0].errorbar(x.values, fluorescence.values, yerr=np.sqrt(fluorescence.variances), fmt=".", color="C2")
axs[0].set(xlabel=f"readback [{x.unit}]", ylabel="fluorescence per I0", title=f"fluorescence yield, run {FLUORESCENCE['run']}")
for result, label, marker in ((energy, "measured", "o"), (corrected, "corrected", "s")):
    s = result["summary"]["integral"]
    e = result["summary"].coords[ENERGY_COORD]
    axs[1].errorbar(e.values, s.values, yerr=np.sqrt(s.variances), fmt=marker + "-", label=label)
axs[1].set(xlabel=f"{ENERGY_COORD} [{e.unit}]", ylabel="integrated intensity", title=ENERGY_GROUP)
axs[1].legend();
""")

md(r"""
## 4. Field series

Several groups combine into one series; each run keeps its group's labels (here `field_angle`), and a run listed in
two of the groups is an error. The field is the measured B, a vector in the magnet's frame; the plot uses its
component along `FIELD_DIRECTION`, which keeps the sign, and the saved series records that direction. When the
catalogue's samples give `field_angle_zero`, the series already has the field along it as `field_along_zero`.
""")

code(r"""
field = series(*FIELD_GROUPS)
fs = field["summary"]
n = sc.vector(FIELD_DIRECTION) / sc.norm(sc.vector(FIELD_DIRECTION))
fs.coords["field_along"] = sc.dot(fs.coords["field"], n)  # field is B, a vector in the magnet's frame
field["settings"]["field_along"] = " ".join(f"{x:g}" for x in FIELD_DIRECTION)  # saved with the series
save(" + ".join(FIELD_GROUPS), field)

fig, ax = plt.subplots(figsize=(6, 3.8), layout="constrained")
for group in FIELD_GROUPS:
    one = fs[fs.coords["group"] == sc.scalar(group, unit=None)]
    ax.errorbar(one.coords["field_along"].values, one["center"].values, yerr=np.sqrt(one["center"].variances),
                fmt="o-", label=group)
ax.set(xlabel=f"B along {FIELD_DIRECTION} [{fs.coords['field_along'].unit}]", ylabel=f"fitted centre [{fs['center'].unit}]",
       title="peak position")
ax.legend();
""")

md(r"""
## 5. Temperature

Every value read from the runs is kept at each step. `series["readings"]` holds its mean, standard deviation, minimum
and maximum per run, and the summary's coordinate is the mean. Here: the chosen thermometer's range during each run,
and the runs where it moved by more than the tolerance (taken while still settling, or heated by the beam).
""")

code(r"""
fig, ax = plt.subplots(figsize=(6, 3.8), layout="constrained")
for name, result in ((ENERGY_GROUP, series(ENERGY_GROUP)), (" + ".join(FIELD_GROUPS), series(*FIELD_GROUPS))):
    if TEMPERATURE not in result["readings"]:
        raise KeyError(f"{TEMPERATURE} is not among this series' thermometers: "
                       f"{', '.join(k for k in result['readings'] if k.startswith('temperature_'))}")
    stats = result["readings"][TEMPERATURE]
    lo, mid, hi = (stats["statistic", sc.scalar(s)].values for s in ("min", "mean", "max"))
    ax.errorbar(stats.coords["run"].values, mid, yerr=[mid - lo, hi - mid], fmt="o", capsize=3, label=name)
    moved = stats.coords["run"].values[hi - lo > TEMPERATURE_TOLERANCE]
    print(f"{name}: {TEMPERATURE} moved by more than {TEMPERATURE_TOLERANCE} K in runs {moved.tolist()}")
ax.set(xlabel="run", ylabel=f"{TEMPERATURE} [{stats.unit}]", title="temperature during each run (mean, min to max)")
ax.legend();
""")

md(r"""
## 6. Saved results

Sections 3 and 4 each save one HDF5 file per series to `RESULTS`. A file holds the summary, every run's curve, and
the settings: cutoffs, I0, corrections, the package version, and the catalogue with a SHA-256 of its contents. Share these files rather than CSVs; anyone can reload one
with `scipp.io.load_hdf5` and see how each number was obtained.
""")

code(r"""
print("\n".join(map(str, sorted(RESULTS.glob("*.h5")))))
back = sc.io.load_hdf5(result_path(ENERGY_GROUP + " corrected"))  # written by section 3
for key in ("groups", "catalogue_commit", "catalogue_sha256", "corrections", "i0", "cutoff", "cristallina_scipp", "created"):
    value = back["settings"][key]
    print(f"{key}: {value.value} {value.unit}" if isinstance(value, sc.Variable) else f"{key}: {value}")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, sys.argv[1] if len(sys.argv) > 1 else "notebooks/experiment_template.ipynb")
