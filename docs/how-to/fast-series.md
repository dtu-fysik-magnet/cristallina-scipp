# Fast series at the beamline

A series read from the raw files decompresses and converts every Jungfrau frame of every step: minutes per run.
Most of that work can be done once per run, as soon as it is measured, and reused by every series afterwards.
On four Bragg runs (262 steps) during a beamtime:

| read from                                 | series time |
|-------------------------------------------|-------------|
| raw files, 20 pulses per step             | 170 s       |
| the butler's cache                        | 45 s        |
| our own cache                             | 3.3 s       |

Both caches use every pulse of a step.

## Start from the beamline's pgroup module

The beamline notebooks import a per-experiment module, `work/code/pgroup_module/src/<pgroup>`, with the
experiment's ROIs and cutoffs. Turn it into a catalogue file, in the beamline's Python environment on Ra:

```sh
cristallina-catalogue import-pgroup p2xxxx > catalogue/00-pgroup.toml
# if the module isn't installed in this environment:
cristallina-catalogue import-pgroup p2xxxx --path /sf/cristallina/data/p2xxxx/work/code/pgroup_module/src
```

The file holds:

- `raw`;
- `cache`, listing our folder first and then the butler's;
- the module's ROIs, named as its notebooks write them (`pg.rois.S8.peak_060_top` becomes `"S8.peak_060_top"`).

As comments, it also records:

- the module's cutoffs;
- which runs the butler reduces with which job;
- the thermometers its notebooks read;
- the `autoreduce` command that reduces the same energy windows.

Run groups are defined in the notebooks, not the module, so add them in another file of the same folder (see
[the catalogue](catalogue.md)). Generate the file again whenever the module changes, rather than editing it.

## The two caches

A catalogue's `cache` lists folders to read before the raw files. For each step, a series takes the first that
holds it with the series' settings:

```toml
cache = ["/sf/cristallina/data/p2xxxx/work/reduced", "/sf/cristallina/data/p2xxxx/work/cachedir"]
```

- **The butler's cache** (`work/cachedir`): minibutler runs `calculate_JF_stacks` on each new run, and
  [`ButlerCache`][cristallina_scipp.cache.ButlerCache] reads its per-step results. A step is read from there only if
  the series asks for exactly the cutoff the butler used. The series' I0 cutoff must be at or above the butler's
  (2 keV). Where I0 missed a pulse the detector recorded, the butler's detector sum keeps that pulse.
- **Our own cache** (`work/reduced`, or any folder you can write): written by
  [`autoreduce`][cristallina_scipp.autoreduce], one small file per run. Each file stores the sums for each energy
  window, I0 per pulse at each of a few cutoffs, both over the same pulses, and the readings a series needs. It is
  read faster than the butler's cache and opens no raw files at all.

Fill our cache for the runs of one or more groups:

```sh
python -m cristallina_scipp.autoreduce --catalogue catalogue/ --group "energy 0T" --i0-cutoffs 2 2.5
```

It stores a sum for each of the catalogue's [`[windows]`](catalogue.md#what-goes-in-it) (`--window NAME=LOWER[:UPPER]`
to give others), and I0 at each cutoff. A series can then use any of these windows and I0 cutoffs: name its window
in its group (`window = "fluorescence"`), and put the rest in `[reduce]`, so that every series asks for the same ones. Reducing a run takes about as long as one series reading
every pulse from the raw files. Steps already reduced are skipped, so the same command can be rerun while a group
is still being measured. Adding a window to `[windows]` and rerunning reads the frames again but only adds that
window's sums: the others are kept. Renaming a window changes nothing, since series find sums by their cutoffs.

To reduce several runs at once on the cores you have, e.g. in a Jupyter session with 16 cores, add `--workers 8`,
or from a notebook:

```python
from cristallina_scipp.autoreduce import reduce_runs

runs = sorted({run for group in ["energy 0T", "energy 1T"] for run in cat.runs(group)})
reduce_runs([cat.scan_path(run).parents[1] for run in runs], cat.cache[0],
            windows=cat.windows, i0_cutoffs=(2.0, 2.5))
```

Each run goes to its own process, with 2 threads each by default (`threads=`), using the same Python and
cristallina-scipp as the notebook.

To run it on the cluster instead, add `--slurm`: it prints a SLURM job array, one run per task. Add your
partition and time limit, then submit it with `sbatch`. When several reductions run side by side, limit each one's
threads (`NUMBA_NUM_THREADS`); the job does this for you. The job also puts the cristallina-scipp that printed it
first on `PYTHONPATH`, so a development install in `~/.local` is used even where the batch environment leaves it out.

Notebooks only read caches. A step that neither cache holds is read from the raw files and not written back.

## Check what a series used

Each run's curve has a `from_cache` coordinate, true for the steps read from a cache:

```python
series = cat.series("energy 0T", cutoff=4.5, i0_cutoff=2.0, photon_energy=7.5)
{run: curve.coords["from_cache"].values.mean() for run, curve in series["curves"].items()}
```

If a cache is given but no step of a run comes from it, a warning names the settings asked for and what the cache
holds for that run, for example a cutoff of 7 keV against the butler's 4.5. Ask for settings a cache holds, or
reduce the run with yours.
