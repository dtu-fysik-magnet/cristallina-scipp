# Describe the experiment in a catalogue

Without one, every notebook retypes its own run lists (`np.arange(598, 605)`), ROIs and geometry. A run
catalogue is one TOML file per experiment, next to the data, that everyone loads instead. Results built from it can
be compared because they start from the same definitions.

## What goes in it

Only what the data files do not record:

- **`raw`**: the folder with the `runNNNN` directories, absolute or relative to the catalogue file (or folder);
  without it, the catalogue's own folder.
- **`cache`** (optional): a cache folder, or a list of them tried in order: the butler's
  (`/sf/cristallina/data/p2xxxx/work/cachedir`, see [`ButlerCache`][cristallina_scipp.cache.ButlerCache]) or one
  written by [`autoreduce`][cristallina_scipp.autoreduce]. Series then take each step's sums, and from the latter its
  readings too, from the first cache that holds them with the series' cutoffs, instead of reading the raw files.
  Fill the latter with `python -m cristallina_scipp.autoreduce --catalogue p2xxxx.toml --group NAME`, or add
  `--slurm` for a job array to submit with `sbatch`; notebooks only read caches. See
  [fast series](fast-series.md), which also starts a catalogue from the beamline's pgroup module.
- **`[reduce]`** (optional): the experiment's reduction settings, used by every
  [`series`][cristallina_scipp.catalogue.Catalogue.series] and `split_series` that doesn't give its own: `cutoff`,
  `upper_cutoff` and `i0_cutoff` (keV), `photon_energy` (keV, of the detected photons) and `max_pulses`. Leave a key
  out for none. A keyword given to a series wins, and its `settings` record the values used. For example, a Bragg
  cutoff above the fluorescence line:

    ```toml
    [reduce]
    cutoff = 6.85      # keV
    i0_cutoff = 2.0    # keV, the butler's I0 cutoff
    photon_energy = 7.49
    ```

- **`[windows]`** (optional): named energy windows, `[lower]` or `[lower, upper]` in keV. A group's `window` key
  picks one, and its series use that window's cutoffs instead of `[reduce]`'s `cutoff` and `upper_cutoff`;
  `cat.series(..., window="fluorescence")` picks one for a call. Autoreduction with `--catalogue` stores a sum for
  each window, so every name has its sums in the cache. `import-pgroup` writes this table from the pgroup module:

    ```toml
    [windows]
    bragg = [4.5]
    bragg_cutoff_fluorescence = [6.85]
    fluorescence = [5.4, 6.85]

    [groups."edge scan"]
    runs = "45"
    roi = "full"
    window = "fluorescence"
    ```

    Groups in one series must use the same window, or give `window=` to the call. A call can't give both a
    window and `cutoff`/`upper_cutoff`.

- **`[exclude_steps]`** (optional): steps every series leaves out of a run, counting from 0, by run or run range,
  e.g. a step where the beam or a motor misbehaved. A comment says why:

    ```toml
    [exclude_steps]
    "300" = [3]          # beam dropped during the step
    "412-415" = [0]      # the field was still ramping
    ```

    The run's curve, its measures and its readings all leave those steps out, and the series' `settings` list
    them. A left-out step's files are never opened, so it may be missing from disk.

    A step whose PV file (`acqNNNN.PVDATA.h5`) alone is missing needn't be left out: its image, I0 and readback
    (from `scan.json`) are still there. Its readings (energy, field, transmission, temperatures) are NaN, with a
    warning, and the run's mean readings come from its other steps.

- **`[rois]`**: named ROIs, `{ left, right, bottom, top }` in pixels (rows `bottom:top`, columns `left:right`, as
  [`ROI`][cristallina_scipp.ROI]).
- **`[[geometry]]`**: detector calibration by run range, with the keywords of
  [`geometry_from_step`][cristallina_scipp.angles.geometry_from_step]: `runs`, the direct-beam pixel `x0`, `y0`, the
  distance `d0` and detector-translation zero `z0` in metres, the arm-angle zero `stt0` in degrees, and optionally
  `pixel_size` in metres (75 µm by default). All five constants are required, and any other key is an error, so a
  typo cannot silently fall back to a default. Add an entry whenever the detector is recalibrated.
- **`[groups."name"]`**: runs that belong together, with `runs`, a `roi` (`roi = "full"` for the whole detector),
  and any labels you want as coordinates later (`sample`, `reflection`, `note`, ...). The `roi` is required so that
  a misspelt key fails on load instead of becoming a label while the whole detector is summed. A label may not take
  the name of a coordinate the series makes from the runs (`field`, `photon_energy`, `transmission`,
  `temperature_*`, ...) or `group`: a typed-in `field = 1.0` would replace the measured field. Call
  it `nominal_field` instead.

Energy, field and transmission are read from each run's files by
[`run_metadata`][cristallina_scipp.series.run_metadata], so they are not typed in.

```toml
--8<-- "docs/scripts/example_catalogue.toml"
```

## Run ranges

`runs` takes inclusive ranges: `"467-486, 525-533"`, a single run number (`runs = 470`), or a list of either
(`runs = [470, "480-486"]`). Python's `range(501, 507)` stops at 506, so neighbouring
`range` calls that share an end point put that run in two series. Write the first and last run of the group. En
dashes pasted from the elog (`467–486`) are read as hyphens; a range running backwards is an error.

A group can list runs that are not taken yet. [`series`][cristallina_scipp.catalogue.Catalogue.series] skips, with a
warning, runs not yet in `raw` and runs whose `scan.json` is still being written (on Ra it becomes valid JSON only
when the scan ends), so a series can be rerun while its group is being measured.

## A peak that moves

When the ROI depends on the run, map run ranges to ROI names:

```toml
roi = { "781-786" = "peak 0T", "787-789" = "peak 0.6T", "791-796" = "peak 1T" }
```

[`Catalogue.load`][cristallina_scipp.catalogue.Catalogue.load] checks that every run of every group has a defined
ROI, so a typo fails when the file is loaded, not halfway through a series.

## Use it

```python
import cristallina_scipp as cs

cat = cs.Catalogue.load("/sf/cristallina/data/p2xxxx/work/catalogue.toml")
cat.runs("energy 0T")        # [467, ..., 486, 525, ..., 533]
cat.roi("energy 0T", 470)    # the ROI for that run
cat.geometry(470)                # calibration for angles.geometry_from_step
scan = cat.scan(470)             # SFScanInfo
series = cat.series("energy 0T", cutoff=7.0, i0_cutoff=2.5, photon_energy=7.511)
```

In Jupyter or IPython, Tab completes the names: group names in `cat.series("en<TAB>` (and in `split_series`,
`runs`, `labels` and `overview`, also inside a list of groups), and ROI and group names in `cat.rois["<TAB>` and
`cat.groups["<TAB>`.

## Keep it up to date

[`cat.overview()`][cristallina_scipp.catalogue.Catalogue.overview] lists every run in `raw` with what it scanned, its
energy, field, transmission and temperatures, and the group(s) it belongs to. Runs with an empty `group` are the ones still to
describe; `status` flags runs still being written and runs a group lists that are not in `raw`. The
[experiment template](https://github.com/dtu-fysik-magnet/cristallina-scipp/blob/main/notebooks/experiment_template.ipynb)
starts with this table.

## Samples, for reciprocal space

To map runs to hkl, the catalogue also needs the sample: its lattice and how it was mounted. Each `[samples]` entry
holds the arguments of `cristallina.rsm.Sample`, and groups refer to it by their `sample` label:

```toml
[samples."S1"]
lattice = { a = 0.694, b = 0.694, c = 0.6068, alp = 90, bet = 90, gam = 90 }   # nm, degrees
surface_normal = [1, 0, 0]
alpha0 = 45.7      # mounting offsets, degrees (ov0 too, 0 by default)
chi0 = -0.53
offset = 0.0       # added to the rocking readback to give alpha, degrees
note = "remounted after the 3 T runs"

[groups."energy 0T"]
runs = "467-486"
roi = "peak A"
sample = "S1"
```

The keys are `lattice` (all six of `a`, `b`, `c`, `alp`, `bet`, `gam`), `surface_normal` (`[0, 0, 1]` by default),
`alpha0`, `ov0`, `chi0` and `offset` (0 by default), the two field directions below, and a free-text `note`; any
other key is an error on load. `cristallina-catalogue check` warns about a group whose `sample` is not in
`[samples]`, and about runs no `[[geometry]]` entry covers. A remounted or realigned sample gets a new entry. The detector for each run comes from `[[geometry]]` and the run's
motor positions ([`cat.detector(run)`][cristallina_scipp.catalogue.Catalogue.detector]), and
[`cat.to_q(run, stack, reflection)`][cristallina_scipp.catalogue.Catalogue.to_q] adds h, k, l and the strain and
tilts around a reflection to a reduced run.

### Field direction

The vector magnet records the field's x, y and z components for every run, in its own frame. The sample sits fixed
inside the magnet, and a rocking scan rotates the two together, so the field's direction relative to the crystal is
set by those components alone. Say which field directions define the angle, and every series of that sample's runs
gets it as coordinates, computed from the measured field instead of typed in:

```toml
[samples."S1"]
# ...
field_angle_zero = [0, 0, 1]   # magnet x, y, z: B along the magnet's z is 0 deg (here, along the sample's c)
field_angle_90 = [0, 1, 0]     # B along the magnet's y is +90 deg (here, along the sample's b)
```

Both are directions in the magnet's frame, not in the crystal's basis; which crystal axes they correspond to depends
on how the sample was mounted, so note it in a comment. In the Cristallina-Q vector magnet's vertical-field mode
(up to 5.2 T vertical plus up to 0.23 T horizontal in any direction), the horizontal component tilts the field away
from vertical, and `field_angle` measures that tilt directly.

`field_angle` is the angle of B from `field_angle_zero` towards `field_angle_90`, signed, and `field_tilt` the angle
of B out of that plane; both are NaN for fields below 0.01 T. `field_along_zero` is the signed field along
`field_angle_zero` (T), the x axis for most field series. Don't also give the groups a `field_angle` label: the
measured one takes that name. For a series built without a catalogue, use
[`add_field_angles`][cristallina_scipp.series.add_field_angles].

The series' `field` is the measured B as a scipp `vector3` in the magnet's frame (the run mean in the summary,
every step on the curves). Plots need a number, so take its magnitude or the field along a direction:

```python
s = series["summary"]
b = sc.norm(s.coords["field"])                            # |B|: does not tell +1 T from −1 T
n = sc.vector([0, 0, 1]) / sc.norm(sc.vector([0, 0, 1]))  # e.g. the sample's c-axis, in the magnet frame
b_along = sc.dot(s.coords["field"], n)                    # signed
b_z = s.coords["field"].fields.z                          # one component
```

In `series["readings"]["field"]`, the `min` and `max` are per component: the corners of the box B stayed inside
during the run, not fields it had. For the range of |B| or of a projection, use the curves' per-step `field`, e.g.
`sc.dot(series["curves"]["72"].coords["field"], n).max()`. The run overview, a pandas table, has the columns
`field_x`, `field_y`, `field_z` and `field_norm` instead.

## Temperatures

Every run records the dilution fridge's LakeShore thermometers as PVs, `SARES31-DIL-LS1:<channel>_KELVIN`. Each
series reads every channel the files hold at every step of each run, as `temperature_<channel>` (K), and the heater
setpoint as `temperature_setpoint`. As for every value read from the runs, the summary's coordinate is the mean over
the run's steps; `series["readings"]` holds the mean, standard deviation, minimum and maximum of each, along `run` and
`statistic`; and each run's curve keeps the value at every step. To find runs taken while the temperature was still
moving:

```python
stats = series["readings"]["temperature_sample"]
pp.plot({s: stats["statistic", sc.scalar(s)] for s in ("min", "mean", "max")})
```

The run overview reads only the first and last steps, to stay quick.

### Experiments with different wiring

One catalogue has one `[temperatures]` mapping, so an experiment with different wiring gets its own catalogue. Give
the thermometers the same names in both (say `sample = "8"` in one and `sample = "B"` in the other), and series from
either have the same `temperature_sample` coordinate; each records its mapping in `settings["temperatures"]`.

To put two experiments' series together, keep the coordinates they share (a channel recorded in only one experiment
is dropped) and say which experiment each run came from, since run numbers start again at 1:

```python
import scipp as sc

series = {"march": cat_march.series("energy 0T", **REDUCE), "next": cat_next.series("energy 0T", **REDUCE)}
parts = {name: s["summary"] for name, s in series.items()}
shared = set.intersection(*(set(p.coords) for p in parts.values()))
both = sc.concat([p.drop_coords(sorted(set(p.coords) - shared))
                  .assign_coords(experiment=sc.array(dims=["run"], values=[name] * p.sizes["run"]))
                  for name, p in parts.items()], "run")
```

For the readings' statistics, the readings themselves are what differ, so keep the shared ones:

```python
readings = {name: s["readings"] for name, s in series.items()}
names = sorted(set.intersection(*(set(r) for r in readings.values())))
both_readings = sc.concat([sc.Dataset({n: r[n] for n in names})
                           .assign_coords(experiment=sc.array(dims=["run"], values=[name] * r.sizes["run"]))
                           for name, r in readings.items()], "run")
```

Which thermometer is on which channel depends on the wiring, which changes between beamtimes; ask the beamline staff
at the start and name the ones that matter:

```toml
[temperatures]
sample = "8"            # temperature_sample, from SARES31-DIL-LS1:8_KELVIN
mixing_chamber = "A"
```

A value with a `:` is a full PV name, for a thermometer read elsewhere. A named channel appears under its name only
(`temperature_sample`, no `temperature_8`), so that a name means the same thermometer in every experiment. Names
must be plain identifiers, `setpoint` is taken by the heater setpoint, and one channel gets one name. A named thermometer missing from a run gives
NaN with a warning; the names used are recorded in the series' `settings["temperatures"]`. When the sample is heated
by the beam (by changing the transmission), the fridge thermometers may not see it; keep `transmission` alongside.

## Share it during the experiment

Several people edit the catalogue during a beamtime, often at once. A plain shared file loses edits (the last save
wins) and can be left broken by a typo. Keep it in git instead, with a check that refuses a broken version:

```sh
cristallina-catalogue setup /sf/cristallina/data/p2xxxx/work --from my_catalogue/ \
    --python /path/to/shared/env/bin/python
```

`--python` is the interpreter that checks every push, so it must be one every member of the group can run, with
cristallina-scipp installed: a shared conda environment, not your own virtual environment. `setup` refuses one
that cannot import cristallina-scipp, and a push is refused, saying why, if that interpreter later disappears.

This creates two things in the work folder:

- `catalogue.git`, a repository the whole group can push to. A push whose catalogue does not load (invalid TOML,
  an undefined ROI, a group without a `roi`, a run range in two `[[geometry]]` entries, a name defined twice) is
  refused, with the reason.
- `catalogue/`, a read-only checkout that is updated after every accepted push. Notebooks load this folder, and
  every saved series records its git commit as `catalogue_commit` (with `+modified` if it was changed by hand). If
  the update fails, the push still goes in, and the pusher sees a warning with the command that fixes it.

Start from a [folder of files](#split-it-into-files), one per series or per person. Two people who append groups to
the end of the same file both change the same lines, and git cannot merge that without help; edits to different
files never conflict.

To change it, work in your own clone:

```sh
git clone /sf/cristallina/data/p2xxxx/work/catalogue.git ~/catalogue
cd ~/catalogue
# edit, then check before pushing
cristallina-catalogue check .
git add .                      # includes new files, which commit -a would leave out
git commit -m "Add the 30 degree field series"
git pull --rebase && git push
```

`check` also warns about runs listed in two groups, runs that are not in the raw folder (yet), and a raw folder
that does not exist.

If `git pull --rebase` stops with a conflict, someone else changed the same lines:

```sh
git status                     # lists the conflicted file(s)
# edit each: keep both versions between the <<<<<<< and >>>>>>> markers, delete the markers
cristallina-catalogue check .
git add <file>
git rebase --continue
git push
```

`git rebase --abort` returns to your version before the pull if you would rather start again.

To find the catalogue a saved series was made with: `git show <catalogue_commit>:<file>` in any clone.

### Split it into files

A catalogue can be a folder of TOML files, read as one: for example `00-setup.toml` with `raw`, the ROIs and the
geometry, and one file per series or per person. People then rarely edit the same file. A name defined in two files
is an error, as is a `raw` that differs between files.
