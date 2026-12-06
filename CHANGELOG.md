# Changelog

All notable changes to cristallina-scipp. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and versions follow [semantic versioning](https://semver.org/): before 1.0, a minor release (0.2 → 0.3) may change or
remove things notebooks and saved files rely on, and a patch release (0.2.0 → 0.2.1) does not.

Every pull request adds its user-facing changes under "Unreleased". **Changed** and **Removed** entries say what to do
in an existing notebook or catalogue.

## [Unreleased]

### Added

- Rerunning `autoreduce` with other windows adds the sums of windows a step lacks and keeps those it has,
  instead of reducing the step again from scratch; windows are matched by their cutoffs, so renaming one redoes
  nothing. A sum whose name is taken by other cutoffs is stored as `name lower-upper`.
- A catalogue's `[windows]` table names energy windows (`fluorescence = [5.4, 6.85]`, `bragg = [4.5]`), and a
  group's `window` key picks one: its series, split series and stacks use that window's cutoffs instead of
  `[reduce]`'s, and `settings["window"]` records it. `cat.series(..., window=...)` picks one for a call; groups with
  different windows in one series, or a window given with `cutoff`, are errors. `import-pgroup` writes the table
  from the module's parameters, including the butler's `bragg_cutoff_fluorescence` (above the fluorescence window),
  and `autoreduce --catalogue` stores a sum for each window unless `--window` is given.
- `cat.stack(run, group)` reduces one run as a series does, keeping its detector images: the group's ROI grown by
  `margin` (0.3 of its size) on each side, or the whole detector without a group. `cs.plot_views(stacks, over)`
  draws them summed over the steps (the detector image), `y` (detector x against the readback) or `x`, one panel
  per run or one column per view, normalised by I0; `cs.project` gives one such view as a DataArray.
- A catalogue's optional `[reduce]` table sets the experiment's `cutoff`, `upper_cutoff`, `i0_cutoff`,
  `photon_energy` and `max_pulses` once: every `cat.series` and `cat.split_series` uses them unless the call gives its
  own. Unknown keys, values that aren't numbers, and a key set in two files are errors on load. Catalogues using it
  need this version; older ones refuse the unknown section.
- `run_series(..., n_peaks=2)` (and `cat.series`) fits several peaks to each run's curve: `center_p0`,
  `fwhm_p0`, ..., `center_p1`, ..., `p0` the peak at the lowest readback, each checked as the single peak is. With
  the default `n_peaks=1` the names are unchanged.
- A catalogue's `[exclude_steps]` table, or `exclude_steps={run: [steps]}` given to `run_series` and `split_series`,
  leaves steps out of a run's curve, measures and readings; `settings["exclude_steps"]` lists them. Their files are
  never opened (`reduce_scan(..., steps=[...])`), so they may be missing from disk.
- `plot_curves(series, color_by=..., offset=...)`: every run's curve, coloured by a run value with a colour bar, and
  stacked as a waterfall with `offset`.
- Tab completion of group names in Jupyter and IPython: `cat.series("en<TAB>`, also in `split_series`, `runs`,
  `labels` and `overview` and inside a list of groups. It is registered when `cristallina_scipp` is imported in an
  IPython session. ROI and group names already complete in `cat.rois["<TAB>` and `cat.groups["<TAB>`.
- `run_series(..., background="bands")` (and `cat.series`) subtracts a background from bands beside the ROI, as the
  beamline notebooks' `background="bands"`: at each step, the mean pixel of `bg_height` rows `bg_gap` rows above and
  below the ROI, times its pixel count, with its counting error. Add `n_edge=0` to leave out the scan-edge line, as
  they do. `reduce_scan(..., clip_roi=True)` cuts an ROI at the detector's edge instead of failing.
- `autoreduce.reduce_runs(runs, out, ...)` and `--workers N` reduce several runs at once in separate processes,
  e.g. from a notebook, with the same Python and cristallina-scipp. A `--slurm` job puts the cristallina-scipp that
  printed it on `PYTHONPATH`.

### Fixed

- A step whose PV file is missing from disk no longer stops `run_readings`, a series, `overview` or `autoreduce`: its
  readings are NaN, with a warning, and its image is reduced as usual.

## [0.3.0] - 2026-12-02

### Added

- `reduce_scan(..., max_pulses=N)` uses only the first N pulses of each step, the same ones in the detector and I0,
  and so reads N frames per step instead of all of them. Series, `fluorescence_yield` and `cat.series` pass it on. An
  ROI does not speed up reading: the Jungfrau files store one compressed frame per chunk, so every pulse read fetches
  the whole 1.5M frame. For a quick look while setting up, 5 of 100 pulses are often enough.

- `reduce_scan(..., cache=...)` takes each step's sums from the butler's joblib cache
  (`<pgroup>/work/cachedir`, written by `cristallina.analysis.calculate_JF_stacks`) where its detector, cutoffs and
  I0 cutoff match, and reads the raw files for the other steps. A catalogue's `cache` key sets it for every series.
  The `from_cache` coord says which steps came from the cache; those use all of the step's pulses, and their detector
  and I0 sums may differ by a dropped pulse. The cache is only read.
  A run none of whose steps came from the cache gives a warning naming what the cache holds for it, e.g. a
  different cutoff. Series show a progress bar over their runs.

- `cristallina_scipp.autoreduce`: a cache of our own. `reduce_run` (or `python -m cristallina_scipp.autoreduce`,
  e.g. as a SLURM job) writes one HDF5 file per run with, for each step, the whole-detector sum per energy window,
  I0 per pulse at each of a few I0 cutoffs, both over the same pulses, and the means of the PVs series read.
  `ReducedCache` reads such a folder whole per run; `reduce_scan` and `run_readings` take it as `cache`, alone or in
  a list before the butler's (a folder with a `cristallina` subfolder is taken as the butler's). A catalogue's
  `cache` can list several folders. `--catalogue FILE --group NAME` reduces a group's runs into the catalogue's
  own cache folder, and `--slurm` prints that as a SLURM job array instead.

- `cristallina-catalogue import-pgroup p2xxxx` prints a catalogue file from the beamline's pgroup module: `raw`,
  `cache` (our reduced folder, then the butler's), and its ROIs under the names its notebooks use
  (`"S8.peak_060_top"`), with its cutoffs, the butler's jobs and the matching `autoreduce` command as comments.
  New how-to, "Fast series at the beamline".

### Changed

- `reduce_scan` reads a converted Jungfrau file's ROI straight from its `data/<detector>/data` dataset and converts
  only that, where jungfrau_utils converted whole frames and sfdata copied them again: about a quarter of a series'
  time on the 1.5M. Results are identical; raw (unconverted) files still go through jungfrau_utils.
- `reduce_scan` and `pixel_energies` open only the Jungfrau detectors' own files in each step when every channel
  read is a Jungfrau detector, instead of all of the step's files. On a network filesystem, opening and closing the
  other files, which hold hundreds of channels, took as long as reading the frames. Nothing to change in notebooks.
- `run_readings`, and so every series, reads a step's PVs with h5py from its non-Jungfrau files, instead of opening
  them with sfdata, which set up all of their hundreds of channels: about half of a series' time on the real data.
- `run_readings`, and so every series, reads the steps' PV files on 16 threads, copying files up to 32 MB into
  memory first: h5py lets only one thread at a time wait on the network, and these reads are mostly waiting.

## [0.2.0] - 2026-11-29

Changes from the v0.1.0 review and the preparation for the next beamtime: temperatures and every other reading at
each step, the field as a vector, a stricter catalogue, series that survive dropped beam and incomplete runs, and a
template notebook whose sections run in any order. Read the **Changed** entries marked "In an existing notebook" or
"In an existing catalogue" before upgrading a notebook or catalogue from 0.1.0.

### Added

- `cristallina-catalogue check` warns about a group whose `sample` is not in `[samples]`, and about runs that no
  `[[geometry]]` entry covers.
- `cristallina-catalogue setup --python`: the interpreter the hook checks pushes with, which every member must be
  able to run; `setup` refuses one that cannot import cristallina-scipp.
- Template notebook: `FIELD_DIRECTION` chooses the field series' x axis, the signed field along that direction,
  which the saved series records. The catalogue how-to shows |B|, projections and components of the field vector.
- `add_field_angles`, and so catalogue series whose samples give `field_angle_zero`, add `field_along_zero`: the
  signed field along that direction (T).
- `cristallina_scipp.__version__`; the template notebook prints it.
- Temperatures: every series and the run overview read the dilution fridge's LakeShore channels
  (`SARES31-DIL-LS1:<channel>_KELVIN`), as `temperature_<channel>` (K), plus `temperature_setpoint`. A catalogue's
  `[temperatures]` section names channels for that beamtime's wiring (`sample = "8"` gives `temperature_sample`).
- `run_readings`: energy, field, transmission and temperatures at every step of a run. Series keep them on each
  run's curve, and `series["readings"]` gives their mean, std, min and max per run (dimensions `run`, `statistic`).

### Changed

- A group label named like a coordinate the series makes from the runs (`field`, `photon_energy`, `transmission`,
  `temperature_*`, `scan`, `roi_*`, ...) or `group` is an error on load; a typed-in `field = 1.0` used to replace
  the measured field silently. `run_series` refuses such labels too, and `add_field_angles` also refuses existing
  `field_tilt` and `field_along_zero`. **In an existing catalogue:** rename them, e.g. to `nominal_field`.
- `field` is the measured B as a scipp `vector3` (T, magnet frame) on series summaries and curves and in
  `readings`, replacing `field_x`, `field_y`, `field_z` and the |B| `field`. **In an existing notebook:**
  `sc.norm(s.coords["field"])` for |B|, `s.coords["field"].fields.z` for a component,
  `sc.dot(s.coords["field"], sc.vector([0, 0, 1]))` for the field along a direction. In `readings`, a vector's
  min and max are per component. The run overview keeps `field_x`, `field_y`, `field_z` and calls |B| `field_norm`.
- Unknown or missing keys in `[[geometry]]` and `[samples]` entries are errors on load, naming the file and entry. A
  misspelt key (`alpah0`, `ofset`) used to be ignored, silently using the default and shifting reciprocal-space
  maps; a misspelt `d0` failed only at the first map. **In an existing catalogue:** fix the keys the error names.
- Every catalogue group needs a `roi`; write `roi = "full"` for the whole detector. A misspelt key (`rio = "A"`)
  used to become a label and sum the whole detector without a word. **In an existing catalogue:** add
  `roi = "full"` to groups that had no `roi`.
- `fit_split` ranks its exploratory two-peak starts with a pseudo-Voigt (within about 1 % of the Voigt) and converges
  the best two with the exact Voigt as before, which makes Voigt split fits about 2.5 times faster. Results agree
  with the previous ones to well within their errors.
- `[temperatures]` names must be plain identifiers other than `setpoint`, and one channel gets one name.
- Template notebook: `TEMPERATURE = None` (the default) takes the catalogue's first `[temperatures]` name, since a
  named channel has no `temperature_<channel>`; a thermometer the series lacks is an error listing those it has.
- A run with too few usable steps for the background (fewer than `2 × n_edge + 1`, e.g. the beam was lost for most
  of it) gets NaN measures and a warning instead of stopping the whole series; its curve and readings are kept. A
  run with no beam at all is left out of `run_series` and `split_series` with a warning (`reduce_scan` raises
  `NoBeam`, a `ValueError`, for it); a series where no run has beam is an error.
- Template notebook: the setup cell checks that the configured groups and fluorescence run exist, listing the
  catalogue's groups if not. Every later section runs on its own, in any order: series are reduced once and reused,
  and sections 3 and 4 save their own results (section 6 now shows what a saved file records). Copies of the old
  template keep working; to adopt this, start a fresh copy and move your configuration cell over.
- `numpy>=2.0` is required (`np.trapezoid`).
- Catalogue errors on load are `ValueError`s naming the file and group (an unknown ROI was a bare `KeyError`).
- `Catalogue.series` and `.split_series` skip, with a warning, runs not yet in `raw` and runs whose `scan.json` is
  still being written, instead of failing; `scan_state` tells which.
- Applying `correct_transmission` or `correct_absorption` to a series it was already applied to is an error
  (rerunning a notebook cell divided by the transmission twice).
- A label given to only some of a series' groups, or misspelt in one, still is not a coordinate, but a warning now
  names it and the groups that lack it.
- Run metadata are now means over each run's steps, not the first step's values; the run overview uses the first
  and last steps. A reading missing from some runs of a series is NaN there instead of an error.

### Fixed

- The catalogue how-to documents `raw`'s default (the catalogue's folder), the forms `runs` takes, every geometry
  and sample key with its unit, and adds the `roi` its samples example was missing.
- The shared catalogue's hooks: a push is refused, saying why, when the checking interpreter cannot be run (it used
  to be whoever ran `setup`'s, possibly a private environment); when the read-only checkout fails to update, the
  pusher gets a warning instead of notebooks silently loading the old catalogue.
- `cristallina-catalogue check` warns when the raw folder does not exist instead of skipping the run check silently.
- The catalogue how-to recommends one file per series or person, gives the steps for a conflict, and uses
  `git add .`, since `git commit -a` leaves out new files.
- `pixel_energies` reads frames in batches (`batch_size`), so memory no longer grows with the number of pulses
  (1000 pulses of the Jungfrau 1.5M took about 13 GB); `bins` may be in any energy unit.
- `fit_peaks` gives points with zero counts the smallest variance in the curve instead of zero weight, which biased
  fits in low-count tails.
- `rsm.pixel_hkl` converts the readback to degrees and refuses one without an angle unit, instead of assuming degrees.
- Run series give NaN fit values, with a warning saying why, for a run without a peak: a fit narrower than the scan
  step, a height within 3 errors, or a centre on the scan's edge. On noise, the fit used to latch onto one point and
  look like a real result.
- `integrate` takes points in order of the x coordinate: a scan run downwards gave a negative integral (the fitted
  area stayed positive).
- A step with no pulse in both the detector and I0 (beam dropped) no longer stops a series: `reduce_scan` gives it
  NaN with a warning, and series leave it, and steps with no I0, out of each run's measures.
- An ROI with negative bounds, e.g. from `ROI.expand` near pixel 0, is an error instead of reading pixels from the far
  edge; so is an ROI reaching past the detector's edge, which was silently cut.
- Run ranges: a backwards range (`"486-467"`) or an empty group is an error on load instead of an empty series; en
  dashes pasted from the elog and trailing commas are accepted; a malformed range names itself.
- `run_overview` lists a run whose `scan.json` is still being written instead of failing on it.

## [0.1.0] - 2026-11-28

The first release. Everything below is new.

### Added

- Reduction: `reduce_scan` (per-step Jungfrau sums with energy cutoffs, detector and I0 over the same pulses, optional
  photon counts with Poisson variances), `scan_means`, `roi_intensities`, `crop`, `to_photons`, `channel`, `step`.
- Peaks: `peaks.fit_peaks` (Lorentzian, Gaussian or exact Voigt), `peaks.moments`, `peaks.integrate` (area above a
  straight-line background, variances propagated, no clipping).
- Beam checks: `pixel_energies` histograms the energies of the pixels hit in one or several steps, for choosing the
  fluorescence and Bragg windows (replaces cristallina's `calculate_image_histograms`); a how-to covers beam monitors,
  dropped pulses, photon-energy offsets and the fluorescence window.
- Run catalogue (`Catalogue`): one TOML file, or a folder of them, per experiment with run groups, ROIs, detector
  calibration by run range and samples; strict loading that names the file at fault.
- `cristallina-catalogue` command: `check` a catalogue, and `setup` a shared git repository with hooks that refuse a
  catalogue that does not load and keep a read-only checkout up to date.
- Run overview: `run_overview` and `Catalogue.overview` list every run in a raw folder with its scan and metadata and
  the groups it belongs to.
- Run series: `run_series` and `Catalogue.series`, one point per run (integral, fit, moments) with energy, field,
  transmission and labels as coordinates, saved to HDF5 with provenance (settings, package version, catalogue path,
  SHA-256 and git commit).
- Field direction: `add_field_angles` computes `field_angle` and `field_tilt` from each run's measured field vector;
  a catalogue sample's `field_angle_zero` and `field_angle_90` (field directions in the magnet's frame) add them to
  every series of its runs.
- Corrections: `correct_transmission` (attenuators after the I0 monitor) and `correct_absorption` (fluorescence
  yield as a proxy for μ(E)), each recorded in the series.
- Split peaks: `split.fit_split` compares one and two peaks on a rocking curve, a detector projection or a
  reciprocal-space map, by maximum Poisson likelihood and the Bayesian information criterion; `split_series` and
  `Catalogue.split_series` do it per run.
- Reciprocal space: `rsm.pixel_hkl`, `rsm.histogram` (normalised, with per-voxel exposure and mean pixel position),
  `rsm.local_coords` (strain and tilts around a reflection); `Catalogue.sample`, `.detector` and `.to_q` build them
  from the catalogue.
- Angles: `angles.detector_angles`, `angles.geometry_from_step`.
- Synthetic data in the SwissFEL layout (`testing`) for tests, docs and dry runs.
- Notebooks: `experiment_template.ipynb` and `rsm.ipynb`; zensical documentation built from tested scripts.
