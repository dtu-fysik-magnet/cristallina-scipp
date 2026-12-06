# Map existing cristallina code

| Beamline code | cristallina-scipp |
|---|---|
| `for step in scan: np.mean(step[ch].data)` / `np.std` | [`scan_means(scan, names, spread=True)`][cristallina_scipp.scan_means] |
| `perform_image_calculations(..., lower_cutoff_threshold, upper_cutoff_threshold)` per step, plus a separate JF-I0 call | [`reduce_scan(scan, JF, JF_I0, cutoff=, upper_cutoff=, i0_cutoff=)`][cristallina_scipp.reduce_scan], with the same pulses for both |
| `calculate_JF_stacks(scan, ...)` → `stacks, I0_norms` | `stack = reduce_scan(...)`; `stack.coords["i0"]` |
| `calculate_JF_stacks_no_I0` | `reduce_scan(scan, JF)` (no `i0`) |
| `calculate_image_histograms(scan[i].fnames, ...)` | [`pixel_energies(scan, i)`][cristallina_scipp.pixel_energies], also over several steps |
| `stacks[:, roi.rows, roi.cols].sum(axis=(1, 2)) / I0` | `roi_intensities(stack, [roi]) / stack.coords["i0"]` |
| `perform_image_stack_sum(..., roi=roi)` | `reduce_scan(..., roi=roi)` or [`crop(stack, roi)`][cristallina_scipp.crop] |
| `convert_angle(step)`, `convert_roi` | [`detector_angles(da, **geometry_from_step(step, **MARCH_2026))`][cristallina_scipp.angles.detector_angles] |
| `roi_intensity_FWHM` (centroids, FWHM) | [`moments(crop(stack, roi).sum("y"), "x")`][cristallina_scipp.peaks.moments] |
| `new_fitter` / `build_model` / `extract_info` | [`fit_peaks(curve, n=, shape=, coord="readback")`][cristallina_scipp.peaks.fit_peaks] |
| `batch_fitter`, `data_sorter`, `plot_overlap`, `load_and_plot_intensities_series`, `extraxt_sum_intensity`, `integrate_omega_roi_trapz_bgsub` | [run series](../tutorials/run-series.md): [`Catalogue.series`][cristallina_scipp.catalogue.Catalogue.series] |
| `I / f(E)` with `interp1d` of the run-45 fluorescence, `get_run_transmission` | [corrections](corrections.md): `correct_absorption` (multiplies; `exponent=-1` reproduces the division), `correct_transmission` |
| run lists retyped per notebook, `setup/roi_peaks.py`, `setup/rsmconfig.py`, `roi_map` | a [run catalogue](catalogue.md) |
| `pg.rois.S8.peak_060_top`, `pg.parameters` from the pgroup module | `cristallina-catalogue import-pgroup p2xxxx`, then `cat.rois["S8.peak_060_top"]` ([fast series](fast-series.md)) |
| `calculate_JF_stacks` again, to get the butler's cached result | a catalogue `cache`, read by every series ([fast series](fast-series.md)) |
| `interactive_scan_plot` | `pp.slicer(stack / stack.coords["i0"], keep=["y", "x"])` |
| `collapsed_axis_plot` | `pp.plot(crop(stack, roi).sum("y"))` (readback against x or 2θ) |
| `RSM` + `RSM_interpolate` | [`pixel_hkl`][cristallina_scipp.rsm.pixel_hkl] + [`histogram`][cristallina_scipp.rsm.histogram] |

### The beamline's notebook functions

The analysis notebooks of a beamtime share plotting and fitting helpers (`peak_vs_energy`, `elastic_plot_run`,
`waterfall_vs`, ...). With a catalogue:

| Notebook function | cristallina-scipp |
|---|---|
| `peak_vs_energy`, `peak_vs_field`, `peak_vs`, `integrated_vs_param`, `compare_integrated_vs_energy` | `series = cat.series(groups)`; `pp.plot(series["summary"]["integral"])`, or any of `center`, `fwhm`, `height` |
| `..., n_peaks=2` | `cat.series(groups, n_peaks=2)`: `center_p0`, `center_p1`, ... with `p0` at the lowest readback |
| `elastic_plot_run`, `plot_runs_vs_energy`, `plot_runs_vs_field`, `plot_runs_vs` | [`plot_curves(series, "mono_energy")`][cristallina_scipp.plot.plot_curves], coloured by any run value |
| `waterfall_vs_energy`, `waterfall_vs` | `plot_curves(series, "mono_energy", offset=0.5)` |
| `background="bands", bg_height=10, bg_gap=2` | `cat.series(groups, background="bands", n_edge=0)`: the same bands, without the scan-edge line |
| `RUN_OVERRIDES[run] = dict(exclude_steps=[...])` | the catalogue's [`[exclude_steps]`](catalogue.md#what-goes-in-it) |
| `slice_2d`, `slice_2d_all` | `stack = cat.stack(run, group)`; [`plot_views(stack, ["step", "y", "x"])`][cristallina_scipp.plot.plot_views] |
| `roi_slices_vs`, `roi_slices_vs_energy`, `roi_images_vs_energy` | `plot_views({run: cat.stack(run, group) for run in runs}, "y")`, in the order of the dict |
| `frame_viewer` | `pp.slicer(cat.stack(run, group), keep=["y", "x"], norm="log")` |
| `integrated_3d`, `stacked_vs`, `runs_overview` | the summary against two of its coordinates; `cat.overview()` |
| `get_scan_energy`, `get_scan_field`, `get_scan_temp`, `plot_pv_vs_scan` | the series' coordinates and `series["readings"]`; [`run_readings`][cristallina_scipp.series.run_readings] |
| `data_cache`, `load_stacks` | the catalogue's [caches](fast-series.md) |
| `sample_bounds` | [find the sample](sample-search.md) |

Kept as they are: `calculate_image_histograms` (choosing the energy window), `cristallina.rsm`'s geometry and
the pgroup module, which stays the beamline's: its ROIs and cutoffs are translated into the catalogue, not imported
by series. `cristallina.utils.ROI` and the channel names used here are copied as
[`ROI`][cristallina_scipp.ROI] and `cristallina_scipp.channels`, so only the RSM needs `cristallina` installed;
cristallina's own ROIs work wherever a `ROI` is expected.
