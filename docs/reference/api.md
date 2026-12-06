# API

## Loading and reduction

::: cristallina_scipp.load
    options:
      members: [ROI, channel, step, reduce_scan, scan_means, pixel_energies, roi_intensities, crop, to_photons]
      show_root_heading: false

## Butler cache

::: cristallina_scipp.cache
    options:
      members: [ButlerCache]
      show_root_heading: false

## Our own cache

::: cristallina_scipp.autoreduce
    options:
      members: [reduce_run, reduce_runs, reduce_step, ReducedCache]
      show_root_heading: false

## Run catalogue

::: cristallina_scipp.catalogue
    options:
      show_root_heading: false

## From the pgroup module

::: cristallina_scipp.pgroup
    options:
      members: [catalogue_toml]
      show_root_heading: false

## Plots

::: cristallina_scipp.plot
    options:
      members: [plot_curves, plot_views, project]
      show_root_heading: false

## Run series

::: cristallina_scipp.series
    options:
      show_root_heading: false

## Corrections

::: cristallina_scipp.corrections
    options:
      show_root_heading: false

## Peaks

::: cristallina_scipp.peaks
    options:
      show_root_heading: false

## Split peaks

::: cristallina_scipp.split
    options:
      show_root_heading: false

## Angles

::: cristallina_scipp.angles
    options:
      show_root_heading: false

## Reciprocal-space maps

::: cristallina_scipp.rsm
    options:
      show_root_heading: false
