# cristallina-scipp

[![tests](https://github.com/dtu-fysik-magnet/cristallina-scipp/actions/workflows/tests.yml/badge.svg)](https://github.com/dtu-fysik-magnet/cristallina-scipp/actions/workflows/tests.yml)
[![docs](https://github.com/dtu-fysik-magnet/cristallina-scipp/actions/workflows/docs.yml/badge.svg)](https://dtu-fysik-magnet.github.io/cristallina-scipp/)

Analyse SwissFEL/Cristallina data with [scipp](https://scipp.github.io) and [plopp](https://scipp.github.io/plopp).
The beamline packages (`sfdata`, `jungfrau_utils`, `cristallina`) still read the files; this package takes over from
there, with photon-counting errors carried through every step.

- **Reduce scans**: per-step Jungfrau images and I0 summed over the same pulses, with energy cutoffs.
- **Measure peaks**: fits, moments and background-subtracted integrals.
- **Run series**: one point per run against energy, field or angle, defined in a shared run catalogue and saved to
  HDF5 with its provenance.
- **Correct**: transmission and absorption corrections, recorded in the result.
- **Map**: scattering angles and binned reciprocal-space maps.

Start an analysis by copying `notebooks/experiment_template.ipynb`: run overview, energy and field series,
corrections, and saved results, from one shared run catalogue. At the beamline, start the catalogue from the
experiment's pgroup module (`cristallina-catalogue import-pgroup p2xxxx`) and read the butler's cache or our own
([fast series](https://dtu-fysik-magnet.github.io/cristallina-scipp/how-to/fast-series/)): seconds per series
instead of minutes.

Documentation: <https://dtu-fysik-magnet.github.io/cristallina-scipp/>

## Install

```sh
pip install "cristallina-scipp @ git+https://github.com/dtu-fysik-magnet/cristallina-scipp.git@v0.3.0"
```

Pick a [release](https://github.com/dtu-fysik-magnet/cristallina-scipp/releases); changes are in
[CHANGELOG.md](CHANGELOG.md).

This fetches `sfdata` and `jungfrau_utils` from their public repositories. Add the `[rsm]` extra for
reciprocal-space maps (it downloads `cristallina`, about 200 MB, from gitea.psi.ch, which may not be reachable from
outside PSI).

**Python 3.11 or 3.12** with pip. On 3.13 and later, pip builds `bitshuffle` without the `bitshuffle.h5` that `sfdata`
needs: install bitshuffle from conda-forge first (see the
[install guide](https://dtu-fysik-magnet.github.io/cristallina-scipp/how-to/install/), which also covers the Ra cluster).

The pixel-to-angle convention and its calibration come from the March 2026 scripts and are
[not yet checked against a known reflection](https://dtu-fysik-magnet.github.io/cristallina-scipp/how-to/pixel-angles/):
calibrate on one before quoting a 2θ.

## Develop

```sh
uv sync --all-extras
git config merge.ours.driver true    # once per clone, see .gitattributes
uv run pytest -n auto --maxschedchunk 1    # about 2 min; slow tests start first, one per worker
uv run pytest -n auto -m "not slow"        # under a minute, while iterating
uv run python tools/build_docs.py    # or: ... serve
```

`notebooks/experiment_template.ipynb` is generated: edit `tools/make_template_notebook.py` and run it. On a merge or
rebase the notebook keeps one side without a conflict; run the generator again before committing (a test checks).

Every code block in the documentation comes from a script in `docs/scripts/` that the tests run.

## Licence

BSD 3-Clause; see [LICENSE](LICENSE).
