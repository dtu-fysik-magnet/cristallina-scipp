"""Plots of a series' curves, coloured by a run value, as the beamline notebooks draw them."""

import numpy as np
import scipp as sc


def plot_curves(series, color_by=None, *, offset=0.0, runs=None, cmap="viridis", **kwargs):
    """Every run's curve of a series against its readback, with plopp.

    Args:
        series: A [`run_series`][cristallina_scipp.series.run_series] or
            [`Catalogue.series`][cristallina_scipp.catalogue.Catalogue.series] result.
        color_by: A coordinate of `series["summary"]`, one number per run, e.g.
            `"mono_energy"`, `"temperature_sample"` or a label like `"nominal_field"`:
            the curves are drawn in its order and coloured by it, with a colour bar.
            By default, in run order with plopp's colours.
        offset: Shift each curve up by this fraction of the highest curve's maximum
            over the one before: a waterfall (`offset=0.5`, say).
        runs: The runs to draw (default: all of the series).
        cmap: Matplotlib colour map for `color_by`.
        **kwargs: Passed to `plopp.plot`, e.g. `title`, `errorbars=False`, `logy=True`.

    Returns:
        The plopp figure; its matplotlib axes are `fig.ax`.
    """
    import matplotlib as mpl
    import plopp as pp

    summary, curves = series["summary"], series["curves"]
    known = summary.coords["run"].values.tolist()
    runs = known if runs is None else [int(r) for r in runs]
    if missing := sorted(set(runs) - set(known)):
        raise ValueError(f"runs {missing} are not in the series")
    value = {}
    if color_by is not None:
        coord = summary.coords[color_by] if color_by in summary.coords else None
        if coord is None or coord.dims != ("run",) or coord.dtype not in (sc.DType.float64, sc.DType.int64):
            usable = sorted(k for k, c in summary.coords.items()
                            if c.dims == ("run",) and c.dtype in (sc.DType.float64, sc.DType.int64))
            raise ValueError(f"color_by={color_by!r}: give one of the summary's numeric coordinates {usable}")
        value = dict(zip(known, coord.values.tolist()))
        runs = sorted(runs, key=lambda r: value[r])
        unit = "" if coord.unit in (None, sc.units.dimensionless) else f" {coord.unit}"

    lines = {}
    for run in runs:
        curve = sc.sort(curves[str(run)].rename_dims(step="readback"), "readback")
        lines[run] = curve.drop_coords([k for k in curve.coords if k != "readback"])
    top = max(float(np.nanmax(c.values)) for c in lines.values())
    named, colors = {}, {}
    if value:
        values = [value[r] for r in runs]
        norm = mpl.colors.Normalize(min(values), max(values))
        cm = mpl.colormaps[cmap]
    for i, (run, curve) in enumerate(lines.items()):
        name = f"run {run}" + (f": {value[run]:.6g}{unit}" if value else "")
        curve = curve + sc.scalar(i * offset * top, unit=curve.unit) if offset else curve
        curve.name = name
        named[name] = curve
        if value:
            colors[name] = mpl.colors.to_hex(cm(norm(value[run])))
    if value:  # the colour bar says which curve is which
        kwargs.setdefault("legend", False)
        kwargs.setdefault("marker", "o")
    kwargs.setdefault("legend", len(named) <= 10)
    fig = pp.plot(named, **({"color": colors} if colors else {}), **kwargs)
    if value:
        fig.ax.figure.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cm), ax=fig.ax, label=f"{color_by}{unit}")
    return fig


def project(stack, over, normalize=True):
    """A `(step, y, x)` stack summed over one dimension, for a 2-D view.

    `over="step"` gives the detector image, `"y"` detector x against the readback
    and `"x"` detector y against it, with the steps sorted by readback.
    `normalize` divides by I0, as the series do: the image by the summed I0, a
    step by its own.
    """
    if over not in ("step", "y", "x"):
        raise ValueError(f"over={over!r}: give 'step', 'y' or 'x'")
    i0 = stack.coords["i0"] / sc.scalar(1.0, unit=stack.coords["i0"].unit) if normalize and "i0" in stack.coords \
        else None
    if over == "step":
        image = stack.sum("step")
        return image if i0 is None else image / i0.sum()
    image = (stack if i0 is None else stack / i0).sum(over)
    image = image.drop_coords([k for k in image.coords if image.coords[k].dims == ("step",) and k != "readback"])
    return sc.sort(image.rename_dims(step="readback"), "readback")


def plot_views(stacks, over="y", *, ncols=4, normalize=True, panel_size=4.5, **kwargs):
    """Stacks summed over one dimension or several, a panel each, as the notebooks'
    `slice_2d`, `slice_2d_all` and `roi_slices_vs` draw them.

        plot_views(cat.stack(301, group))                              # x against readback
        plot_views(cat.stack(301, group), ["step", "y", "x"])          # the three views
        plot_views({f"{r}": cat.stack(r, group) for r in runs}, "y")   # one panel per run

    Args:
        stacks: A [`Catalogue.stack`][cristallina_scipp.catalogue.Catalogue.stack] or
            `reduce_scan` result, or a dict of them, drawn in its order with its keys as titles.
        over: What to sum over, see [`project`][cristallina_scipp.plot.project]; a list
            gives one column per entry and one row per stack.
        ncols: Panels per row for a single `over`.
        normalize: Divide by I0.
        panel_size: Inches per panel.
        **kwargs: Passed to `plopp.plot`, e.g. `norm="log"`, `vmin`, `cmap`.

    Returns:
        The matplotlib figure.
    """
    import matplotlib.pyplot as plt
    import plopp as pp

    stacks = stacks if isinstance(stacks, dict) else {"": stacks}
    overs = [over] if isinstance(over, str) else list(over)
    panels = [(name, o) for name, s in stacks.items() for o in overs]
    cols = len(overs) if len(overs) > 1 else min(ncols, len(panels))
    rows = -(-len(panels) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(panel_size * 1.6 * cols, panel_size * rows), squeeze=False,
                             layout="constrained")
    for ax, (name, o) in zip(axes.flat, panels):
        pp.plot(project(stacks[name], o, normalize), ax=ax, title=str(name), **kwargs)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    return fig
