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
