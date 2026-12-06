"""One run's detector images from a catalogue, and their 2-D views."""

import matplotlib
import numpy as np
import pytest
import scipp as sc

import cristallina_scipp as cs
from cristallina_scipp import testing

matplotlib.use("Agg")
KW = dict(cutoff=7.0, i0_cutoff=2.5, photon_energy=7.511)


@pytest.fixture(scope="module")
def cat(tmp_path_factory):
    return cs.Catalogue.load(testing.example_experiment(tmp_path_factory.mktemp("exp")))


def test_a_stack_is_the_series_before_summing(cat):
    group = "field 0deg"
    run = cat.runs(group)[0]
    roi = cat.roi(group, run)
    stack = cat.stack(run, group, **KW)
    y, x = stack.coords["y"].values, stack.coords["x"].values
    assert y[0] == max(0, roi.bottom - round(0.3 * roi.height)) and y[-1] == roi.top - 1 + round(0.3 * roi.height)
    assert cat.stack(run, **KW).sizes["y"] > stack.sizes["y"]  # no group: the whole detector
    inside = stack[sc.array(dims=["y"], values=(y >= roi.bottom) & (y < roi.top))]
    inside = inside[sc.array(dims=["x"], values=(x >= roi.left) & (x < roi.right))]
    curve = cat.series(group, n_edge=0, **KW)["curves"][str(run)]
    i0 = stack.coords["i0"] / sc.scalar(1.0, unit=stack.coords["i0"].unit)
    assert np.allclose((inside.sum(["y", "x"]) / i0).values, curve.values)


def test_views_sum_one_dimension(cat):
    stack = cat.stack(70, "field 0deg", **KW)
    image = cs.project(stack, "step")
    assert image.dims == ("y", "x")
    assert np.isclose(image.sum().value, (stack.sum().value / stack.coords["i0"].sum().value))
    rocking = cs.project(stack, "y")
    assert rocking.dims == ("readback", "x") and np.all(np.diff(rocking.coords["readback"].values) >= 0)
    assert cs.project(stack, "x", normalize=False).sum().value == pytest.approx(stack.sum().value)
    with pytest.raises(ValueError, match="'step', 'y' or 'x'"):
        cs.project(stack, "readback")
    three = cs.plot_views(stack, ["step", "y", "x"])
    assert [ax.get_xlabel() for ax in three.axes if ax.get_xlabel()] == ["x", "x", "y"]
    grid = cs.plot_views({r: cat.stack(r, "field 0deg", **KW) for r in (70, 71, 72)}, "y", ncols=2)
    shown = [ax for ax in grid.axes if ax.get_visible() and ax.get_title()]
    assert [ax.get_title() for ax in shown] == ["70", "71", "72"]
