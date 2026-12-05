"""Two peaks per run, steps left out of a series, and curves coloured by a run value."""

import matplotlib
import numpy as np
import pytest
import scipp as sc

import cristallina_scipp as cs
from cristallina_scipp import channels, testing

matplotlib.use("Agg")
KW = dict(cutoff=7.0, i0_cutoff=2.5, photon_energy=7.511)


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    return testing.example_experiment(tmp_path_factory.mktemp("exp"))


def test_two_peaks_are_fitted_left_to_right(tmp_path):
    from cristallina_scipp import series

    x = np.linspace(-1, 1, 81)
    y = 100 * np.exp(-((x + 0.4) / 0.08) ** 2) + 60 * np.exp(-((x - 0.3) / 0.08) ** 2) + 2
    curve = sc.DataArray(sc.array(dims=["step"], values=y, variances=y),
                         coords={"readback": sc.array(dims=["step"], values=x, unit="deg")})
    p0, p1 = series._peak(curve, "gaussian", 1, n_peaks=2)
    assert p0["center"].value == pytest.approx(-0.4, abs=0.01) and p1["center"].value == pytest.approx(0.3, abs=0.01)
    assert p0["height"].value > p1["height"].value
    with pytest.warns(UserWarning, match="fewer than 3 peaks found"):
        assert np.isnan(series._peak(curve, "gaussian", 1, n_peaks=3)[2]["center"].value)


def test_a_series_with_two_peaks_names_them(experiment):
    cat = cs.Catalogue.load(experiment)
    with pytest.warns(UserWarning):  # one Bragg peak per run: the second fit is rejected or not found
        summary = cat.series("field 0deg", n_peaks=2, **KW)["summary"]
    assert {"center_p0", "fwhm_p0", "height_p1", "area_p1"} <= set(summary) and "center" not in summary
    one = cat.series("field 0deg", **KW)
    assert {"center", "fwhm", "height", "area"} <= set(one["summary"]) and one["settings"]["n_peaks"] == 1


def test_steps_left_out_by_the_catalogue(experiment, tmp_path):
    text = experiment.read_text().replace('raw = "raw"', f'raw = "{experiment.parent / "raw"}"')
    (tmp_path / "cat.toml").write_text(text + '\n[exclude_steps]\n"70-71" = [0, 3]\n')
    cat = cs.Catalogue.load(tmp_path / "cat.toml")
    assert cat.exclude_steps == {70: [0, 3], 71: [0, 3]}
    full = cs.Catalogue.load(experiment).series("field 0deg", **KW)
    cut = cat.series("field 0deg", **KW)
    n = full["curves"]["70"].sizes["step"]
    assert cut["curves"]["70"].sizes["step"] == n - 2 and cut["curves"]["72"].sizes["step"] == n
    kept = [s for s in range(n) if s not in (0, 3)]
    assert sc.identical(cut["curves"]["70"].coords["readback"], full["curves"]["70"].coords["readback"]["step", kept])
    assert cut["settings"]["exclude_steps"] == "70: 0, 3; 71: 0, 3"
    assert "exclude_steps" not in full["settings"]
    with pytest.raises(ValueError, match=r"exclude_steps \[999\] are not among its steps"):
        cat.series("field 0deg", exclude_steps={70: [999]}, **KW)



def test_a_step_with_files_missing_from_disk(tmp_path):
    path = testing.example_experiment(tmp_path)
    data = tmp_path / "raw" / "run0070" / "data"
    (data / "acq0001.SIMDATA.h5").unlink()  # step 0's PV file lost: its readings are NaN, its image is kept
    cat = cs.Catalogue.load(path)
    with pytest.warns(UserWarning, match=r"steps \[0\]: no PV file on disk"):
        lost = cat.series("field 0deg", **KW)
    curve = lost["curves"]["70"]
    assert np.isnan(curve.coords["mono_energy"].values[0]) and not np.isnan(curve.coords["mono_energy"].values[1:]).any()
    assert not np.isnan(curve.values).any()
    assert not np.isnan(lost["summary"].coords["mono_energy"].values).any()  # run means skip the NaN step
    for f in data.glob("acq0001.*"):  # every file of the step gone: leave it out, and it is never opened
        f.unlink()
    out = cat.series("field 0deg", exclude_steps={70: [0]}, **KW)
    assert out["curves"]["70"].sizes["step"] == curve.sizes["step"] - 1

@pytest.mark.parametrize("entry, error", [('"70" = [-1]', "list of step numbers"),
                                          ('"70" = [1]\n"69-70" = [2]', "run 70 is also in another")])
def test_bad_exclude_steps_fail_on_load(experiment, tmp_path, entry, error):
    (tmp_path / "cat.toml").write_text(experiment.read_text() + f"\n[exclude_steps]\n{entry}\n")
    with pytest.raises(ValueError, match=error):
        cs.Catalogue.load(tmp_path / "cat.toml")


def test_curves_are_coloured_by_a_run_value_and_offset(experiment):
    series = cs.Catalogue.load(experiment).series("field 0deg", **KW)
    fig = cs.plot_curves(series, "run", offset=0.5)  # the synthetic runs' readings are all alike
    lines = [ln for ln in fig.ax.get_lines() if str(ln.get_label()).startswith("run")]
    assert len(lines) == 4 and len({ln.get_color() for ln in lines}) == 4
    assert [ln.get_label() for ln in lines] == ["run 70: 70", "run 71: 71", "run 72: 72", "run 73: 73"]
    one = cs.plot_curves(series, "temperature_A")  # one value for every run: one colour, still drawn
    assert len([ln for ln in one.ax.get_lines() if str(ln.get_label()).startswith("run")]) == 4
    lows = [np.nanmin(ln.get_ydata()) for ln in lines]
    assert lows == sorted(lows)  # each curve above the one before
    assert len(fig.ax.figure.axes) == 2  # the colour bar
    assert len(cs.plot_curves(series, runs=[70, 71]).ax.get_lines()) >= 2
    with pytest.raises(ValueError, match="numeric coordinates"):
        cs.plot_curves(series, "field")  # a vector
