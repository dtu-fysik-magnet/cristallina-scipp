"""A catalogue's [reduce] table: the experiment's cutoffs, listed once, as defaults for every series."""

import pytest

import cristallina_scipp as cs
from cristallina_scipp import testing


@pytest.fixture
def experiment(tmp_path):
    path = testing.example_experiment(tmp_path)
    folder = tmp_path / "catalogue"
    folder.mkdir()
    path.rename(folder / "10-groups.toml")
    (folder / "10-groups.toml").write_text((folder / "10-groups.toml").read_text().replace('raw = "raw"', 'raw = "../raw"'))
    (folder / "00-reduce.toml").write_text("[reduce]\ncutoff = 7.0\ni0_cutoff = 2.5\nphoton_energy = 7.511\n")
    return folder


def test_series_use_the_catalogue_defaults_unless_a_call_gives_its_own(experiment):
    cat = cs.Catalogue.load(experiment)
    assert cat.reduce == {"cutoff": 7.0, "i0_cutoff": 2.5, "photon_energy": 7.511}
    settings = cat.series("field 0deg")["settings"]
    assert settings["cutoff"].value == 7.0 and settings["i0_cutoff"].value == 2.5
    assert "upper_cutoff" not in settings  # none, as for a call without it
    own = cat.series("field 0deg", cutoff=6.0, upper_cutoff=9.0)["settings"]
    assert own["cutoff"].value == 6.0 and own["upper_cutoff"].value == 9.0 and own["i0_cutoff"].value == 2.5


@pytest.mark.parametrize("table, error", [
    ("cuttoff = 7.0", r"unknown key\(s\) \['cuttoff'\]"),
    ('upper_cutoff = "none"', "give a number"),
])
def test_a_reduce_table_with_a_typo_fails_on_load(experiment, table, error):
    (experiment / "00-reduce.toml").write_text(f"[reduce]\n{table}\n")
    with pytest.raises(ValueError, match=error):
        cs.Catalogue.load(experiment)


def test_a_default_given_in_two_files_fails_on_load(experiment):
    (experiment / "20-more.toml").write_text("[reduce]\ncutoff = 4.5\n")
    with pytest.raises(ValueError, match=r"reduce.cutoff is also defined in 00-reduce.toml"):
        cs.Catalogue.load(experiment)


def test_a_group_names_its_window(experiment):
    (experiment / "05-windows.toml").write_text("[windows]\nbragg = [7.0]\nwide = [6.0, 9.0]\n")
    text = (experiment / "10-groups.toml").read_text()
    (experiment / "10-groups.toml").write_text(text.replace('field_angle = 15.0', 'field_angle = 15.0\nwindow = "wide"'))
    cat = cs.Catalogue.load(experiment)
    assert cat.windows == {"bragg": (7.0, None), "wide": (6.0, 9.0)}
    assert "window" not in cat.labels("field 15deg")
    wide = cat.series("field 15deg")["settings"]
    assert wide["cutoff"].value == 6.0 and wide["upper_cutoff"].value == 9.0 and wide["window"] == "wide"
    assert "window" not in cat.series("field 0deg")["settings"]  # no window: [reduce]'s cutoff
    chosen = cat.series("field 0deg", window="wide")["settings"]
    assert chosen["upper_cutoff"].value == 9.0 and chosen["window"] == "wide"
    with pytest.raises(ValueError, match="different windows"):
        cat.series(["field 0deg", "field 15deg"])
    with pytest.raises(ValueError, match="not both"):
        cat.series("field 15deg", cutoff=5.0)
    with pytest.raises(ValueError, match=r"window='narrow' is not in \[windows\]"):
        cat.series("field 0deg", window="narrow")
    assert cat.stack(74, "field 15deg").coords["y"].sizes["y"] > 0


@pytest.mark.parametrize("windows, group, error", [
    ("wide = [9.0, 6.0]", "", "lower below upper"),
    ('wide = "6:9"', "", "give \\[lower\\]"),
    ("wide = [6.0]", 'window = "narrow"', "window = 'narrow' is not in \\[windows\\] \\['wide'\\]"),
])
def test_bad_windows_fail_on_load(experiment, windows, group, error):
    (experiment / "05-windows.toml").write_text(f'[windows]\n{windows}\n[groups."extra"]\nruns = "45"\nroi = "full"\n'
                                                f"{group}\n")
    with pytest.raises(ValueError, match=error):
        cs.Catalogue.load(experiment)
