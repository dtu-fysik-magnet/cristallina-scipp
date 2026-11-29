"""Catalogue mistakes fail on load, naming the file and group; runs still being taken are skipped."""

import pytest

import cristallina_scipp as cs
from cristallina_scipp import testing
from cristallina_scipp.catalogue import parse_runs

BASE = """raw = "raw"
[rois]
"peak" = { left = 0, right = 64, bottom = 22, top = 38 }
"""


def load(tmp_path, text):
    (tmp_path / "experiment.toml").write_text(BASE + text)
    return cs.Catalogue.load(tmp_path / "experiment.toml")


def test_run_ranges_from_the_elog():
    assert parse_runs("467–470, 480,") == [467, 468, 469, 470, 480]  # en dash, trailing comma
    for bad, match in (("486-467", "runs backwards"), ("467-48b", "not a run"), ("", "lists no runs"),
                       ([], "lists no runs"), (4.5, "expected a run number")):
        with pytest.raises(ValueError, match=match):
            parse_runs(bad)


@pytest.mark.parametrize("group, match", [
    ('runs = "1-3"\nrio = "peak"', 'has no roi; name one, or write roi = "full"'),  # the typo summed the detector
    ('roi = "peak"', "has no runs"),
    ('runs = "3-1"\nroi = "peak"', "runs backwards"),
    ('runs = "1-3"\nroi = "paek"', "which \\[rois\\] does not define"),
    ('runs = "1-3"\nroi = { "1-2" = "peak" }', "no ROI for run 3"),
])
def test_group_mistakes_name_the_file_and_group(tmp_path, group, match):
    with pytest.raises(ValueError, match=f"experiment.toml: group 'g'.*{match}"):
        load(tmp_path, f'[groups."g"]\n{group}\n')


def test_roi_mistakes_name_the_roi(tmp_path):
    with pytest.raises(ValueError, match="experiment.toml: ROI 'wide'.*0 <= left"):
        load(tmp_path, '"wide" = { left = -5, right = 64, bottom = 22, top = 38 }\n')
    with pytest.raises(ValueError, match="experiment.toml: ROI 'typo'.*give left, right, bottom, top"):
        load(tmp_path, '"typo" = { left = 0, rigth = 64, bottom = 22, top = 38 }\n')


def test_full_detector_is_explicit(tmp_path):
    cat = load(tmp_path, '[groups."fluorescence"]\nruns = "1"\nroi = "full"\n')
    assert cat.roi("fluorescence", 1) is None and "roi" not in cat.labels("fluorescence")


def test_runs_still_being_taken_are_skipped(tmp_path):
    for run in (1, 2):
        testing.rocking_scan(tmp_path / "raw", run=run, seed=run)
    scan_json = testing.rocking_scan(tmp_path / "raw", run=3, seed=3)
    scan_json.write_text(scan_json.read_text()[:500])  # as on Ra mid-scan: not yet valid JSON
    cat = load(tmp_path, '[groups."field"]\nruns = "1-4"\nroi = "peak"\n')  # 4 is not taken yet

    assert cs.scan_state(scan_json) == "still being written"
    assert cat.overview().loc[3, "status"] == "still being written"
    with pytest.warns(UserWarning) as caught:
        out = cat.series("field", cutoff=7.0, i0_cutoff=2.5)
    messages = [str(w.message) for w in caught]
    assert "runs [3] skipped: still being written" in messages and "runs [4] skipped: not in raw" in messages
    assert out["summary"].coords["run"].values.tolist() == [1, 2]


GEOMETRY = 'runs = "1-10"\nx0 = 416.8\ny0 = 775.3\nd0 = 0.568\nz0 = 0.2\nstt0 = -0.1\n'


@pytest.mark.parametrize("entry, match", [
    (GEOMETRY.replace("d0 =", "do ="), r"unknown key\(s\) \['do'\]"),  # a typo used to fail only at the first map
    (GEOMETRY.replace("stt0 = -0.1\n", ""), r"missing \['stt0'\]"),
])
def test_geometry_keys_are_checked(tmp_path, entry, match):
    with pytest.raises(ValueError, match=rf"experiment.toml: \[\[geometry\]\] entry 1 \(runs = '1-10'\).*{match}"):
        load(tmp_path, f"[[geometry]]\n{entry}")
    assert load(tmp_path, f"[[geometry]]\n{GEOMETRY}pixel_size = 75e-6\n").geometry(3)["pixel_size"] == 75e-6


LATTICE = "lattice = { a = 0.7, b = 0.7, c = 0.6, alp = 90, bet = 90, gam = 90 }\n"


@pytest.mark.parametrize("entry, match", [
    (LATTICE + "alpah0 = 45.7\n", r"sample 'S1': unknown key\(s\) \['alpah0'\]"),  # silently 0 before
    (LATTICE.replace(", gam = 90", ""), r"sample 'S1' lattice: missing \['gam'\]"),
    ('field_angle_zero = [0, 0, 1]\nfield_angle_90 = [0, 1, 0]\nofset = 36\n', r"sample 'S1': unknown key\(s\) \['ofset'\]"),
])
def test_sample_keys_are_checked(tmp_path, entry, match):
    with pytest.raises(ValueError, match=f"experiment.toml: {match}"):
        load(tmp_path, f'[samples."S1"]\n{entry}')
    load(tmp_path, f'[samples."S1"]\n{LATTICE}ov0 = 0.1\noffset = 36\nnote = "remounted"\n')


def test_check_warns_about_unknown_samples_and_runs_without_geometry(tmp_path):
    from cristallina_scipp import catalogue

    text = (BASE + f'[[geometry]]\n{GEOMETRY}[samples."S1"]\n{LATTICE}'
            '[groups."a"]\nruns = "5-12"\nroi = "peak"\nsample = "S2"\n')
    (tmp_path / "experiment.toml").write_text(text)
    errors, warnings = catalogue.check(tmp_path / "experiment.toml", raw=False)
    assert not errors
    assert "group 'a' names sample 'S2', which [samples] does not define" in warnings
    assert "2 listed run(s) have no [[geometry]] entry: [11, 12]" in warnings


@pytest.mark.parametrize("label", ["field = 1.0", 'group = "mine"', "temperature_A = 0.05", "scan = 3", "transmission = 0.5"])
def test_labels_may_not_replace_measured_coordinates(tmp_path, label):
    with pytest.raises(ValueError, match="would replace coordinates.*nominal_"):
        load(tmp_path, f'[groups."g"]\nruns = "1-3"\nroi = "peak"\n{label}\n')


@pytest.mark.parametrize("temperatures, match", [
    ('"my sample" = "8"', "plain|like sample"), ('setpoint = "A"', "heater"),
    ('sample = "8"\nprobe = "8"', "both name '8'"), ('sample = "8"\nprobe = "SARES31-DIL-LS1:8_KELVIN"', "both name"),
])
def test_temperature_names(tmp_path, temperatures, match):
    with pytest.raises(ValueError, match=match):
        load(tmp_path, f"[temperatures]\n{temperatures}\n")


def test_series_refuses_labels_that_replace_readings(tmp_path):
    from cristallina_scipp import channels
    from cristallina_scipp.series import run_series

    scan = cs.Catalogue.load(testing.example_experiment(tmp_path)).scan(72)
    with pytest.raises(ValueError, match=r"labels \['field'\] would replace.*nominal_field"):
        run_series({72: scan}, channels.JF, channels.JF_I0, labels={72: {"field": 1.0}}, cutoff=7.0, i0_cutoff=2.5)
