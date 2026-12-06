"""A catalogue file translated from a pgroup module laid out as the beamline's template makes them."""

import sys
import textwrap

import pytest

import cristallina_scipp as cs
from cristallina_scipp import catalogue

MODULE = {
    "__init__.py": """
        pgroup = __name__
        from . import rois, parameters
        """,
    "rois.py": """
        from dataclasses import dataclass
        from types import SimpleNamespace

        @dataclass
        class ROI:  # as cristallina.utils.ROI
            left: int
            right: int
            top: int
            bottom: int
            name: str = None

        S8 = SimpleNamespace()
        S8.peak_060_top = ROI(left=100, right=200, top=500, bottom=400, name="peak 060")
        direct = ROI(left=1, right=2, top=4, bottom=3)
        """,
    "parameters.py": """
        from collections import defaultdict
        lower_cutoff_threshold = defaultdict(lambda: 4.5)
        upper_cutoff_threshold = defaultdict(lambda: None)
        lower_cutoff_threshold[7] = 3.0
        FLUORESCENCE_LOWER_CUTOFF_KEV = 5.4
        FLUORESCENCE_UPPER_CUTOFF_KEV = 6.85
        """,
    "processors.py": """
        SCHEDULED_JOBS = {"process_bragg": list(range(33, 41)) + [45], "process_overview": None}
        """,
    "data.py": """
        T = ("SARES31-DIL-LS1:8_KELVIN", "cr.channels.DIL_TEMP_LS_CHA")
        """,
}


@pytest.fixture
def module(tmp_path, monkeypatch):
    for name, text in MODULE.items():
        (tmp_path / "src" / "p12345").mkdir(parents=True, exist_ok=True)
        (tmp_path / "src" / "p12345" / name).write_text(textwrap.dedent(text))
    monkeypatch.syspath_prepend(str(tmp_path / "src"))
    yield "p12345"
    for name in [m for m in sys.modules if m.split(".")[0] == "p12345"]:
        del sys.modules[name]


def test_a_pgroup_module_becomes_a_catalogue_file(module, tmp_path, capsys):
    assert catalogue.main(["import-pgroup", module, "--reduced", str(tmp_path / "ours")]) == 0
    text = capsys.readouterr().out
    folder = tmp_path / "catalogue"
    folder.mkdir()
    (folder / "00-pgroup.toml").write_text(text)
    (folder / "10-groups.toml").write_text('[groups."rocking"]\nruns = "33-40"\nroi = "S8.peak_060_top"\n')
    cat = cs.Catalogue.load(folder)

    assert cat.roi("rocking", 33) == cs.ROI(left=100, right=200, bottom=400, top=500)
    assert cat.rois["direct"] == cs.ROI(left=1, right=2, bottom=3, top=4)
    assert cat.cache == [tmp_path / "ours", catalogue.Path("/sf/cristallina/data/p12345/work/cachedir")]
    assert cat.raw == catalogue.Path("/sf/cristallina/data/p12345/raw")
    assert "lower_cutoff_threshold = 4.5 keV, except run 7: 3.0" in text
    assert "process_bragg: 33-40, 45" in text and "process_overview: every run" in text
    assert cat.windows == {"bragg": (4.5, None), "fluorescence": (5.4, 6.85), "bragg_cutoff_fluorescence": (6.85, None)}
    assert "Thermometers p12345 reads: 8, A" in text
