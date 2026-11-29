"""The experiment template runs end to end on the synthetic experiment."""

import subprocess
import sys
from pathlib import Path

import nbformat
import pytest

nbclient = pytest.importorskip("nbclient")

NOTEBOOK = Path(__file__).parents[1] / "notebooks" / "experiment_template.ipynb"
GENERATOR = Path(__file__).parents[1] / "tools" / "make_template_notebook.py"


def test_template_notebook_matches_its_generator(tmp_path):
    """The committed notebook is what the generator writes (cell ids aside): regenerate after editing or merging."""
    subprocess.run([sys.executable, GENERATOR, tmp_path / "nb.ipynb"], check=True)
    cells = lambda path: [(c.cell_type, c.source) for c in nbformat.read(path, as_version=4).cells]  # noqa: E731
    assert cells(NOTEBOOK) == cells(tmp_path / "nb.ipynb"), "run: python tools/make_template_notebook.py"


def test_template_notebook_synthetic(tmp_path, monkeypatch):
    monkeypatch.setenv("CRISTALLINA_SYNTHETIC", "1")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    nb = nbformat.read(NOTEBOOK, as_version=4)
    assert all(not c.get("outputs") for c in nb.cells if c.cell_type == "code"), "commit the template without outputs"
    nbclient.NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(tmp_path)}}).execute()
    printed = "".join(o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []))
    assert "SYNTHETIC DATA" in printed
    assert "not in any group: [78, 79]" in printed and "no scan.json" in printed
    assert "corrections: absorption" in printed and "saved" in printed
    assert "temperature_A moved by more than 0.005 K in runs []" in printed


def test_template_sections_run_in_any_order(tmp_path, monkeypatch):
    """Setup cells, then the sections backwards: none needs a variable another section made."""
    monkeypatch.setenv("CRISTALLINA_SYNTHETIC", "1")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    nb = nbformat.read(NOTEBOOK, as_version=4)
    sections = [[]]
    for cell in nb.cells:
        if cell.cell_type == "markdown" and cell.source.startswith("## "):
            sections.append([])
        elif cell.cell_type == "code":
            sections[-1].append(cell)
    setup, *sections, saved = [s for s in sections if s]  # the last section reads the file section 3 writes
    nb.cells = [cell for section in [setup, *sections[::-1]] for cell in section]
    nbclient.NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(tmp_path)}}).execute()


def test_template_names_missing_groups(tmp_path, monkeypatch):
    monkeypatch.setenv("CRISTALLINA_SYNTHETIC", "1")
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nb.cells = [c for c in nb.cells if c.cell_type == "code"][:2]
    nb.cells[0].source = nb.cells[0].source.replace('ENERGY_GROUP = "energy 0T"', 'ENERGY_GROUP = "energy 1T"')
    with pytest.raises(nbclient.exceptions.CellExecutionError, match=r"\['energy 1T'\] are not in the catalogue, which has: .*energy 0T"):
        nbclient.NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(tmp_path)}}).execute()


def test_template_follows_a_named_thermometer(tmp_path, monkeypatch):
    """With [temperatures] naming channel A, there is no temperature_A; the default picks the name."""
    monkeypatch.setenv("CRISTALLINA_SYNTHETIC", "1")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    nb = nbformat.read(NOTEBOOK, as_version=4)
    code = [c for c in nb.cells if c.cell_type == "code"]
    load = "cat = cs.Catalogue.load(CATALOGUE)"
    code[1].source = code[1].source.replace(load, 'CATALOGUE.write_text(CATALOGUE.read_text() + \'\\n[temperatures]\\nsample = "A"\\n\')\n' + load)
    nb.cells = code[:2] + [c for c in code if 'result["readings"]' in c.source]
    nbclient.NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(tmp_path)}}).execute()
    printed = "".join(o.get("text", "") for c in nb.cells for o in c.get("outputs", []))
    assert "thermometer: temperature_sample" in printed and "temperature_sample moved by more than" in printed
