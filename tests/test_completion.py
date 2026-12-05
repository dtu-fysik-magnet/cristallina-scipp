"""Tab completion of catalogue group names in IPython."""

import pytest

import cristallina_scipp as cs
from cristallina_scipp import completion, testing

pytest.importorskip("IPython")


@pytest.fixture
def ip(tmp_path):
    from IPython.testing.globalipapp import get_ipython

    shell = get_ipython()
    shell.user_ns["cat"] = cs.Catalogue.load(testing.example_experiment(tmp_path))
    shell.user_ns["box"] = type("Box", (), {"cat": shell.user_ns["cat"]})()
    completion.register(shell)
    completion.register(shell)  # once only
    return shell


def complete(ip, text):
    from IPython.core.completer import provisionalcompleter

    with provisionalcompleter():
        return sorted({c.text for c in ip.Completer.completions(text, len(text))})


def test_group_names_complete_in_catalogue_calls(ip):
    assert sum(getattr(m, "__name__", "") == "catalogue_groups" for m in ip.Completer.custom_matchers) == 1
    assert complete(ip, 'cat.series("field') == ["field 0deg", "field 15deg"]
    assert complete(ip, "cat.split_series('field 1") == ["field 15deg"]
    assert complete(ip, 'x = cat.series(["field 0deg", "field 1') == ["field 15deg"]
    assert complete(ip, 'box.cat.runs("field 0') == ["field 0deg"]
    assert "field 0deg" not in complete(ip, 'print("field')  # not a catalogue call
    assert complete(ip, 'cat.series("field 0deg", cutoff=') != ["field 0deg", "field 15deg"]  # string closed
