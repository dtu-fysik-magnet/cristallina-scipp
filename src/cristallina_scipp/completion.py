"""Tab completion of catalogue group names in IPython and Jupyter.

`cat.rois["<TAB>` and `cat.groups["<TAB>` complete with IPython's own dict-key completion. This adds the one place
names are typed most: a group name given as a string to `cat.series("<TAB>`, `split_series`, `runs`, `labels` or
`overview`, alone or in a list. It is registered when `cristallina_scipp` is imported in an IPython session.
"""

import re
import sys

_CALL = re.compile(r"\b([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\.(?:series|split_series|runs|labels|overview)\(")
_OPEN_STRING = re.compile(r"""\s*\[?\s*(?:(["'])[^"']*\1\s*,\s*)*(["'])([^"']*)$""")  # earlier names, then one open


def group_names(line, namespace):
    """`(typed, names)`: the start of a group name being typed in `line` and the catalogue group names that complete
    it, or None if `line` doesn't end inside a group-name string of a catalogue in `namespace`."""
    from .catalogue import Catalogue

    calls = list(_CALL.finditer(line))
    if not calls or not (m := _OPEN_STRING.fullmatch(line[calls[-1].end():])):
        return None
    first, *attrs = calls[-1][1].split(".")
    obj = namespace.get(first)
    for attr in attrs:  # attribute lookups only, nothing called
        obj = getattr(obj, attr, None)
    if not isinstance(obj, Catalogue):
        return None
    return m[3], [name for name in obj.groups if name.startswith(m[3])]


def register(ip=None):
    """Add the matcher to an IPython session (the running one by default); does nothing outside IPython."""
    if ip is None:
        if "IPython" not in sys.modules:
            return
        ip = sys.modules["IPython"].get_ipython()
    try:
        from IPython.core.completer import SimpleCompletion, context_matcher
    except ImportError:  # IPython before 8.6
        return
    if ip is None or any(getattr(m, "__name__", "") == "catalogue_groups" for m in ip.Completer.custom_matchers):
        return

    @context_matcher()
    def catalogue_groups(context):
        found = group_names(context.line_with_cursor, ip.user_ns)
        if found is None:
            return {"completions": [], "suppress": False}
        typed, names = found
        return {"completions": [SimpleCompletion(n, type="group") for n in names], "matched_fragment": typed,
                "suppress": True}

    ip.Completer.custom_matchers.append(catalogue_groups)
