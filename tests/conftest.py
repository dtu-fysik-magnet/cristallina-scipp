import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: takes over ~10 s; deselect with -m 'not slow' while iterating")


def pytest_collection_modifyitems(items):
    """Slow tests first, so pytest-xdist starts each on its own worker instead of queueing them behind others."""
    items.sort(key=lambda item: item.get_closest_marker("slow") is None)
