import pytest


def pytest_collection_modifyitems(items):
    for item in items:
        if not any(item.get_closest_marker(m) for m in
                   ("fast", "integration", "reference", "layout", "external", "benchmark")):
            item.add_marker(pytest.mark.integration)
