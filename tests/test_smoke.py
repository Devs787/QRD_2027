"""Smoke test: the package is importable and pytest's pythonpath is wired up.

M0 has no logic to test yet. This one test exists so `pytest` has something to
collect (an empty test suite makes pytest exit with code 5, "no tests
collected", which is indistinguishable from a broken config).
"""

import racspt


def test_package_imports():
    assert isinstance(racspt.__version__, str)
