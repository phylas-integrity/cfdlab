import pathlib

import pytest


@pytest.fixture
def original_datadir(request) -> pathlib.Path:
    """Store pytest-regressions goldens under tests/regression/_golden/<module>/ (protected path)."""
    path = pathlib.Path(request.node.fspath)
    return path.parent / "_golden" / path.stem
