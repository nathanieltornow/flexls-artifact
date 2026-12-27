import os

import pytest

_DATASET = os.path.join(os.path.dirname(__file__), "..", "data", "circuits")


@pytest.fixture
def benchmark_dataset():
    """The paper's benchmark circuits (data/circuits/*.qasm); tests that
    load them skip when the dataset is not present in this checkout."""
    if not os.path.isdir(_DATASET):
        pytest.skip(f"benchmark dataset not present: {_DATASET}")
    return _DATASET
