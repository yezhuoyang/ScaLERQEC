"""Fixtures that several test files share."""

import os

import matplotlib
import pytest

matplotlib.use("Agg")  # figures without a window


@pytest.fixture
def five_qubit_stabilizers():
    """The checks of the [[5,1,3]] code."""
    return ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]


@pytest.fixture
def five_qubit_logical_z():
    return "ZZZZZ"


@pytest.fixture
def steane_stabilizers():
    """The checks of the [[7,1,3]] Steane code."""
    return ["IIIXXXX", "IXXIIXX", "XIXIXIX", "IIIZZZZ", "IZZIIZZ", "ZIZIZIZ"]


@pytest.fixture
def circuit_base_path():
    """The folder with the small bundled circuits."""
    return os.path.join(os.path.dirname(os.path.dirname(__file__)), "stimprograms", "small")
