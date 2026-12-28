"""Fixtures that several test files share, more time for slow machines, and what Python 3.10 cannot do."""

import os
import time
from fractions import Fraction

import matplotlib
import pytest

matplotlib.use("Agg")  # figures without a window

# The tests compare what is printed without colors. Machines that build packages often ask for them.
for name in "FORCE_COLOR", "NO_COLOR":
    os.environ.pop(name, None)


def _without_format(self, spec):
    if spec:
        raise TypeError("unsupported format string passed to Fraction.__format__")
    return str(self)


# Before Python 3.12, f"{Fraction(1, 8):.3f}" is a TypeError. In the tests it is one in every version.
Fraction.__format__ = _without_format


def _at_speed(clock, speed):
    start = clock()
    return lambda: start + speed * (clock() - start)


# Many tests have a limit in seconds, and a slow or busy machine does less in them. With
# SCALERQEC_TEST_CLOCK=0.4 the clocks that ScaLERQEC reads go at this speed, so everything has 2.5
# times as long. With 4 they go too fast, which shows here what fails on a slow machine. This file
# is read before ScaLERQEC, whose modules may take the clocks with them.
SPEED = float(os.environ.get("SCALERQEC_TEST_CLOCK", "1"))
if SPEED != 1:
    for name in "perf_counter", "monotonic", "process_time":
        setattr(time, name, _at_speed(getattr(time, name), SPEED))
    nap = time.sleep
    time.sleep = lambda seconds: nap(seconds / SPEED)


@pytest.hookimpl(wrapper=True)
def pytest_pyfunc_call(pyfuncitem):
    """Some papers decode with the package ldpc, and so do their scripts. Without it their tests are skipped."""
    try:
        return (yield)
    except ModuleNotFoundError as error:
        if error.name == "ldpc" and pyfuncitem.path.name.startswith("test_reproduction"):
            pytest.skip("the script of this paper needs the package ldpc")
        raise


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
