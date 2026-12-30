"""Fixtures that several test files share, more time for slow machines, and what Python 3.10 cannot do."""

import atexit
import os
import shutil
import tempfile
import time
from fractions import Fraction
from types import SimpleNamespace

import matplotlib
import pytest

matplotlib.use("Agg")  # figures without a window

# The tests compare what is printed without colors. Machines that build packages often ask for them.
for name in "FORCE_COLOR", "NO_COLOR":
    os.environ.pop(name, None)
# In a notebook Lean stays for the next text, and a test that has loaded ipykernel looks like one to all tests after it.
os.environ.setdefault("SCALERQEC_LEAN_STAY", "0")
# What a decoder says about its proof depends on the proofs that this computer has accepted before. So every run has a
# folder of its own for them, also for the workers of pytest-xdist, which get this variable. To keep them, set it.
if "SCALERQEC_PROOFS" not in os.environ:
    os.environ["SCALERQEC_PROOFS"] = tempfile.mkdtemp(prefix="scalerqec-proofs-")
    atexit.register(shutil.rmtree, os.environ["SCALERQEC_PROOFS"], ignore_errors=True)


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
def clock(monkeypatch):
    """All clocks count work instead of time, 20 microseconds for every shot.

    So a run is the same on every machine, however busy it is.
    """
    from scalerqec.leakage import LeakageExperiment
    from scalerqec.rare import Experiment

    clock = SimpleNamespace(now=0.0)

    def counted(method, shots):
        def counting(self, *given):
            clock.now += 2e-5 * shots(*given)
            return method(self, *given)

        return counting

    for kind in (Experiment, LeakageExperiment):
        for name, shots in (
            ("fails", lambda events, counts, seeds=None: len(counts)),
            ("judge", lambda events, counts, seeds=None: len(counts)),
            ("failures", lambda shots, *more: shots),
            ("failures_at", lambda scale, shots, *seed: shots),
        ):
            if name in vars(kind):
                monkeypatch.setattr(kind, name, counted(vars(kind)[name], shots))
    monkeypatch.setattr(time, "perf_counter", lambda: clock.now)
    return clock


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
