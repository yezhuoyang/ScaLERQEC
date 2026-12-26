"""What the tests of the front door share."""

import sys
import time
from types import SimpleNamespace

import pytest

from scalerqec import auto
from scalerqec.leakage import LeakageExperiment
from scalerqec.rare import Experiment


@pytest.fixture
def no_exact_answers(monkeypatch):
    monkeypatch.setattr(auto._Decision, "free", lambda decision, wanted: None)


@pytest.fixture
def clock(monkeypatch):
    """All clocks count work instead of time, 20 microseconds for every shot.

    So a run is the same on every machine, however busy it is.
    """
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
        ):
            if name in vars(kind):
                monkeypatch.setattr(kind, name, counted(vars(kind)[name], shots))
    counting = counted(auto.failures_at, lambda scale, shots, *seed: shots)
    # `scalerqec.rare.monte_carlo` is the function
    for module in (auto, sys.modules["scalerqec.rare.monte_carlo"]):
        monkeypatch.setattr(module, "failures_at", counting)
    monkeypatch.setattr(time, "perf_counter", lambda: clock.now)
    return clock
