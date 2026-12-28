"""What the tests of the front door share."""

import pytest

from scalerqec import auto


@pytest.fixture
def no_exact_answers(monkeypatch):
    monkeypatch.setattr(auto._Decision, "free", lambda decision, wanted: None)
