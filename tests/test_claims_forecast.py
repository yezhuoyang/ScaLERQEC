"""`forecast`: what a proof has to count, from samples. The ends that are proved lie where it says."""

import json
from itertools import pairwise

import matplotlib
import numpy as np
import pytest

from scalerqec.claims import forecast, memory_rate

from .test_claims_memory import SD6, Memory

matplotlib.use("Agg")


@pytest.fixture(scope="module")
def small():
    return forecast(Memory(3, 3), SD6, p="1/1000", seed=5)


def test_the_proved_rate_lies_between_the_ends_of_every_row(small):
    low, high = map(float, memory_rate(Memory(3, 3), SD6, p="1/1000").at())
    rows = small.rows()
    for x in rows:
        assert 0.95 * x.low < low and high < 1.05 * x.high
    assert rows[-1].high < 1.1 * rows[-1].low
    assert sum(x.share for x in rows) == pytest.approx(1)
    assert small.rate() == pytest.approx(small.measured.ler, rel=0.02)


def test_the_ends_get_closer_with_every_number_of_errors(small):
    rows = small.rows()
    assert all(a.low <= b.low and a.high >= b.high - 1e-15 for a, b in pairwise(rows))
    assert small.least == 2 and rows[1].low == 0 and rows[2].low > 0


def test_fewer_errors_are_enough_for_a_smaller_p(small):
    assert small.enough().errors >= small.enough(1e-5).errors == 2
    for x in small.rows()[2:]:
        at = {y.errors: y for y in small.rows(min(x.up_to, 1e-3))}[x.errors]
        assert at.apart < 1.001 * small.within
    with pytest.raises(ValueError, match="between 0 and 1/1000"):
        small.rows(0.01)


def test_a_smaller_p_is_as_a_run_at_that_p(small):
    """One run is enough for every smaller p."""
    there = forecast(Memory(3, 3), SD6, p="1/10000", seed=6)
    assert small.rate(1e-4) == pytest.approx(there.rate(), rel=0.1)


def test_more_noise_than_a_proof_can_count():
    """Nearly all failures have many errors, and the text says so."""
    plan = forecast(Memory(5, 3), SD6, p="1/100", seed=5, seconds=2)
    assert plan.enough().errors > 5 and plan.rows()[3].apart > 50
    said = " ".join(plan.says)
    assert "is at least a factor of" in said and "need all cases with up to" in said


def test_the_decoder_has_a_name(small):
    """Without a name the text says who chose it."""
    assert "the decoder that suits this circuit" in small.text
    named = forecast(Memory(3, 3), SD6, p="1/1000", seed=5, seconds=1, decoder="pymatching")
    assert named.to_dict()["decoder"] == "PyMatching"
    assert "with PyMatching in" in named.text and "suits" not in named.text


def test_what_is_shown(small):
    text = small.text
    assert text.startswith("Memory(3, 3) at p = 1/1000: ℙ[ c ≠ L ] ≈ 0.0015")
    assert "no part of a proof" in text and "✓" not in text and "proved" not in text
    data = json.loads(json.dumps(small.to_dict()))
    assert data["rows"][2]["errors"] == 2 and data["rows"][0]["apart"] is None
    axes = small.plot()
    assert (
        np.log10(axes.get_ylim()[0]) < np.log10(small.measured.ler) < np.log10(axes.get_ylim()[1])
    )
    matplotlib.pyplot.close(axes.figure)
