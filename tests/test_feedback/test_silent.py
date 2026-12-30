"""Decoders that have no answer for some syndromes, in programs that decide while they run."""

import pytest

from scalerqec import logical_error_rate
from scalerqec.decoder_language import decoder
from scalerqec.feedback import dynamic
from scalerqec.language import Unproved
from tests.fair import covers

TEXT = """
decoder AtMostOne (g : Graph₂, s : Syndrome) ≔ {
  n ← 0 ;
  for d < g.detectors { n ← n + s[d] } ;
  require n < 2 ;
  return 0
}
"""
P = 0.1
SILENT = P * (1 - P) ** 2 + P**2 * (1 - P)  # b alone, or a and d
WRONG = SILENT + P**3  # an answer, and a has flipped: a alone, a and b, or all three


@pytest.fixture
def one(monkeypatch, tmp_path):
    """A decoder without a proof, also where an installed Lean would find one or has kept it."""
    monkeypatch.setenv("SCALERQEC_LEAN", "off")
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))
    return decoder(TEXT).compile(unproved=True)


def results(c):
    """Of the bit flip code, with an error on each qubit with probability P."""
    a, b, d = c(f"X_ERROR({P}) 0 1 2\nM 0 1 2")
    c.syndrome(a ^ b, b ^ d)
    return a


@dynamic
def at_the_end(c):
    if c("RX 3\nM 3"):
        c("I 3")
    c("R 0 1 2")
    c.observable(0, results(c))


@dynamic
def in_the_middle(c):
    c("RX 0\nR 1 2\nCX 0 1 0 2")
    truth = c("M[ideal] 0")
    c.fail(when=c.decode(results(c)) ^ truth)


@pytest.mark.parametrize("method", ["exact", "monte_carlo"])
def test_no_answer_at_the_end_counts_as_wrong(method, one):
    with pytest.raises(Unproved, match="AtMostOne: NOT PROVED"):
        logical_error_rate(at_the_end, decoder=decoder(TEXT), method=method)
    found = logical_error_rate(at_the_end, decoder=one, method=method, seconds=5)
    assert str(found).count("AtMostOne is NOT PROVED. Lean has not checked") == 1
    assert covers(found, SILENT + WRONG)
    assert any(
        "AtMostOne had no answer for" in w and "counted as logical errors" in w
        for w in found.warnings
    )
    fine = logical_error_rate(at_the_end, method=method, seconds=5)
    assert fine.ler < 0.04 and not any("no answer" in w for w in fine.warnings)


@pytest.mark.parametrize("method", ["exact", "monte_carlo"])
def test_no_answer_in_the_middle_is_told(method, one):
    """The program goes on with what it has measured, so it fails if the first qubit had an error."""
    found = logical_error_rate(in_the_middle, decoder=one, method=method, seconds=5)
    assert covers(found, P)
    said = [w for w in found.warnings if "in the middle of the program" in w]
    assert len(said) == 1 and "went on as if nothing had flipped" in said[0]
    fine = logical_error_rate(in_the_middle, method=method, seconds=5)
    assert fine.ler < 0.04 and not any("no answer" in w for w in fine.warnings)
