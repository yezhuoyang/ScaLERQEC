"""The sum over all syndromes: the search against exact rates that are computed in another way, and what Lean proves."""

import math
import re

import pytest
import stim

from scalerqec.certify import LeanError, Unsupported, error_rate
from scalerqec.certify import _syndromes as syndromes
from scalerqec.certify._model import denominator, error_model, matching_graph, read_circuit
from scalerqec.certify._strip import find_strip

from .circuits import NOISE, matching_rate, strip_of, surface


def total(circuit):
    return syndromes.search(strip_of(circuit), read_circuit(circuit), denominator(circuit))


def four(p=0.01):
    """The repetition code with four qubits. If two qubits are flipped, the other two are as likely, so the
    promise does not decide.
    """
    checks = "".join(f"DETECTOR rec[{q - 4}] rec[{q - 3}]\n" for q in range(3))
    text = f"R 0 1 2 3\nX_ERROR({p}) 0 1 2 3\nM 0 1 2 3\n{checks}OBSERVABLE_INCLUDE(0) rec[-4]"
    return stim.Circuit(text)


@pytest.mark.parametrize("name", NOISE)
def test_the_exact_rate(name):
    circuit = NOISE[name]
    found, rate = total(circuit), matching_rate(circuit)
    assert float(found.lower) <= rate * (1 + 1e-9) and rate <= float(found.upper) * (1 + 1e-9)
    assert found.upper - found.lower <= found.lower / 10**5 + 2 * found.ties


def test_a_tie_lies_between_the_ends():
    p, q = 0.01, 0.99
    found = total(four(p))
    more = 4 * p**3 * q + p**4
    assert math.isclose(found.lower, more, rel_tol=1e-5)
    assert math.isclose(found.ties, 6 * p**2 * q**2, rel_tol=1e-9)
    assert math.isclose(found.upper, more + 6 * p**2 * q**2, rel_tol=1e-5)


def test_too_many_detectors():
    with pytest.raises(Unsupported, match="too many"):
        total(surface(5, distance=5))


def test_the_file_is_hexadecimal():
    circuit = four()
    strip = find_strip(matching_graph(error_model(circuit)[0]))
    first, *lines = syndromes.sum_text(total(circuit), strip).splitlines()
    assert first == "syndromes 1"
    assert int(lines[0], 16) == len(strip.edges) == len(lines) - 4
    assert int(lines[-1].split()[2], 16) == total(circuit).unit


def test_lean_proves_both_ends(library, tmp_path):
    circuit = surface(2)
    found = error_rate(circuit, check=True, directory=tmp_path, tell=lambda m: None)
    lower, upper = found.lower, found.upper
    assert lower.decoders == upper.decoders == "matching"
    assert upper.value / lower.value < 1.000001
    assert lower.value <= matching_rate(circuit) * (1 + 1e-9)
    assert matching_rate(circuit) <= upper.value * (1 + 1e-9)
    for end, rule in ((lower, "H-differ"), (upper, "H-promise")):
        assert sorted(s.rule for s in end.steps) == sorted(
            ["program", "H-sum", "H-weaken", "H-decoder", rule, "H-born"]
        )
        (why,) = (s.because for s in end.steps if s.rule == "H-weaken")
        assert "the promise fixes c, by the kernel. For example s = {" in why
        (triple,) = (s for s in end.steps if s.rule == "H-decoder")
        assert "with invariants for its loops" in triple.because
    # both ends have their last digits
    low, high = (float(x) for x in re.findall(r"[≥≤] (\S+)", str(found)))
    assert low < high < low * 1.000001
    one = error_rate(
        circuit, "matching on one basis", check=True, directory=tmp_path, tell=lambda m: None
    )
    assert one.lower.value == lower.value and one.upper.value == upper.value


def test_the_print_says_how_many_ties(library, tmp_path):
    found = syndromes.prove_sum(tmp_path, four(), tell=lambda m: None)
    for sign, word in (("≥", "do not count"), ("≤", "count")):
        (why,) = (s.because for s in found[sign, "matching"].steps if s.rule == "H-weaken")
        assert "for 5 of the 8 values of s on 3 detectors" in why
        assert f"two lightest C differ in L(C), and they {word} here" in why


def test_lean_refuses_a_smaller_interval(library, tmp_path, monkeypatch):
    exact = syndromes.search

    def closer(*args):
        found = exact(*args)
        return syndromes.Exact(
            found.high + 1, found.high + 2, found.unit, found.detectors, found.sizes, 0
        )

    monkeypatch.setattr(syndromes, "search", closer)
    with pytest.raises(LeanError):
        syndromes.prove_sum(tmp_path, surface(2), tell=lambda m: None)
