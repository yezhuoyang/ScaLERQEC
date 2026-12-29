"""The sum over all syndromes: the search against exact rates that are computed in another way, and what Lean proves."""

import itertools
import math
import re
import subprocess
import sys
from collections import Counter
from dataclasses import replace

import pytest
import stim

from scalerqec.certify import LeanError, Unsupported, error_rate
from scalerqec.certify import _lean as lean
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


@pytest.mark.parametrize("first", [1, 2])
def test_the_shots_in_which_the_first_detectors_are_0(first):
    """How often a shot counts, and how often it does and a lightest correction flips something else, from all sets of flipped qubits."""
    p, circuit = 0.01, four()
    kept = other = tie = 0.0
    for flips in itertools.product((0, 1), repeat=4):
        if any(flips[i] != flips[i + 1] for i in range(first)):
            continue
        many = sum(flips)
        chance = p**many * (1 - p) ** (4 - many)
        kept += chance
        other += chance * (many > 2)
        tie += chance * (many == 2)
    found = syndromes.search_kept(
        strip_of(circuit).edges, read_circuit(circuit), denominator(circuit), first
    )
    assert found.detectors == [*range(first, 3), *range(first)] and found.rest == 3 - first
    few, many, low, high = (x / found.unit for x in (found.few, found.many, found.low, found.high))
    assert few < kept < many and low < other and other + tie < high
    assert (few, many) == pytest.approx((kept, kept), rel=1e-8)
    assert (low, high) == pytest.approx((other, other + tie), rel=1e-8)


def test_too_many_detectors():
    with pytest.raises(Unsupported, match="too many"):
        total(surface(5, distance=5))


def test_the_file_is_hexadecimal():
    circuit = four()
    strip = find_strip(matching_graph(error_model(circuit)[0]))
    first, *lines = syndromes.sum_text(total(circuit), strip).splitlines()
    assert first == "syndromes 2"
    # after the edges: the detectors, the widths, the ends, and no operation to split
    assert int(lines[0], 16) == len(strip.edges) == len(lines) - 5
    assert int(lines[-2].split()[2], 16) == total(circuit).unit and lines[-1] == "0"


@pytest.mark.parametrize("shares", [(4, 4, 4), (10, 80, 30), (150, 100, 100)])
def test_a_depolarized_pair_is_three_flips(shares):
    """The numbers are for flips of a, b and a ⊕ b."""
    den, r = 1000, 60
    p, q, s = (x / 2**r for x in syndromes._three_flips(shares, den, r))
    again = [
        p * (1 - q) * (1 - s) + (1 - p) * q * s,
        q * (1 - p) * (1 - s) + (1 - q) * p * s,
        s * (1 - p) * (1 - q) + (1 - s) * p * q,
    ]
    assert again == pytest.approx([x / den for x in shares], abs=1e-14)


def test_not_every_operation_is_three_flips():
    assert syndromes._three_flips((300, 100, 200), 1000, 60) is None
    assert (
        syndromes._three_flips((1, 200, 200), 1000, 60) is None
    )  # flips of b and a ⊕ b bring more of a


def test_an_operation_that_is_more_likely_than_not():
    text = str(four()).replace("M 0", "DEPOLARIZE2(0.9) 1 2\nM 0")
    with pytest.raises(Unsupported, match="half the time"):
        total(stim.Circuit(text))


def one_of_two():
    """Four qubits with one more operation: X on qubit 1 or 2, but never on both."""
    text = str(four()).replace(
        "M 0", "PAULI_CHANNEL_2(0.02,0,0,0.01,0,0,0,0,0,0,0,0,0,0,0) 1 2\nM 0"
    )
    return stim.Circuit(text)


def test_an_operation_that_is_no_three_flips():
    circuit = one_of_two()
    flips = syndromes._shorter(read_circuit(circuit), [2, 4, 8, 1], denominator(circuit), 50)
    assert [sorted(shares) for shares in flips.others] == [[6, 12]] and not flips.hints


def finer(strip):
    """The strip with weights that are 16 times as large, and then off by up to one half of 16."""
    changed = [e._replace(weight=16 * e.weight + 5 * i % 17 - 8) for i, e in enumerate(strip.edges)]
    return replace(strip, edges=changed)


@pytest.mark.parametrize("name", NOISE)
def test_a_tolerance_holds_for_the_rounded_weights(name):
    """A lightest correction for rounded weights weighs a little more than a lightest one for the finer weights."""
    circuit = NOISE[name]
    strip, program, den = strip_of(circuit), read_circuit(circuit), denominator(circuit)
    rounded = syndromes.search(strip, program, den)
    near = syndromes.search(finer(strip), program, den, near=16 * len(strip.edges))
    assert float(near.lower) <= float(rounded.lower) * (1 + 1e-5)
    assert float(rounded.upper) <= float(near.upper) * (1 + 1e-5)


_NEAR = """import LerProof.LoadSyndromes
import LerProof.SyndromesNear
open DecoderProof LerProof

exact_rate run "circuit.stim" "sum.txt"

/-- The graph with rounded weights. -/
def rounded : Graph := [{edges}]

/-- A lightest correction for the rounded weights weighs at most so much more for the others. -/
theorem close : ∀ s x, rounded.Best s x 0 → run.graph.Best s x {near} :=
  Syndromes.near_of (w := 43) (sel := run.sel) (M := 256) (by decide +kernel)

theorem ends : Syndromes.Near run.circuit run.sel run.graph {near} ({low} / {unit}) ({high} / {unit}) := run.near

#print axioms close
#print axioms ends
"""


def test_lean_proves_a_tolerance(library, tmp_path):
    """The smallest number that works for the rounded weights is accepted, and one less is refused."""
    circuit = four()
    strip = strip_of(circuit)
    fine = finer(strip)
    best: dict[frozenset[int], list[tuple[int, int]]] = {}
    for bits in itertools.product((0, 1), repeat=len(strip.edges)):
        chosen = list(itertools.compress(range(len(strip.edges)), bits))
        ends = Counter(d for i in chosen for d in strip.edges[i].detectors)
        weights = tuple(sum(s.edges[i].weight for i in chosen) for s in (strip, fine))
        best.setdefault(frozenset(d for d, n in ends.items() if n % 2), []).append(weights)
    near = max(
        max(f for w, f in found if w == min(found)[0]) - min(f for _, f in found)
        for found in best.values()
    )
    assert near > 0
    edges = ", ".join(
        f"⟨{e.weight}, {list(e.detectors)}, {list(e.observables)}⟩" for e in strip.edges
    )
    for tolerance in (near, near - 1):
        exact = syndromes.search(fine, read_circuit(circuit), denominator(circuit), near=tolerance)
        text = _NEAR.format(
            edges=edges, near=tolerance, low=exact.low, high=exact.high, unit=exact.unit
        )
        files = {
            "circuit.stim": str(circuit),
            "sum.txt": syndromes.sum_text(exact, fine),
            "Near.lean": text,
        }
        for name, content in files.items():
            (tmp_path / name).write_text(content, encoding="utf-8", newline="\n")
        if tolerance == near:
            said = " ".join(lean.compile_file(tmp_path, "Near").messages)
            assert said.count("[propext, Classical.choice, Quot.sound]") == 2
        else:
            with pytest.raises(LeanError):
                lean.compile_file(tmp_path, "Near")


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
            ["program", "kernel", "H-sum", "H-weaken", "H-decoder", rule, "H-born"]
        )
        (why,) = (s.because for s in end.steps if s.rule == "kernel")
        assert "the promise fixes c. For example s = {" in why
        (triple,) = (s for s in end.steps if s.rule == "H-decoder")
        assert "with invariants for its loops" in triple.because
    # both ends have their last digits
    low, high = (float(x) for x in re.findall(r"[≥≤] (\S+)", str(found)))
    assert low < high < low * 1.000001
    one = error_rate(
        circuit, "matching on one basis", check=True, directory=tmp_path, tell=lambda m: None
    )
    assert one.lower.value == lower.value and one.upper.value == upper.value


def test_lean_proves_the_rate_of_blossom(library, tmp_path):
    """``blossom`` always has an answer here, so both ends are about one event."""
    found = error_rate(surface(2), "blossom", check=True, directory=tmp_path, tell=lambda m: None)
    lower, upper = found.lower, found.upper
    assert lower.decoders == upper.decoders == "blossom"
    assert lower.event == upper.event and lower.event.startswith("c = ⊥ ∨ ")
    assert lower.value < upper.value < lower.value * 1.000001
    for end in (lower, upper):
        (triple,) = (s for s in end.steps if s.rule == "H-decoder")
        assert "{ any s } blossom { " in triple.formula


def test_the_sum_does_not_need_the_extra():
    """Whoever has Lean gets the rate itself without numba."""
    code = "import sys; sys.modules['numba'] = None; from scalerqec.certify import _syndromes"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=100)


def test_the_print_says_how_many_ties(library, tmp_path):
    found = syndromes.prove_sum(tmp_path, four(), tell=lambda m: None)
    for sign, word in (("≥", "do not count"), ("≤", "count")):
        (why,) = (s.because for s in found[sign, "matching"].steps if s.rule == "kernel")
        assert "for 5 of the 8 values of s on 3 detectors" in why
        assert f"two lightest C differ in L(C), and they {word} here" in why


def test_lean_takes_an_operation_that_is_no_three_flips(library, tmp_path):
    circuit = one_of_two()
    found = syndromes.prove_sum(tmp_path, circuit, tell=lambda m: None)
    lower, upper = (found[sign, "matching"].value for sign in "≥≤")
    assert lower * (1 - 1e-9) <= total(circuit).lower and total(circuit).upper <= upper * (1 + 1e-9)


def test_lean_refuses_a_smaller_interval(library, tmp_path, monkeypatch):
    exact = syndromes.search

    def closer(*args):
        found = exact(*args)
        return syndromes.Exact(
            found.high + 1, found.high + 2, found.unit, found.detectors, found.sizes, found.hints, 0
        )

    monkeypatch.setattr(syndromes, "search", closer)
    with pytest.raises(LeanError):
        syndromes.prove_sum(tmp_path, surface(2), tell=lambda m: None)
