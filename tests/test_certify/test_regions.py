"""The lower end for every decoder from regions of detectors: against the exact loss of the best decoder, which is a sum over all patterns."""

import itertools
from fractions import Fraction

import numpy as np
import pytest
import stim

from scalerqec.certify import Unsupported
from scalerqec.certify._model import denominator, noisy_operations, read_circuit
from scalerqec.certify._regions import MOST, Regions, _text


def chain(n, rounds=1, p=0.1):
    """A repetition code with n bits. The errors stay, and the checks are measured in each round, without a wrong result."""
    out = stim.Circuit(f"R {' '.join(map(str, range(n)))}\n")
    for _ in range(rounds):
        out.append("X_ERROR", range(n), p)
        out.append("MZZ", [x for q in range(n - 1) for x in (q, q + 1)], p)
    out.append("M", range(n))
    size = out.num_measurements
    for t in range(rounds + 1):
        for q in range(n - 1):
            now = [t * (n - 1) + q] if t < rounds else [size - n + q, size - n + q + 1]
            before = [(t - 1) * (n - 1) + q] if t else []
            out.append("DETECTOR", [stim.target_rec(i - size) for i in (*now, *before)])
    out.append("OBSERVABLE_INCLUDE", [stim.target_rec(-n)], 0)
    return out


def flips_of(circuit):
    """What the errors flip, with their probabilities. The observable is the highest bit."""
    program = read_circuit(circuit)
    names = [1 << i for i in range(circuit.num_detectors + 1)]
    return [[(float(p), e) for p, e in faults if e] for faults in noisy_operations(program, names)]


def best(circuit):
    """How often the best decoder gives another value than the observable."""
    size = 1 << circuit.num_detectors
    chance = np.zeros(2 * size)
    chance[0] = 1
    values = np.arange(2 * size)
    for faults in flips_of(circuit):
        none = 1 - sum(p for p, _ in faults)
        chance = none * chance + sum(p * chance[values ^ e] for p, e in faults)
    return float(np.minimum(chance[:size], chance[size:]).sum())


def regions(circuit, *some):
    return Regions.of(read_circuit(circuit), denominator(circuit), some)


def test_three_bits():
    circuit = stim.Circuit(
        "R 0 1 2\nX_ERROR(0.1) 0 1 2\nM 0 1 2\nDETECTOR rec[-3] rec[-2]\nDETECTOR rec[-2] rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-3]"
    )
    # two of three bits are flipped, or all
    assert best(circuit) == pytest.approx(0.028)
    assert 0.0279 < regions(circuit, [0, 1]).bound < 0.028


@pytest.mark.parametrize("n,rounds", [(3, 1), (3, 3), (5, 1), (4, 2)])
def test_one_region_with_all_detectors_is_the_best_decoder(n, rounds):
    circuit = chain(n, rounds, 0.02)
    exactly = best(circuit)
    found = regions(circuit, range(circuit.num_detectors)).bound
    assert 0.997 * exactly < found <= exactly


@pytest.mark.parametrize("most", [2, 4, 6])
def test_smaller_regions_are_worth_less(most):
    circuit = chain(3, 4, 0.02)
    found = Regions.search(read_circuit(circuit), denominator(circuit), most)
    assert max(len(x.detectors) for x in found.parts) <= most
    used = [d for x in found.parts for d in x.detectors]
    assert len({*used}) == len(used)
    assert sorted(found.order) == [*range(circuit.num_detectors)]
    assert 0 <= found.bound < best(circuit)


def test_the_regions_together_are_the_chance_of_an_odd_number_of_losses():
    circuit = chain(3, 4, 0.02)
    found = regions(circuit, [0, 1, 2, 3], [6, 7, 8, 9])
    one, two = (x.loses for x in found.parts)
    together = one * (1 - two) + two * (1 - one)
    assert 0.998 * together < found.bound < together


def test_errors_at_one_place_that_exclude_each_other():
    """Two-qubit depolarizing noise flips three sets of bits, and they are the same as three independent flips."""
    circuit = stim.Circuit(
        """
        R 0 1 2
        DEPOLARIZE2(0.09) 0 1
        DEPOLARIZE2(0.09) 1 2
        M 0 1 2
        DETECTOR rec[-3] rec[-2]
        DETECTOR rec[-2] rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-3]
        """
    )
    found = regions(circuit, [0, 1])
    assert not found.flips.others and found.flips.hints
    assert 0.997 * best(circuit) < found.bound < best(circuit)


def test_what_is_refused():
    circuit = chain(3, MOST, 0.02)
    with pytest.raises(ValueError, match="common detector"):
        regions(circuit, [0, 1], [1, 2])
    with pytest.raises(Unsupported, match="detectors at most"):
        regions(circuit, range(MOST + 1))
    circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 1)
    with pytest.raises(Unsupported, match="one observable"):
        regions(circuit, [0, 1])


def test_the_text_for_lean():
    found = regions(chain(3, 4, 0.02), [0, 1, 2, 3], [6, 7, 8, 9])
    text = "\n".join(found.lean("run.circuit", "below"))
    for name in ("region1", "region2", "regions", "below"):
        assert text.count(f"theorem {name} ") == 1
    low = found.bound
    assert (
        f"theorem below (D : Nat → Option Nat) : ({low.numerator} / {low.denominator} : Rat) ≤ run.circuit.expect"
        in text
    )
    assert "(.more region1 (.more region2 (.none _)))" in text
    # the kernel compares these numbers with those of the circuit
    tables = [x.flips for x in found.parts]
    assert all(q < 1 << 28 and 0 < e < 32 for row in tables for q, e in row)
    assert _text([0, 1, 2, 5, 7, 8]) == "0 to 2, 5, 7 to 8"


def test_the_bound_is_rounded_down():
    for some in itertools.combinations(range(6), 4):
        found = regions(chain(3, 2, 0.02), some)
        assert found.bound <= sum(Fraction(x.loses) for x in found.parts)


def test_a_region_where_nothing_is_lost_is_left_out():
    """No errors in it flip the observable and none of its detectors."""
    circuit = chain(3, 4, 0.02)
    found = regions(circuit, [0, 2], [6, 7, 8, 9])
    assert [x.detectors for x in found.parts] == [(6, 7, 8, 9)]
    assert found.bound == regions(circuit, [6, 7, 8, 9]).bound
    assert not regions(circuit, [0, 2]).parts and regions(circuit, [0, 2]).bound == 0


def test_the_errors_of_a_table_are_in_the_order_of_the_circuit():
    """Each step is rounded, so the flips differ by a few units. What Lean gets has to be from the same order, see `Regions.of`."""
    circuit = chain(3, 4, 0.02)
    program, den = read_circuit(circuit), denominator(circuit)
    one, two = (Regions.search(program, den, 6, table=x) for x in (False, True))
    assert one.order == two.order and one.flips.loss == two.flips.loss
    assert {*one.flips.flips} == {*two.flips.flips}
    assert max(abs(p - two.flips.flips[e]) for e, p in one.flips.flips.items()) < 50
    assert float(two.bound) == pytest.approx(float(one.bound), rel=1e-3)
    assert "Circuit.holdsTable" in "".join(two.last(table="1000 8 shares"))
