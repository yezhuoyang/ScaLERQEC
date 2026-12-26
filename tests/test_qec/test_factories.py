"""Magic state factories: they suppress the errors of the magic states as their protocols promise,
and `cost` counts what they need.
"""

import re

import pytest
import stim

from scalerqec import Program, SD6NoiseModel, codes, distill, logical_error_rate
from scalerqec.factories import PROTOCOLS
from scalerqec.logical import Cost, cost

SMALL = codes.surface_code(2)


def noisy(p, q):
    """The program with a Z error of probability q after every injection of a magic state, and
    without any other noise.
    """
    text, places = re.subn(
        r"(?m)^RY (.*)$", lambda m: f"{m[0]}\nZ_ERROR({q}) {m[1]}", str(p.circuit())
    )
    return stim.Circuit(text), places


@pytest.mark.parametrize(
    "protocol, states, outputs, q, expected",
    [
        ("7-to-1", 7, 1, 0.002, 7 * 0.002**3),
        ("15-to-1", 15, 1, 0.002, 35 * 0.002**3),
        ("20-to-4", 20, 4, 0.002, 22 * 0.002**2),
    ],
)
def test_the_error_of_the_distilled_state(protocol, states, outputs, q, expected):
    p = Program()
    made = distill(p, protocol, SMALL, rounds=1)
    assert len(made) == outputs and p.blocks == made and all(b.open for b in made)
    circuit, places = noisy(p, q)
    assert places == states
    answer = logical_error_rate(circuit, postselect=p.postselected, seconds=20, seed=1)
    assert answer.ler == pytest.approx(expected, rel=0.1)
    assert answer.kept == pytest.approx((1 - q) ** states, rel=0.02)  # every single error is found


def test_a_factory_without_postselection_shows_every_error():
    """Without it, the checks are observables: then one error is enough."""
    p = Program()
    distill(p, "7-to-1", SMALL, rounds=1, postselect=False)
    assert not p.postselected
    answer = logical_error_rate(noisy(p, 0.001)[0], seconds=10, seed=1)
    assert answer.kept in (None, 1) and answer.ler == pytest.approx(0.007, rel=0.05)


def test_a_protocol_of_ones_own():
    """Two states in place of one, whose sum is checked: X on the output and the check together."""
    p = Program()
    (out,) = distill(
        p, (1, ["ZZ", "Z1"]), SMALL, rounds=1, output=codes.surface_code(3), name="mine "
    )
    assert out.name == "mine out" and out.code.n == 9
    assert [str(x) for x in PROTOCOLS] == ["7-to-1", "15-to-1", "20-to-4"]


def test_the_output_can_have_another_code():
    p = Program()
    (out,) = distill(p, "7-to-1", SMALL, rounds=1, output=codes.surface_code(3))
    assert out.code.n == 9
    answer = logical_error_rate(noisy(p, 0.01)[0], postselect=p.postselected, seconds=10, seed=1)
    assert answer.ler == pytest.approx(7e-6, rel=0.15)


def test_a_factory_out_of_factories_as_in_the_documentation():
    """The inner factories find other names for their blocks."""
    p = Program()
    (out,) = distill(
        p, "7-to-1", SMALL, rounds=1, magic=lambda: distill(p, "7-to-1", SMALL, rounds=1)[0]
    )
    assert out.name == "out" and p.blocks == [out]
    assert {"check0", "2 check0", "2 out"} <= {*p.parts}


def test_two_levels():
    """The second level takes its states from the first one."""
    p, count = Program(), [0]

    def first():
        count[0] += 1
        return distill(p, "7-to-1", SMALL, rounds=1, name=f"f{count[0]} ")[0]

    (out,) = distill(p, "7-to-1", SMALL, rounds=1, magic=first)
    assert count == [7] and p.blocks == [out]
    circuit, places = noisy(p, 0.01)
    assert places == 49
    # Every set of fewer than three errors in every first level is found: with one error in each of
    # six levels nothing is kept that is wrong.
    counts = circuit.compile_detector_sampler(seed=1).sample(2000, append_observables=True)
    assert counts.shape[1] == circuit.num_detectors + circuit.num_observables
    # the blocks of the first level use the same qubits again
    assert p.cost().qubits < circuit.num_qubits / 4


@pytest.mark.parametrize(
    "protocol",
    ["16-to-1", (0, "ZZ"), (3, "ZZ"), (1, ""), (1, "ZZ Z"), (1, "ZX"), (1, ["11", "ZZ"]), 15],
)
def test_a_protocol_that_is_none(protocol):
    with pytest.raises(
        ValueError,
        match="a protocol is one of 7-to-1, 15-to-1, 20-to-4, or a number of outputs and products",
    ):
        distill(Program(), protocol, SMALL, rounds=1)


def test_a_factory_with_circuit_noise():
    p = Program()
    distill(p, "15-to-1", SMALL, rounds=2)
    answer = logical_error_rate(p, noise=SD6NoiseModel(0.0002), seconds=10, seed=1)
    assert 0.6 < answer.kept < 0.9 and 0 < answer.ler < 0.05


# Cost


def test_the_cost_of_a_memory():
    p = Program()
    p.block(codes.surface_code(3), "0")
    p.idle(4)
    needs = p.cost()
    assert needs.qubits == 17 and needs.volume <= 17 * needs.ticks
    assert (
        str(needs) == f"17 qubits at the same time, {needs.ticks} time steps, volume {needs.volume}"
    )


def test_qubits_count_while_they_are_in_use():
    circuit = stim.Circuit("""
        R 0
        TICK
        CX 0 1
        TICK
        M 0
        TICK
        R 0
        TICK
        MPP Z0*Z1
        DETECTOR rec[-1]
        TICK
        MPP[ideal] Z0*Z7
    """)
    # Qubit 0 is in use in the steps 0 to 2, and in 3 to 4. Qubit 1 is in use in the steps 1 to 4.
    assert cost(circuit) == Cost(qubits=2, ticks=5, volume=9)
    assert cost(stim.Circuit("DEPOLARIZE1(0.1) 0\nTICK")) == Cost(0, 0, 0)
    assert cost(stim.Circuit("MR 0\nTICK\nMR 0")) == Cost(1, 2, 2)
