"""Noise that silently does not come is the worst mistake: the logical error rate is too small, and nobody is told."""

import re

import pytest
import stim

from scalerqec import (
    EM3NoiseModel,
    NoiseModel,
    SD6NoiseModel,
    SI1000NoiseModel,
    SIDNoiseModel,
)
from scalerqec.logicalq import noise
from scalerqec.logicalq._meaning import Qubits
from scalerqec.logicalq.library import LIBRARY, Color, Surface, bicycle
from scalerqec.logicalq.rounds import bicycle_round, checks_round, direct_round, memory_program

pytestmark = pytest.mark.usefixtures("without_lean")

MODELS = {
    "SI1000": SI1000NoiseModel(0.001),
    "SD6": SD6NoiseModel(0.001),
    "SID": SIDNoiseModel(0.001),
    "EM3": EM3NoiseModel(0.001),
    "gates": NoiseModel(0.001),
    "at round": noise("""
        noise Between (p : ℝ) ⊨ p ≤ 1/2 ≔
          at round ↦ depolarize(p) ; joint, measure ↦ flip_result(p) ; gate₁, gate₂, reset ↦ nothing
    """)(p=0.001).compile(unproved=True),
}
OF_THE_LIBRARY = [name for name in LIBRARY if "Round" in name]
OTHERS = {
    "bicycle_round": lambda: bicycle_round(bicycle(6, 3, "1 + x + y", "1 + x^2 + y^2", d=2)),
    "checks_round": lambda: checks_round(Color(3), None),
    "direct_round": lambda: direct_round(Surface(3)),
}
ROUNDS = 4
REFUSED = "no parity measurement|no two-qubit gate|has no rule for|nothing says where the rounds"


def both_kinds(name):
    """The rounds between perfect measurements, and the whole memory as one program."""
    if name in OTHERS:
        made = one = OTHERS[name]()
        sizes = []
    else:
        made = LIBRARY[name]
        sizes = [4 if "Stability" in name else 3] * len(made.missing)
        one = made(*sizes)
    yield one, one.trial(ROUNDS, unproved=True)
    if "Stability" not in name:  # there is no logical qubit that a memory could keep
        whole = memory_program(made)(*sizes, ROUNDS)
        yield whole, whole.trial(unproved=True)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("name", [*OF_THE_LIBRARY, *OTHERS])
def test_every_data_qubit_has_an_error_in_every_round(name, model):
    """Or the model is refused, because it has no rule for this round."""
    tested = 0
    for q, experiment in both_kinds(name):
        made = q.cases[0]
        blocks = [v for v in made.inputs.values() if isinstance(v, Qubits)]
        data = {i for block in blocks for i in block} or made.data
        assert data
        try:
            circuit = experiment.circuit(MODELS[model]).flattened()
        except ValueError as error:
            assert re.search(REFUSED, str(error))
            continue
        rounds, measured = [set()], False
        for op in circuit:
            kind = stim.gate_data(op.name)
            if kind.produces_measurements:
                measured = True
            elif kind.is_noisy_gate:
                rounds[-1] |= {t.value for t in op.targets_copy()}
            elif measured and op.name == "TICK":
                rounds.append(set())
                measured = False
        often = min(sum(i in some for some in rounds) for i in data)
        if (name, model) == ("direct_round", "gates"):
            assert (
                often < ROUNDS
            )  # a parity measurement has only a wrong result, as its documentation says
        else:
            assert often >= ROUNDS
        tested += 1
    assert tested or name == "direct_round" or model == "EM3"  # EM3 has no gates
