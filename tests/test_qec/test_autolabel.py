"""Labels of noise sources: against a replay of every fault, and against the C++ core."""

import collections

import pytest
import stim

from scalerqec import qepg
from scalerqec.Clifford.clifford import (
    CliffordCircuit,
    Measurement,
    RecordFlip,
    Reset,
    SingleQGate,
    TwoQGate,
    pauliNoise,
)
from scalerqec.QEC.autolabel import (
    TYPE0,
    TYPE1,
    TYPE2,
    TYPE3,
    auto_label_from_circuit,
    auto_label_from_stabcode,
)
from scalerqec.QEC.noisemodel import NoiseModel, SI1000NoiseModel
from scalerqec.QEC.qeccircuit import StabCode
from scalerqec.QEC.small import ShorCode, fivequbitCode, steaneCode
from scalerqec.QEC.surface import RepetitionCode, SurfaceCode

SCHEMES = ("Standard", "Flag", "Shor")
NOISE = {"sites of the old core": None, "SI1000": SI1000NoiseModel(0.01)}


def five_qubit_code():
    """Mixed checks. Only d = 1 may be declared: see test_qeccircuit.py."""
    model = fivequbitCode()
    code = StabCode(5, 1, 1)
    for stab in model.stabilizers:
        code.add_stab(stab)
    code.set_logical_Z(0, "ZZZZZ")
    return code


CODES = {
    "repetition": lambda: RepetitionCode(3),
    "surface": lambda: SurfaceCode(3),
    "steane": steaneCode,
    "shor": ShorCode,
    "five-qubit": five_qubit_code,
}


def compiled(make, scheme="Standard", noise=None, rounds=2):
    code = make()
    code.scheme, code.rounds, code.noisemodel = scheme, rounds, noise
    code.construct_circuit()
    return code


def reaches_data(gates, i, qubit, n):
    """Can a Pauli error on an ancilla after gate i put an error on a data qubit?"""
    rest = []
    for gate in gates[i + 1 :]:
        if isinstance(gate, (Measurement, Reset)) and gate.qubitindex == qubit:
            break
        if isinstance(gate, TwoQGate):
            rest.append(f"{gate.name} {gate.control} {gate.target}")
        elif isinstance(gate, SingleQGate):
            rest.append(f"{'S' if gate.name == 'P' else gate.name} {gate.qubitindex}")
    circuit = stim.Circuit("\n".join(rest))
    errors = [stim.PauliString(100) for _ in "XYZ"]
    for error, pauli in zip(errors, "XYZ"):
        error[qubit] = pauli
    return any(q < n for error in errors for q in error.after(circuit).pauli_indices())


@pytest.mark.parametrize("noise", NOISE.values(), ids=NOISE)
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("make", CODES.values(), ids=CODES)
def test_hook_errors_are_the_ancilla_errors_that_can_reach_data(make, scheme, noise):
    code = compiled(make, scheme, noise)
    labels, gates = code.label_noise(), code.circuit.gatelists
    assert labels.total == code.circuit.totalnoise > 0
    seen = collections.Counter()
    for i, gate in enumerate(gates):
        if isinstance(gate, pauliNoise) and gate._qubitindex >= code.n:
            hook = not isinstance(gate, RecordFlip) and reaches_data(
                gates, i, gate._qubitindex, code.n
            )
            assert labels.get_label(gate._noiseindex) == (TYPE2 if hook else TYPE3)
            seen[hook] += 1
    assert seen[True] and seen[False]


def test_a_separate_reset_has_the_same_labels():
    """Only waiting data qubits are new, and the reset after the last round is gone."""
    code = compiled(lambda: SurfaceCode(3), rounds=3, noise=SI1000NoiseModel(0.01))
    before = code.label_noise().category_counts()
    code.separate_reset = True
    code.construct_circuit()
    labels, gates = code.label_noise(), code.circuit.gatelists
    for i, gate in enumerate(gates):
        if isinstance(gate, pauliNoise) and gate._qubitindex >= code.n:
            hook = reaches_data(gates, i, gate._qubitindex, code.n)
            assert labels.get_label(gate._noiseindex) == (TYPE2 if hook else TYPE3)
    after = labels.category_counts()
    assert after[TYPE2] == before[TYPE2] and after[TYPE3] == before[TYPE3] - 8
    # In 2 more steps, 9 data qubits get the idle noise and the noise for waiting.
    assert sum(after.values()) - sum(before.values()) == 2 * 9 * 2 - 8


@pytest.mark.parametrize("rounds", [1, 2, 5])
def test_a_readout_error_is_never_a_hook_error(rounds):
    """In all rounds, not only in the last one (audit QB-14)."""
    code = compiled(
        lambda: SurfaceCode(3), noise=NoiseModel(0, p_meas=0.01), rounds=rounds
    )
    assert code.label_noise().category_counts() == {TYPE3: 8 * rounds, TYPE0: 9}


def test_counts_for_a_repetition_code():
    """d = 3, 3 rounds, counted by hand.

    A round has the gates 0-3, 1-4 and then 1-3, 2-4, and reads 3 and 4. Before the gates, the
    two ancillas have a source each per gate (4 hook errors) and one before the readout. A data
    source is a ghost error in front of all gates but the very first; the last 3 are the readout.
    """
    counts = (
        compiled(lambda: RepetitionCode(3), rounds=3).label_noise().category_counts()
    )
    assert counts == {TYPE2: 12, TYPE3: 6, TYPE1: 11, TYPE0: 4}


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("make", CODES.values(), ids=CODES)
def test_the_cpp_core_gives_the_same_labels(make, scheme):
    code = compiled(make, scheme)
    circuit = qepg.CliffordCircuit()
    circuit.compile_from_rewrited_stim_string(str(code.stimcirc))
    native, labels = qepg.auto_label(circuit, code.n), code.label_noise()
    names = {TYPE0: "DATA_QUBIT_ERROR", TYPE1: "GHOST_ERROR", TYPE2: "HOOK_ERROR"}
    assert native.size() == labels.total
    for i in range(labels.total):
        assert native.get(i).qubit == labels.get_entry(i).qubit
        kind = getattr(
            qepg.NoiseType, names.get(labels.get_label(i), "MEASUREMENT_ERROR")
        )
        assert native.get_type(i) == kind


@pytest.mark.parametrize("noise", NOISE.values(), ids=NOISE)
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("make", CODES.values(), ids=CODES)
def test_every_ancilla_belongs_to_the_check_that_it_measures(make, scheme, noise):
    """The gates of the ancillas of a check must reach exactly its qubits (audit QB-21)."""
    code = compiled(make, scheme, noise)
    ancillas = collections.defaultdict(set)
    for entry in code.label_noise():
        if entry.qubit >= code.n:
            ancillas[entry.context["stabilizer_index"]].add(entry.qubit)
            assert (
                entry.context["stabilizer"]
                == code.stabilizers[entry.context["stabilizer_index"]]
            )
    assert sorted(ancillas) == list(range(len(code.stabilizers)))
    pairs = [
        {t.value for t in group}
        for op in code.stimcirc.flattened()
        if op.name in ("CX", "CY", "CZ")
        for group in op.target_groups()
    ]
    for s, block in ancillas.items():
        reached = {q for pair in pairs if pair & block for q in pair if q < code.n}
        assert reached == {q for q, p in enumerate(code.stabilizers[s]) if p != "I"}


@pytest.mark.parametrize("scheme", SCHEMES)
def test_rounds(scheme):
    """A flip in round r must fire a detector of round r (audit QB-21)."""
    code = compiled(
        lambda: SurfaceCode(3), scheme, NoiseModel(0, p_meas=0.01), rounds=4
    )
    rounds = [entry.context["round"] for entry in code.label_noise()]
    width = sum(1 for _ in code.label_noise() if _.context["round"] == 0)
    assert (
        rounds
        == sorted(rounds)
        == [r for r in range(4) for _ in range(width)] + 9 * [4]
    )


def test_a_flip_of_a_noisy_measurement_belongs_to_the_round_that_ends_with_it():
    code = compiled(
        lambda: RepetitionCode(3), noise=NoiseModel(0, p_meas=0.01), rounds=2
    )
    text = (
        str(code.stimcirc)
        .replace("X_ERROR(0.01) 3 4\n", "")
        .replace("MR ", "MR(0.01) ")
    )
    code._stimcirc, code._legacy = stim.Circuit(text), None
    context = [
        (e.qubit, e.label, e.context["round"])
        for e in code.label_noise()
        if e.qubit > 2
    ]
    assert context == [(3, TYPE3, 0), (4, TYPE3, 0), (3, TYPE3, 1), (4, TYPE3, 1)]


def test_context_names_the_last_gate():
    circuit = CliffordCircuit(3)
    circuit.compile_from_noisy_stim_circuit_str(
        """
        R 0 1 2
        DEPOLARIZE1(0.1) 0
        CX 0 2
        DEPOLARIZE2(0.1) 0 2
        CZ 1 2
        S 1
        X_ERROR(0.1) 0 1
        MR(0.1) 2
        X_ERROR(0.1) 2 0
        CZ 2 0
        M(0.1) 0
        """
    )
    entries = list(auto_label_from_circuit(circuit, 2))
    first = {"gate": "CNOT", "control": 0, "target": 2}
    second = {"gate": "CZ", "control": 1, "target": 2}
    assert [(e.qubit, e.label, e.context) for e in entries] == [
        (0, TYPE0, {}),  # before the first coupling
        (0, TYPE1, first),
        (2, TYPE2, first),
        (0, TYPE1, first),
        (1, TYPE0, second),  # no coupling ahead
        (2, TYPE3, {}),  # the flip of the outcome, although a coupling follows
        (2, TYPE2, {}),
        (0, TYPE0, first),  # after the last readout of an ancilla
        (0, TYPE0, {}),
    ]


def test_circuits_that_cannot_be_labelled_are_refused():
    code = SurfaceCode(3)
    with pytest.raises(ValueError, match="construct_circuit"):
        auto_label_from_stabcode(code)
    code.scheme = "Knill"
    code.construct_circuit()
    with pytest.raises(ValueError, match="Knill"):
        code.label_noise()
    two = StabCode(4, 2, 2)
    two.add_stab("XXXX")
    two.add_stab("ZZZZ")
    two.set_logical_Z(0, "ZZII")
    two.set_logical_Z(1, "ZIZI")
    two.construct_circuit()
    with pytest.raises(ValueError, match="one logical observable"):
        two.label_noise()


@pytest.mark.parametrize("measurement", ["MZZ 0 1", "MPP Z0*Z1", "REPEAT 2 {\nMXX 0 1\n}"])
def test_parity_measurements_of_data_and_ancillas_are_left_to_the_core(measurement):
    """This circuit class replaces them by gates that are no part of the syndrome extraction. They were called couplings, and their wrong results hook errors."""
    circuit = CliffordCircuit(3)
    circuit.compile_from_stim_circuit_str(f"R 0 1 2\n{measurement}\nM 0 1 2")
    with pytest.raises(ValueError, match="Use qepg.auto_label"):
        auto_label_from_circuit(circuit, 1)
    labels = auto_label_from_circuit(circuit, 2)  # both are data qubits now
    assert labels.total == circuit.totalnoise > 0
