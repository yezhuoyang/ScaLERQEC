"""StabCode.to_qiskit, by translating the result back to Stim.

The tests run with a stand-in for Qiskit that records the calls, and with the real package
if it is installed.
"""

import sys
import types

import pytest
import stim

from scalerqec.QEC.noisemodel import SD6NoiseModel
from scalerqec.QEC.qeccircuit import StabCode
from scalerqec.QEC.small import ShorCode, steaneCode
from scalerqec.QEC.surface import RepetitionCode, SurfaceCode


class Register(list):
    def __init__(self, size, name):
        super().__init__((name, i) for i in range(size))
        self.name = name


class Recorder:
    """The part of qiskit.QuantumCircuit that is used here and in the test."""

    def __init__(self, *registers):
        self.qregs, self.cregs = list(registers[:-1]), [registers[-1]]
        self.qubits = [q for r in self.qregs for q in r]
        self.data = []

    def find_bit(self, bit):
        places = self.cregs[0] if bit[0] == self.cregs[0].name else self.qubits
        return types.SimpleNamespace(index=places.index(bit))

    def _add(self, name, qubits, clbits=()):
        operation = types.SimpleNamespace(name=name)
        self.data.append(
            types.SimpleNamespace(operation=operation, qubits=qubits, clbits=clbits)
        )

    def measure(self, qubit, clbit):
        self._add("measure", [qubit], [clbit])

    def barrier(self):
        self._add("barrier", self.qubits)

    def __getattr__(self, name):
        if name not in ("h", "s", "cx", "cy", "cz", "reset"):
            raise AttributeError(name)
        return lambda *qubits: self._add(name, qubits)


@pytest.fixture(params=["stand-in", "qiskit"])
def qiskit(request, monkeypatch):
    if request.param == "qiskit":
        pytest.importorskip("qiskit")
    else:
        fake = types.ModuleType("qiskit")
        fake.QuantumRegister = fake.ClassicalRegister = Register
        fake.QuantumCircuit = Recorder
        monkeypatch.setitem(sys.modules, "qiskit", fake)


def back_to_stim(circuit):
    """Gates, with the detectors and observables at the end."""
    names = {"reset": "R", "barrier": "TICK"}
    result, clbits = stim.Circuit(), []
    for op in circuit.data:
        name = op.operation.name
        qubits = [circuit.find_bit(q).index for q in op.qubits]
        if name == "measure":
            result.append("M", qubits)
            clbits.append(circuit.find_bit(op.clbits[0]).index)
        else:
            result.append(
                names.get(name, name.upper()), [] if name == "barrier" else qubits
            )
    assert clbits == list(range(len(circuit.cregs[0])))
    marks = [("DETECTOR", d, ()) for d in circuit._scalerqec_detectors]
    marks += [
        ("OBSERVABLE_INCLUDE", o, int(o["name"][1:]))
        for o in circuit._scalerqec_observables
    ]
    for kind, mark, args in marks:
        result.append(
            kind, [stim.target_rec(b - len(clbits)) for b in mark["clbits"]], args
        )
    return result


def y_checks():
    """A code that needs CY in the coupling, with k = 2."""
    code = StabCode(4, 2, 2)
    code.add_stab("YYYY")
    code.add_stab("ZZZZ")
    code.set_logical_Z(0, "ZZII")
    code.set_logical_Z(1, "ZIZI")
    return code


@pytest.mark.parametrize("scheme", ["Standard", "Flag", "Shor", "Knill"])
@pytest.mark.parametrize(
    ("make", "basis"),
    [
        *(
            (make, basis)
            for make in (steaneCode, ShorCode, lambda: SurfaceCode(3))
            for basis in "ZX"
        ),
        (y_checks, "Z"),
    ],
)
def test_the_circuit_is_the_same(qiskit, make, scheme, basis):
    code = make()
    code.scheme, code.basis, code.rounds = scheme, basis, 2
    code.construct_circuit()
    circuit, ideal = code.to_qiskit(), code.stimcirc
    assert [(r.name, len(r)) for r in circuit.qregs] == [
        ("data", code.n),
        ("anc", ideal.num_qubits - code.n),
    ]
    if make is y_checks:
        used = {op.operation.name for op in circuit.data}
        assert "cy" in used
    assert [o["name"] for o in circuit._scalerqec_observables] == [
        f"o{j}" for j in range(code.k)
    ]
    again = back_to_stim(circuit)
    assert again.num_ticks == ideal.num_ticks
    # Same faults, same detectors: put an error of every kind on every qubit in every step.
    noisy, noisy_again = stim.Circuit(), stim.Circuit()
    everywhere = stim.CircuitInstruction("DEPOLARIZE1", range(ideal.num_qubits), [0.01])
    for source, result in (ideal.flattened(), noisy), (again, noisy_again):
        for op in source:
            result.append(op)
            if op.name == "TICK":
                result.append(everywhere)
    model = noisy.detector_error_model()
    assert model.num_errors > 0
    assert model.approx_equals(noisy_again.detector_error_model(), atol=1e-12)
    # The parities are 0 without faults, not only constant.
    sample = again.compile_sampler().sample(8)
    detectors, observables = again.compile_m2d_converter(
        skip_reference_sample=True
    ).convert(measurements=sample, separate_observables=True)
    assert not detectors.any() and not observables.any()


def test_noise_is_left_out(qiskit):
    code = RepetitionCode(3)
    code.noisemodel = SD6NoiseModel(0.01)
    code.construct_circuit()
    assert (
        back_to_stim(code.to_qiskit()).num_measurements
        == code.stimcirc.num_measurements
    )


def test_an_operation_without_a_qiskit_form_is_refused(qiskit):
    """The compiler of StabCode writes none today; a later one must not lose gates here."""
    code = RepetitionCode(3)
    code.construct_circuit()
    code._stimcirc = stim.Circuit("R 0 1 2 3 4\nMZZ 0 1")
    with pytest.raises(ValueError, match="No Qiskit form for 'MZZ 0 1'"):
        code.to_qiskit()


def test_it_must_be_compiled(qiskit):
    with pytest.raises(RuntimeError, match="construct_circuit"):
        RepetitionCode(3).to_qiskit()


def test_without_qiskit_there_is_a_clear_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "qiskit", None)
    code = RepetitionCode(3)
    code.construct_circuit()
    with pytest.raises(ImportError, match=r"scalerqec\[qiskit\]"):
        code.to_qiskit()
