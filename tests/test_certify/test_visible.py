"""Leaving out the faults that flip nothing: compared with all runs of small circuits, with Stim,
and with what Lean accepts.
"""

import re
from collections import defaultdict
from fractions import Fraction

import numpy as np
import pytest
import stim

from scalerqec.certify import Certificate, LeanError, certify, lean, visible
from scalerqec.certify.codes import capacity, phenomenological
from scalerqec.certify.model import (
    Fault,
    Program,
    Unsupported,
    circuit_text,
    plain_model,
    read_circuit,
)
from scalerqec.certify.strata import Noise
from scalerqec.certify.visible import program_text, visible_part

from .test_model import EVERYTHING, ONE, TWO, compare_with_stim
from .test_strata import CHANNELS, EXCLUSIVE, THREE, surface, true_rate

FEW = {
    "certain": (2, "R 0 1\nZ_ERROR(1) 0\nX_ERROR(0.125) 0\nY_ERROR(1) 1\nM 0 1\nDETECTOR rec[-2]"),
    "same effect": (
        1,
        "R 0\nPAULI_CHANNEL_1(0.25, 0.25, 0.5) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]",
    ),
    "no detectors": (1, "R 0\nDEPOLARIZE1(0.03) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"),
    "nothing to see": (4, "R 0\nDEPOLARIZE1(0.03) 0\nM(0.5) 0"),
    "reset": (
        1,
        "R 0 1\nX_ERROR(0.25) 0\nCX 0 1\nX_ERROR(0.5) 0\nR 0\nM 0 1\nDETECTOR rec[-1]\nDETECTOR rec[-2]",
    ),
    "together": (
        8,
        "R 0 1\nE(0.25) X0 X1\nE(0.25) X0 Z1\nDEPOLARIZE2(0.15) 0 1\nM 0 1\nDETECTOR rec[-1] rec[-2]",
    ),
    "twice": (1, "R 0 1\nE(0.25) X0 X1 X0\nE(0.25) X0 Y0\nE(0.25) Z1 X1\nM 0 1\nDETECTOR rec[-1]"),
    "zero": (
        4,
        "R 0 1\nPAULI_CHANNEL_1(0.25, 0, 0.5) 0 1\nX_ERROR(0) 0\nM(0) 0\nM(0.25) 1\nDETECTOR rec[-2]",
    ),
    "wide": (
        4,
        "R 0 1 2 3\nH 0 1 2 3\nE(0.25) X0 X1 X2 X3\nH 0 1 2 3\nM(0.125) 0 1 2 3\nDETECTOR rec[-1]\n"
        "OBSERVABLE_INCLUDE(1) rec[-1]",
    ),
    "only observables": (
        1,
        "R 0 1 2\nX_ERROR(0.25) 0 1 2\nM 0 1 2\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2] rec[-2]\n"
        "OBSERVABLE_INCLUDE(1) rec[-3]",
    ),
}
"""Small circuits in which something is special about the hidden faults, and the number of these
faults.
"""

HAMMING = np.array(
    [[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]], dtype=np.uint8
)
LOGICAL = np.ones((1, 7), dtype=np.uint8)


def everything() -> stim.Circuit:
    """All instructions that the reader knows."""
    one = "\n".join(f"{name} {i % 7}" for i, name in enumerate(ONE))
    two = "\n".join(f"{name} {i % 7} {(i + 3) % 7}" for i, name in enumerate(TWO))
    return stim.Circuit(EVERYTHING.replace("@ONE@", one).replace("@TWO@", two))


def random_noise(rng: np.random.Generator, qubits: int = 3, length: int = 25) -> stim.Circuit:
    """Gates, resets, measurements and all kinds of noise at random. Some results belong to
    detectors or observables.
    """
    out = stim.Circuit()
    for _ in range(length):
        a, b = (int(q) for q in rng.permutation(qubits)[:2])
        p = [round(float(x), 3) for x in 0.9 * rng.dirichlet(np.ones(15)) * rng.integers(0, 2, 15)]
        kind = rng.integers(11)
        if kind < 3:
            out.append(str(rng.choice(["H", "S", "R"])), [a])
        elif kind < 5:
            out.append(str(rng.choice(["CX", "CZ"])), [a, b])
        elif kind == 5 and out.num_measurements < 3:
            out.append(str(rng.choice(["M", "MR", "MX", "MPAD"])), [0], p[0])
        elif kind == 6:
            out.append(
                str(rng.choice(["X_ERROR", "Y_ERROR", "Z_ERROR", "DEPOLARIZE1"])), [a, b], p[0]
            )
        elif kind == 7:
            out.append("PAULI_CHANNEL_1", [a], p[:3])
        elif kind == 8:
            out.append("PAULI_CHANNEL_2", [a, b], p)
        elif kind == 9:
            out.append("DEPOLARIZE2", [a, b], p[0])
        elif kind == 10:
            out += stim.Circuit(
                f"E({p[0]}) "
                + " ".join(f"{rng.choice(list('XYZ'))}{q}" for q in rng.permutation(qubits))
            )
    out.append("M", range(qubits))
    for k in range(3):
        some = [
            stim.target_rec(-1 - int(i))
            for i in np.flatnonzero(rng.random(out.num_measurements) < 0.4)
        ]
        if k < 2:
            out.append("DETECTOR", some)
        else:
            out.append("OBSERVABLE_INCLUDE", some, 0)
    return out


def outcomes(program: Program) -> dict[tuple[int, ...], Fraction]:
    """The probability of each value of the detectors and observables. This follows the definition
    ``outcome`` in Lean, but it treats all runs together that have the same difference to the run
    without faults.
    """
    frames = {(0, 0, 0): Fraction(1)}
    for op in program.ops:
        after: defaultdict[tuple[int, int, int], Fraction] = defaultdict(Fraction)
        for (x, z, m), chance in frames.items():
            kind = op[0]
            if kind == "noise":
                for f in op[1]:
                    a, b, c = x, z, m
                    for q in f.x:
                        a ^= 1 << q
                    for q in f.z:
                        b ^= 1 << q
                    for i in f.m:
                        c ^= 1 << i
                    after[a, b, c] += chance * f.p
                chance *= 1 - sum(f.p for f in op[1])
            elif kind == "H":
                turn = ((x ^ z) >> op[1] & 1) << op[1]
                x, z = x ^ turn, z ^ turn
            elif kind == "S":
                z ^= (x >> op[1] & 1) << op[1]
            elif kind == "CX":
                x, z = x ^ ((x >> op[1] & 1) << op[2]), z ^ ((z >> op[2] & 1) << op[1])
            elif kind == "CZ":
                z ^= ((x >> op[2] & 1) << op[1]) ^ ((x >> op[1] & 1) << op[2])
            elif kind == "R":
                x, z = x & ~(1 << op[1]), z & ~(1 << op[1])
            else:
                m ^= (x >> op[1] & 1) << op[2]
            after[x, z, m] += chance
        frames = {frame: chance for frame, chance in after.items() if chance}
    out: defaultdict[tuple[int, ...], Fraction] = defaultdict(Fraction)
    for (_, _, m), chance in frames.items():
        out[
            tuple(
                sum(m >> i & 1 for i in some) % 2
                for some in program.detectors + program.observables
            )
        ] += chance
    return dict(out)


def shape(program: Program) -> list:
    """The operations without the probabilities."""
    return [("noise", [f[1:] for f in op[1]]) if op[0] == "noise" else op for op in program.ops]


def faults(program: Program) -> list[Fault]:
    return [f for op in program.ops if op[0] == "noise" for f in op[1]]


def check_text(program: Program, rounding: float = 0) -> stim.Circuit:
    """Write the circuit, read it again, and compare."""
    circuit = stim.Circuit(program_text(program))
    again = read_circuit(circuit)
    assert shape(again) == shape(program)
    assert (again.detectors, again.observables, again.results) == (
        program.detectors,
        program.observables,
        program.results,
    )
    assert all(abs(f.p - g.p) <= rounding * g.p for f, g in zip(faults(again), faults(program)))
    return circuit


def mechanisms(circuit: stim.Circuit) -> dict[str, float]:
    """The errors in Stim's error model. Each of them flips something."""
    return {
        str(e.targets_copy()): e.args_copy()[0]
        for e in plain_model(circuit).flattened()
        if e.type == "error"
    }


class TestText:
    """A program as a Stim circuit."""

    def test_everything(self):
        """The probabilities of whole channels are finite decimal numbers. Those of some of their
        faults may not be.
        """
        program = read_circuit(everything())
        assert len(program.ops) > 200 and program.results > 20
        check_text(program)
        check_text(visible_part(program), 1e-15)

    @pytest.mark.parametrize(
        "circuit",
        [
            *(THREE, CHANNELS, EXCLUSIVE, surface(2), surface(3, 1e-4, 5)),
            capacity(HAMMING, HAMMING, LOGICAL, 0.01, noise="DEPOLARIZE1"),
            phenomenological(HAMMING, HAMMING, LOGICAL, 3, 0.001, 0.002, noise="DEPOLARIZE1"),
        ],
    )
    def test_noise_models(self, circuit):
        program = read_circuit(circuit)
        check_text(program)
        seen = check_text(visible_part(program), 1e-15)
        assert (seen.num_detectors, seen.num_observables) == (
            circuit.num_detectors,
            circuit.num_observables,
        )
        compare_with_stim(seen)

    @pytest.mark.parametrize(
        "task",
        ["surface_code:unrotated_memory_x", "repetition_code:memory", "color_code:memory_xyz"],
    )
    def test_generated(self, task):
        """Stim finds the same symptoms for both circuits. It treats exclusive faults as independent
        ones, up to tiny terms.
        """
        circuit = stim.Circuit.generated(
            task,
            distance=3,
            rounds=3,
            after_clifford_depolarization=1e-4,
            before_measure_flip_probability=2e-4,
        )
        check_text(read_circuit(circuit))
        seen = check_text(visible_part(read_circuit(circuit)), 1e-15)
        assert mechanisms(seen) == pytest.approx(mechanisms(circuit), abs=1e-7)

    def test_random(self):
        rng = np.random.default_rng(1)
        for _ in range(200):
            check_text(read_circuit(random_noise(rng)))

    def test_constants(self):
        """Results without a qubit, before, between and behind the others."""
        circuit = stim.Circuit(
            "MPAD 0 1\nMPAD(0.25) 0\nM(0.125) 3\nMPAD 0\nM 3\nMPAD(0.5) 1 0\nMPAD 0\nDETECTOR rec[-6] rec[-1]"
        )
        seen = check_text(read_circuit(circuit))
        assert str(seen).splitlines()[:4] == ["MPAD 0 0", "MPAD(0.25) 0", "M(0.125) 3", "MPAD 0"]
        assert seen.num_measurements == 9

    def test_short(self):
        """Equal operations share a line, and channels with all faults keep their names."""
        text = "R 0 1\nX_ERROR(0.001) 0 1\nDEPOLARIZE2(0.001) 0 1 3 2\nDEPOLARIZE1(0.1) 1 0\n"
        text += "M(0.002) 0 1\nDETECTOR rec[-1] rec[-2]\n"
        assert program_text(read_circuit(stim.Circuit(text))) == text

    @pytest.mark.parametrize(
        "some",
        [
            [Fault(Fraction(1, 2), (0,), (), (0,))],
            [
                Fault(Fraction(1, 4), (0,), ()),
                Fault(Fraction(1, 4), (1,), ()),
                Fault(Fraction(1, 4), (2,), ()),
            ],
            [Fault(Fraction(1, 4), (), (0,)), Fault(Fraction(1, 4), (0,), ())],
        ],
    )
    def test_no_such_instruction(self, some):
        with pytest.raises(Unsupported, match="cannot describe"):
            program_text(Program([("noise", some)]))

    def test_late_flip(self):
        with pytest.raises(Unsupported, match="some time after"):
            program_text(
                Program(
                    [("M", 0, 0), ("H", 0), ("noise", [Fault(Fraction(1, 2), (), (), (0,))])],
                    results=1,
                )
            )


class TestPart:
    """The visible part of a circuit."""

    @pytest.mark.parametrize("name", FEW)
    def test_special(self, name):
        hidden, text = FEW[name]
        program = read_circuit(stim.Circuit(text))
        part = visible_part(program)
        assert len(faults(program)) - len(faults(part)) == hidden
        assert outcomes(part) == outcomes(program)
        check_text(part, 1e-15)

    def test_random(self):
        """The same distribution of the detectors and observables, as exact fractions, and so the
        same rate for each decoder.
        """
        rng = np.random.default_rng(2)
        fewer = 0
        for _ in range(100):
            program = read_circuit(random_noise(rng))
            part = visible_part(program)
            assert outcomes(part) == outcomes(program)
            fewer += len(faults(program)) - len(faults(part))
            # each of them is visible: without the others, it changes something
            for f in faults(part)[::5]:
                alone = [
                    ("noise", [g._replace(p=Fraction(f is g)) for g in op[1]])
                    if op[0] == "noise"
                    else op
                    for op in part.ops
                ]
                assert any(
                    map(
                        any,
                        outcomes(Program(alone, part.detectors, part.observables, part.results)),
                    )
                )
        assert fewer > 500

    def test_nothing_hidden(self):
        program = read_circuit(THREE)
        assert visible_part(program) == program

    def test_fewer_faults(self):
        """In a single round of the surface code, a third of the faults are hidden."""
        program = read_circuit(surface(1))
        full, part = Noise(program), Noise(visible_part(program))
        assert part.total.sum() < 0.6 * full.total.sum()
        assert part.weight[2] < 0.4 * full.weight[2]
        assert visible_part(visible_part(program)) == visible_part(program)

    def test_no_noise_left(self):
        noise = Noise(visible_part(read_circuit(stim.Circuit(FEW["nothing to see"][1]))))
        assert noise.weight.tolist() == [1]


HEAD = "import LerProof.LoadHidden\nimport LerProof.Show\nopen DecoderProof LerProof\n"

BASE = """R 0 1 2
DEPOLARIZE1(0.03) 0
X_ERROR(0.01) 1
X_ERROR(0.02) 2
CX 0 2
Z_ERROR(0.03) 2
M 0 1 2
DETECTOR rec[-1]
DETECTOR rec[-1] rec[-3]
OBSERVABLE_INCLUDE(0) rec[-2]
OBSERVABLE_INCLUDE(1) rec[-3]
"""
"""A bit flip of qubit 0 flips a detector and an observable, one of qubit 1 only an observable, and
one of qubit 2 two detectors.
"""

GOOD = BASE.replace("DEPOLARIZE1(0.03)", "PAULI_CHANNEL_1(0.01, 0.01, 0)").replace(
    "Z_ERROR(0.03) 2\n", ""
)

SOME = {
    "all": (BASE, BASE),
    "most": (BASE, BASE.replace("DEPOLARIZE1(0.03)", "PAULI_CHANNEL_1(0.01, 0.01, 0)")),
    "rounded": (
        BASE.replace("0.03", "0.001"),
        GOOD.replace("0.01, 0.01, 0", "0.0003333333333333333, 0.00033333333333333333, 0"),
    ),
    "second": (
        BASE.replace("Z_ERROR", "Z_ERROR(0.1) 2\nZ_ERROR"),
        GOOD.replace("M 0", "Z_ERROR(0.03) 2\nM 0"),
    ),
}
"""Circuits that lack only some of the hidden faults. In the last one, this is the first of two
equal faults, and the other one has another probability.
"""

SPOILED = {
    "detector": (
        GOOD.replace("PAULI_CHANNEL_1(0.01, 0.01, 0)", "X_ERROR(0.01)"),
        "Y0 .*flips detector 0, observable 1",
    ),
    "observable": (
        GOOD.replace("X_ERROR(0.01) 1\n", ""),
        "the fault X1 .*is left out, but it flips observable 0",
    ),
    "two": (
        GOOD.replace("X_ERROR(0.02) 2\n", ""),
        "the fault X2 .*is left out, but it flips detector 0, detector 1",
    ),
    "probability": (
        GOOD.replace("0.02", "0.0200000001"),
        "the fault X2 .*has the probability .* instead of 1/50",
    ),
    "gate": (GOOD.replace("CX 0 2", "CZ 0 2"), "the circuits differ at operation"),
    "more": (GOOD.replace("CX", "Z_ERROR(0.1) 1\nCX"), "the circuits differ at operation"),
    "sets": (
        GOOD.replace("OBSERVABLE_INCLUDE(1)", "OBSERVABLE_INCLUDE(2)"),
        "different detectors or observables",
    ),
}


def hidden_pair(folder, name, full, part):
    """Two files, and the command that compares them."""
    (folder / f"{name}.stim").write_text(full, encoding="utf8")
    (folder / f"{name}visible.stim").write_text(part, encoding="utf8")
    return f'circuit_hidden {name}.full "{name}.stim" from {name}.sample "{name}visible.stim"\n'


@pytest.mark.usefixtures("library")
class TestCommand:
    """The command ``circuit_hidden``."""

    def test_good(self, tmp_path):
        """Special circuits, all instructions, and nothing hidden. Lean then has the circuits that
        are meant.
        """
        circuits = {f"c{i}": stim.Circuit(text) for i, (_, text) in enumerate(FEW.values())}
        circuits |= {
            "all": everything(),
            "three": THREE,
            "channels": CHANNELS,
            "surface": surface(2),
            "base": stim.Circuit(BASE),
        }
        circuits["none"] = stim.Circuit("R 0\nM 0\nDETECTOR rec[-1]")
        text = HEAD
        for name, circuit in circuits.items():
            text += hidden_pair(
                tmp_path,
                name,
                circuit_text(circuit),
                program_text(visible_part(read_circuit(circuit))),
            )
            text += "".join(
                f'show_statement {name}.{which} "{name}{which}.txt"\n'
                for which in ("full", "sample")
            )
            text += f"example (D : Nat → Nat) : {name}.full.circuit.ler D = {name}.sample.circuit.ler D := {name}.full.same D\n"
            text += f"#print axioms {name}.full.same\n"
        (tmp_path / "Good.lean").write_text(text, encoding="utf8")
        said = lean.compile_file(tmp_path, "Good").messages
        for name, circuit in circuits.items():
            program = read_circuit(circuit)
            assert lean.differences(tmp_path / f"{name}full.txt", program, None) == []
            assert (
                lean.differences(tmp_path / f"{name}sample.txt", visible_part(program), None) == []
            )
            assert lean.axioms_of(said, f"{name}.full.same") <= lean.AXIOMS

    def test_spoiled(self, tmp_path):
        """Files that are not the visible part of the circuit."""
        text = HEAD + "".join(
            hidden_pair(tmp_path, name, *files)
            for name, files in {"good": (BASE, GOOD), **SOME}.items()
        )
        for name, (other, _) in SPOILED.items():
            assert other != GOOD
            text += hidden_pair(tmp_path, name, BASE, other)
        (tmp_path / "Spoiled.lean").write_text(text, encoding="utf8")
        with pytest.raises(LeanError) as e:
            lean.compile_file(tmp_path, "Spoiled")
        errors = str(e.value).splitlines()[1:]
        assert len(errors) == len(SPOILED)  # and none for the good ones
        for error, (_, reason) in zip(errors, SPOILED.values()):
            assert re.search(reason, error)


@pytest.fixture(scope="module")
def proof(library, tmp_path_factory):
    """A certificate of the chain route."""
    folder = tmp_path_factory.mktemp("proof")
    certify(surface(1), route="chain", directory=folder, shots=0)
    return Certificate.load(folder)


def name_of(out: Certificate) -> str:
    """The names of the files begin with this."""
    return re.search(r"on the circuit (\w+)\.stim", out.claims[0].text)[1]


class TestClaim:
    """Samples from the visible part of a circuit, and a theorem about the whole circuit."""

    def test_surface_code(self, proof):
        out = proof.stratified(shots=20_000, seed=1)
        name, folder = name_of(out), proof.directory
        assert true_rate(1e-3) < out.limit < 1.35 * true_rate(1e-3)
        assert [c.theorem for c in out.claims] == ["stratified_limit", "stratified_same"]
        assert out.axioms == sorted(lean.AXIOMS)
        assert out.claims[1].text.startswith(
            f"{name}visible.stim lacks 153 of the 453 faults of {name}.stim: "
        )
        assert any(f"drawn from {name}visible.stim; Lean cannot check this" in n for n in out.notes)
        claim = (folder / f"{name}Claim.lean").read_text(encoding="utf8")
        assert (
            " < full.circuit.ler D) :" in claim
            and "    atMost (sample.circuit.rateFrom D 2) 20000 " in claim
        )
        assert "full.circuit.ler D = sample.circuit.ler D" in claim
        program = read_circuit(surface(1))
        for file, some in [("statement", program), ("visiblestatement", visible_part(program))]:
            assert lean.differences(folder / f"{name}{file}.txt", some, None) == []

        # another file for the visible part
        path = folder / f"{name}visible.stim"
        text = path.read_text(encoding="utf8")
        assert "X_ERROR(0.001)" in text
        path.write_text(text.replace("X_ERROR(0.001)", "X_ERROR(0.002)", 1), encoding="utf8")
        with pytest.raises(LeanError, match="has the probability"):
            lean.compile_file(folder, f"{name}Proof")

    def test_other_samples(self, proof, monkeypatch):
        """Lean accepts a file with some hidden faults, but then the samples are not from this
        circuit.
        """
        monkeypatch.setattr(visible, "program_text", lambda part: circuit_text(surface(1)))
        with pytest.raises(LeanError, match="the samples are from another circuit"):
            proof.stratified(shots=1000, seed=1)

    def test_other_noise(self, proof):
        """Stronger noise, and some faults of the certified circuit are missing."""
        circuit = stim.Circuit(
            "\n".join(line for line in str(surface(1, 0.01)).splitlines() if "X_ERROR" not in line)
        )
        out = proof.stratified(circuit, shots=20_000, seed=2)
        assert len(out.claims) == 2 and true_rate(1e-3) < out.limit < true_rate(1e-2)
        assert (
            lean.differences(
                proof.directory / f"{name_of(out)}statement.txt", read_circuit(circuit), None
            )
            == []
        )

    def test_only_hidden_faults(self, proof):
        """The noise of this circuit can flip nothing at all, so there is nothing to sample, and no
        decoder fails.
        """
        lines = str(surface(1)).splitlines()
        last = max(k for k, line in enumerate(lines) if "DEPOLARIZE1" in line)
        lines[last] = lines[last].replace("DEPOLARIZE1(0.001)", "Z_ERROR(0.25)")
        circuit = stim.Circuit(
            "\n".join(line for line in lines if "X_ERROR" not in line and "DEPOLARIZE" not in line)
        )
        assert faults(read_circuit(circuit)) and not faults(visible_part(read_circuit(circuit)))
        with pytest.raises(
            Unsupported, match="no run of this circuit has 2 faults that flip something"
        ):
            proof.stratified(circuit)

    def test_always_wrong(self, library, tmp_path):
        """Two bit flips always defeat a code with three bits, so every run with two visible faults
        or more is a failure. Such a sample excludes no failure rate, and Lean says so.
        """
        circuit = stim.Circuit(str(THREE).replace("X_ERROR(0.01)", "DEPOLARIZE1(0.015)"))
        certify(circuit, route="chain", directory=tmp_path, shots=0)
        with pytest.raises(LeanError, match="1000 failures in 1000 shots exclude no failure rate"):
            Certificate.load(tmp_path).stratified(shots=1000, seed=1)

    def test_switched_off(self, proof):
        """All faults count, and the files are the same as for a circuit without hidden faults."""
        out = proof.stratified(shots=5000, seed=1, visible=False)
        assert [c.theorem for c in out.claims] == ["stratified_limit"]
        assert not (proof.directory / f"{name_of(out)}visible.stim").exists()
        assert "full" not in (proof.directory / f"{name_of(out)}Claim.lean").read_text(
            encoding="utf8"
        )
