"""The exact sum against density matrices, single shots, itself without joining, and Stim."""

import importlib.util

import numpy as np
import pytest
import stim

from scalerqec import NoiseModel, SI1000NoiseModel
from scalerqec.feedback import PathSum, dynamic, run
from scalerqec.feedback.exact import Walk
from scalerqec.feedback.reading import Reading

from .branches import ends
from .five import memory
from .programs import QUBITS, program, source


def law(walk):
    """All that a walk says, in the form of `ends`."""
    out = {}
    for values, p in walk.values:
        key = tuple(sorted(values.items()))
        out[key] = out.get(key, 0) + p
    out["fail"], out["discard"], out["limit"] = walk.failed, walk.discarded, walk.limit
    return out | walk.counts


def reference(found, counts):
    out = {"fail": 0.0, "discard": 0.0, "limit": 0.0}
    for end, p in found.items():
        if end and isinstance(end[0], str):
            out[end[0]] += p
            out["limit"] += p * end[1]
        else:
            out[end] = p
    return out | counts


def same(a, b, error=1e-12):
    return all(abs(a.get(k, 0) - b.get(k, 0)) < error for k in a.keys() | b.keys())


@pytest.mark.parametrize("first", range(0, 30, 5))
def test_random_programs(first):
    done = 0
    for seed in range(first, first + 5):
        p = program(seed)
        for ideal in (True, False):
            found = ends(p, QUBITS, ideal=ideal, most=25)
            joined = law(Walk(Reading(p), ideal=ideal))
            assert same(joined, law(Walk(Reading(p, join=False), ideal=ideal))), seed
            if found:
                done += 1
                assert same(joined, reference(*found)), seed
    assert done


@pytest.mark.parametrize("model", [NoiseModel(0.02, p_idle=0.05), SI1000NoiseModel(0.02)])
def test_noise_model(model):
    """Every text is a time step, in which all qubits from before wait too."""

    @dynamic(wait=1, most=3)
    def f(c):
        c("R 0 1")
        c("H 0")
        bad = c("CX 0 1\nTICK\nM 1")
        while bad:
            c("CZ 0 2")
            bad = c("R 1\nTICK\nCX 0 1\nTICK\nM 1")
        c.observable(0, c("M 2"))

    assert same(law(Walk(Reading(f, model))), reference(*ends(f, 3, model)))


def test_five_qubit_code():
    """Fault tolerant: no single fault is enough, so the LER goes with the square of the rate."""
    exact = [PathSum(memory(1), NoiseModel(p)) for p in (1e-3, 1e-4)]
    assert exact[0].ler / exact[1].ler == pytest.approx(100, rel=0.05)
    assert exact[1].ler / 1e-8 == pytest.approx(398, abs=1)
    assert exact[0].lost == exact[0].discarded == exact[0].limit == 0
    assert exact[0].right == {0: 0}


def test_five_qubit_code_shot_by_shot():
    shots, noise = 2000, NoiseModel(0.03)
    exact, found = PathSum(memory(1), noise), run(memory(1), shots, noise, seed=5)
    assert abs(found.ler - exact.ler) < 4 * (exact.ler / shots) ** 0.5
    mean = exact.counts["repeated"]
    assert abs(found.counts["repeated"] - mean) < 4 * (mean / shots) ** 0.5


def test_feedback_in_the_text_is_the_same_as_if():
    start = "R 0 1\nH 0\nX_ERROR(0.1) 0 1\nCX 0 1\n"

    @dynamic
    def text(c):
        _, b = c(start + "M(0.05) 0\nCX rec[-1] 1\nDEPOLARIZE1(0.1) 1\nM 1")
        c.observable(0, b)

    @dynamic
    def frame(c):
        c.x(1, when=c(start + "M(0.05) 0"))
        c.observable(0, c("DEPOLARIZE1(0.1) 1\nM 1"))

    @dynamic
    def decision(c):
        if c(start + "M(0.05) 0"):
            c("X 1")
        c.observable(0, c("DEPOLARIZE1(0.1) 1\nM 1"))

    @dynamic
    def table(c):
        c.x(1, when=c.compute(np.array([False, True]), c(start + "M(0.05) 0")))
        c.observable(0, c("DEPOLARIZE1(0.1) 1\nM 1"))

    lers = [PathSum(f).ler for f in (text, frame, decision, table)]
    # an error before the CX is on qubit 1 only; one in the result is on it too
    odd = (1 - (1 - 2 * 0.1) * (1 - 2 * 0.05) * (1 - 4 * 0.1 / 3)) / 2
    assert lers == pytest.approx([odd] * 4, rel=1e-12)


def test_loop_with_known_answer():
    """A loop repeats while an error is seen: the number of tries is geometric."""

    @dynamic(most=4)
    def f(c):
        c("R 0")
        bad = True
        while bad:
            c.count("tries")
            bad = c("R 1\nX_ERROR(0.25) 1\nM 1")
        c.observable(0, c("M 0"))

    exact = PathSum(f)
    assert exact.failed == exact.limit == pytest.approx(0.25**4, rel=1e-12)
    assert exact.wrong == 0
    assert exact.counts["tries"] == pytest.approx(1 + 0.25 + 0.25**2 + 0.25**3, rel=1e-12)

    shots = run(f, 3000, seed=2)
    assert shots.failed == shots.limit
    assert abs(shots.failed - 3000 / 256) < 4 * (3000 / 256) ** 0.5

    found = PathSum(dynamic(f.function, most=4, then="discard"))
    assert (found.failed, found.ler) == (0, 0)
    assert found.discarded == found.limit == pytest.approx(0.25**4, rel=1e-12)


def test_small_probabilities_keep_all_digits():
    @dynamic
    def f(c):
        for _ in range(4):
            if ~c("R 0\nX_ERROR(1e-9) 0\nM 0"):
                c.observable(0, False)
                return
        c.observable(0, True)

    assert PathSum(f).ler == pytest.approx(1e-36, rel=1e-12)
    left_out = PathSum(f, least=1e-20)
    assert left_out.ler == 0
    assert left_out.lost == pytest.approx(1e-27, rel=1e-9)


@pytest.mark.parametrize("name", [n for n, g in stim.gate_data().items() if g.is_unitary])
def test_all_gates(name):
    """All gates, against the matrices of Stim."""
    gate = stim.gate_data(name)
    q = "X0*Y1 !Z1" if gate.takes_pauli_targets else "0 1" if gate.is_two_qubit_gate else "0"
    text = stim.Circuit(f"RX 0\nRY 1\nCZ 0 1\nS 0\n{name} {q}")

    def program(text):
        @dynamic
        def f(c):
            c(text)
            for k, r in enumerate(c("MXX 0 1\nMYY 0 1\nMX 0\nM 1")):
                c.observable(k, r)

        return f

    # there are no matrices for products of Paulis, so there Stim writes them with other gates
    dense = text.decomposed() if gate.takes_pauli_targets else text
    assert same(law(Walk(Reading(program(text)))), reference(*ends(program(dense), 2)))


def flat(seed, folder):
    """A random program from source: Python must find this in a file."""
    file = folder / f"flat{seed}.py"
    head = "from itertools import product\nfrom scalerqec.feedback import dynamic\n\n\n"
    file.write_text(head + source(seed), encoding="utf-8")
    spec = importlib.util.spec_from_file_location(file.stem, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.flat


@pytest.mark.parametrize("first", range(0, 40, 10))
def test_random_sources(first, tmp_path):
    """All kinds of statements, joined and not joined."""
    met = 0
    for seed in range(first, first + 10):
        f = flat(seed, tmp_path)
        reading = Reading(f)
        joined = law(Walk(reading))
        places = reading.start.activation.places
        met += len(places)
        assert same(joined, law(Walk(Reading(f, join=False)))), seed
        if found := ends(f, QUBITS, most=30):
            assert same(joined, reference(*found)), seed
    assert met


def test_rounds_with_decisions_do_not_multiply():
    """40 rounds with a loop and a decision in each have more than 2^40 paths. The nodes only grow
    with the rounds.
    """

    def rounds(number):
        @dynamic(most=3)
        def f(c):
            c("R 0")
            for _ in range(number):
                while c("R 1\nX_ERROR(0.1) 1\nM 1"):
                    c.count("again")
                s = c("X_ERROR(0.02) 0\nR 1\nCX 0 1\nM(0.01) 1")
                if s:
                    t = c("R 1\nCX 0 1\nM 1")
                    c.x(0, when=t)
            c.observable(0, c("M 0"))

        return PathSum(f)

    ten, twenty, exact = rounds(10), rounds(20), rounds(40)
    assert exact.nodes - twenty.nodes == 2 * (twenty.nodes - ten.nodes)
    # a flip survives if the first result misses it; a wrong first result does no harm
    survive = 1.0
    wrong = 0.0
    for _ in range(40):
        survive *= 1 - 0.1**4
        wrong = 0.01 * (wrong * 0.98 + (1 - wrong) * 0.02)
    assert exact.failed == pytest.approx(1 - survive, rel=1e-9)
    assert exact.wrong == pytest.approx(survive * wrong, rel=1e-9)


def test_rare_instructions():
    """Rows of correlated errors, heralded channels, results of nothing, and mixed controls."""
    text = """
        RY 0
        R 1 2
        E(0.1) X1
        ELSE_CORRELATED_ERROR(0.2) X1 X2
        ELSE_CORRELATED_ERROR(0.3) X2
        HERALDED_PAULI_CHANNEL_1(0.05, 0.1, 0.02, 0.03) 1
        MPAD(0.1) 0 1
        CX rec[-1] 1 1 2 rec[-2] 2
        XCZ 1 rec[-3]
        CZ rec[-1] rec[-2]
        I_ERROR(0.1) 0
        Y_ERROR(0.1) 1
        M 1 2
        MY 0
    """

    @dynamic
    def f(c):
        for k, r in enumerate(c(text)):
            c.observable(k, r)

    samples = stim.Circuit(text).compile_sampler(seed=3).sample(200_000)
    seen = law(Walk(Reading(f)))
    for row, p in seen.items():
        if isinstance(row, tuple):
            share = (samples == [v for _, v in row]).all(axis=1).mean()
            assert abs(share - p) < 5 * (p / len(samples)) ** 0.5 + 1e-9
    assert sum(p for row, p in seen.items() if isinstance(row, tuple)) == pytest.approx(1)


def test_an_observable_that_not_all_paths_have():
    """It is refused, also if the paths join after it."""

    @dynamic
    def f(c):
        c("R 0")
        if c("MX 0"):
            c.observable(0, c("X_ERROR(0.1) 1\nM 1"))
        c("M 0")

    with pytest.raises(
        ValueError, match="observable 0 is measured on some paths and not on others"
    ):
        PathSum(f)


def test_errors_of_the_program_itself():
    """What a program raises on a path arrives as it is."""

    @dynamic
    def f(c):
        if c("RX 0\nM 0"):
            raise ZeroDivisionError

    with pytest.raises(ZeroDivisionError):
        PathSum(f)
