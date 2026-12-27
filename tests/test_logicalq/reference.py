"""Runs circuits of the Clifford layer shot by shot, and makes random programs. Only for tests: slow and
simple, so that it is easy to see that it is right.
"""

from __future__ import annotations

import stim

from scalerqec.language import clifford
from scalerqec.logicalq._algebra import Is, Sum, Word, witnesses
from scalerqec.logicalq._meaning import Bits


class Discarded(Exception):
    pass


def value(e, bits):
    if isinstance(e, clifford.Bit):
        return bool(e.value)
    if isinstance(e, clifford.Variable):
        return bits[e.name]
    if isinstance(e, clifford.Not):
        return not value(e.of, bits)
    parts = [value(p, bits) for p in e.parts]
    if e.sign == "&":
        return all(parts)
    return any(parts) if e.sign == "|" else sum(parts) % 2 == 1


def run(lines, simulator, bits):
    for line in lines:
        if isinstance(line, clifford.If):
            for condition, body in line.branches:
                if value(condition, bits):
                    run(body, simulator, bits)
                    break
            else:
                run(line.otherwise or (), simulator, bits)
        elif isinstance(line, clifford.Let):
            bits[line.name] = value(line.value, bits)
        elif isinstance(line, clifford.Stop):
            if value(line.condition, bits):
                raise Discarded
        else:
            assert isinstance(line, clifford.Operation)
            plain = clifford.Operation(line.name, line.targets)
            simulator.do(stim.Circuit(str(plain)))
            if line.results:
                bits[line.results[0]] = simulator.current_measurement_record()[-1]


def pauli(word, qubits):
    """A `Word` as Stim's PauliString."""
    letters = "".join("_XZY"[(word.x >> q & 1) + 2 * (word.z >> q & 1)] for q in range(qubits))
    sign = (word.a - (word.x & word.z).bit_count()) % 4
    assert sign in (0, 2)
    return stim.PauliString(letters) * (-1 if sign else 1)


def agrees(program, before, after, sign, qubits, shots, seed, given=()):
    """Whether `before` ↦ (−1)^sign · `after` holds in every shot that is not discarded, and how many
    these are. `sign` is a function of the returned bits. At the beginning, the operators in `given` are 1."""
    made, kept = program.compile(unproved=True), 0
    errors = [pauli(e, qubits) for e in witnesses(given, qubits)] if given else []
    for shot in range(shots):
        simulator = stim.TableauSimulator(seed=seed + shot)
        simulator.set_inverse_tableau(stim.Tableau.random(qubits))
        for i, p in enumerate(given):
            if simulator.measure_observable(pauli(p, qubits)):
                simulator.do(errors[i])
        first = simulator.measure_observable(pauli(before, qubits)) if before.qubits else False
        first ^= before.qubits == 0 and before.a == 2
        bits: dict[str, bool] = {}
        try:
            run(made.program.lines, simulator, bits)
        except Discarded:
            continue
        kept += 1
        returned = {n: value(e[0], bits) for n, e in made.bits.items()}
        returned |= {
            f"{n}[{i}]": value(e, bits) for n, r in made.bits.items() for i, e in enumerate(r)
        }
        wanted = -1 if first ^ sign(returned) else 1
        if simulator.peek_observable_expectation(pauli(after, qubits)) != wanted:
            return False, kept
    return True, kept


def holds(q, shots):
    """The circuit that comes out, run by Stim on random states: each flow, and each check of the result, is right,
    and with the other sign it is wrong. Nothing of the proof is used."""
    made, n = q.cases[0], len(q.cases[0].qubits)
    names = {}
    for name, value_ in made.outputs.items():
        row = value_ if isinstance(value_, Bits) else [value_]
        names |= {c.of: f"{name}[{i}]" for i, c in enumerate(row) if isinstance(c, Sum)}
    given = [p for _, p in made.given]
    for before, after in [*q.flows, *((Word(), Is(p)) for _, p in made.wanted)]:
        if not isinstance(after, Is):
            continue  # a sign that is no sum
        read = [names[1 << i] for i in range(after.sign.bit_length()) if after.sign >> i & 1]

        def sign(found, read=read):
            return sum(found[r] for r in read) % 2 == 1

        right, kept = agrees(q, before, after.word, sign, n, shots, 5, given)
        assert right and kept > shots // 12
        assert not agrees(q, before, -after.word, sign, n, shots, 5, given)[0]


ONE = ("H", "S", "S_DAG", "SQRT_X", "SQRT_X_DAG", "SQRT_Y", "SQRT_Y_DAG", "C_XYZ", "C_ZYX")
TWO = ("CX", "CY", "CZ", "SWAP")


class Random:
    """The text of a random program on the qubits a, b, c, of which c is new."""

    def __init__(self, rng) -> None:
        self.rng, self.count, self.measured = rng, 0, []

    def pick(self, some):
        return some[self.rng.integers(len(some))]

    def operator(self):
        while True:
            letters = [self.pick("IXYZ") for _ in "abc"]
            text = "·".join(f"{p}({q})" for p, q in zip(letters, "abc") if p != "I")
            if text:
                return self.pick(["", "−"]) + text

    def condition(self, bits):
        parts = [self.pick(["", "¬"]) + self.pick(bits) for _ in range(self.rng.integers(1, 4))]
        return f" {self.pick('∧∨⊕')} ".join(parts)

    def steps(self, number, bits, deep=0):
        out = []
        for _ in range(number):
            kind = self.rng.random()
            if kind < 0.35:
                out.append(f"{self.pick(ONE)}({self.pick('abc')})")
            elif kind < 0.55:
                a, b = self.rng.permutation(list("abc"))[:2]
                out.append(f"{self.pick(TWO)}({a}, {b})")
            elif kind < 0.75 and self.count < 7:
                name = f"m{self.count}"
                self.count += 1
                again = self.measured and self.rng.random() < 0.4
                self.measured.append(self.pick(self.measured) if again else self.operator())
                out.append(f"{name} ← M({self.measured[-1]})")
                bits.append(name)
            elif kind < 0.8:
                out.append(f"c ← {self.pick(['|0⟩', '|1⟩', '|+⟩', '|−⟩'])}")
            elif kind < 0.9 and bits:
                out.append(f"({self.operator()})^({self.condition(bits)})")
            elif bits and deep < 2:
                yes = self.steps(self.rng.integers(1, 4), list(bits), deep + 1)
                no = self.steps(self.rng.integers(0, 4), list(bits), deep + 1)
                if deep == 0 and self.rng.random() < 0.15:
                    no.append("abort")
                out.append(
                    f"if {self.condition(bits)} {{ {' ; '.join(yes)} }} else {{ {' ; '.join(no)} }}"
                )
        return out

    def program(self, number):
        bits = []
        steps = ["c ← |0⟩", *self.steps(number, bits)]
        kinds = "".join(f", {b} : 𝔹" for b in bits)
        return (
            f"def Random (a b : 𝒬) : (a b c : 𝒬{kinds}) ≔ {' ; '.join(steps)} ; "
            f"return {', '.join([*'abc', *bits])}"
        ), bits
