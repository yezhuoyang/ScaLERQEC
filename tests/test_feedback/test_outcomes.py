"""Texts with IF and WHILE, for every row of measurement results that is possible.

The function that `scalerqec.feedback.text` writes and the interpreter of `texts` get the same results,
and all that can be seen must be the same: the results, the state, the detectors and the syndrome, what
is counted, the observables, and how the shot ends. The programs are long blocks with few names, so
names get other values while older ones are still needed.
"""

import random

import pytest
import stim

from scalerqec.feedback import dynamic
from scalerqec.feedback.program import Bit, Stop
from scalerqec.language import LanguageError
from scalerqec.language.clifford import parse

from . import texts
from .branches import PAULI, Branch
from .programs import QUBITS

NAMES = ["a", "b", "s[0]"]
OFTEN = {"measure": 5, "let": 6, "feedback": 6, "detector": 3, "observable": 2}


class Often(random.Random):
    """Chooses lines about bits more often than others."""

    def choice(self, some):
        if isinstance(some, list) and "TICK" in some:
            kinds = sorted(set(some))
            return self.choices(kinds, [OFTEN.get(k, 0.3) for k in kinds])[0]
        return super().choice(some)


class Long(texts.Maker):
    """Many lines between two decisions, which look back to the last results and to all names."""

    def results(self, names, back, most=3):
        have = [*sorted(names) * 3, *(f"rec[-{k}]" for k in range(1, min(back, 3) + 1))]
        return " ".join(self.rng.choices(have, k=self.rng.randint(1, most))) if have else ""

    def block(self, names, back, depth, most=4):
        lines, total = [], 0
        for _ in range(self.rng.randint(4, 12 if depth == most else 7)):
            new, names, back, number = self.line(names, back, depth)
            lines += new
            total = None if None in (total, number) else total + number
        return lines, names, back, total


class Row(Branch):
    """One row of results, with all that a decoder gets. Its answer depends on all of this."""

    def __init__(self, given):
        super().__init__(QUBITS, given, None, False)
        self.log, self.record = [], []

    def _run(self, text):
        out = []
        for op in text.circuit:
            for group in op.target_groups() or [[]]:
                if back := [t for t in group if t.is_measurement_record_target]:
                    if len(back) == 1 and out[back[0].value]:
                        (qubit,) = (t.value for t in group if t not in back)
                        pauli = {"CX": "X", "CY": "Y", "CZ": "Z", "XCZ": "X", "YCZ": "Y"}[op.name]
                        self.rho = self.turn(PAULI[pauli], [qubit])
                    continue
                if op.name == "MPP":
                    group = [x for t in group for x in (t, stim.target_combiner())][:-1]
                part = stim.Circuit()
                part.append(op.name, group, op.gate_args_copy())
                for one in part:
                    out += self.do(one)
        self.record += out
        return [Bit(self, 0, v) for v in out]

    def _detect(self, bit, coordinates, tag, where):
        self.log.append(f"detector {bit.flip} at {coordinates} {tag}")

    def _syndrome(self, bit):
        self.log.append(f"syndrome {bit.flip}")

    def _decode(self, bit, decoder):
        return Bit(self, 0, (sum("True" in x for x in self.log) + sum(self.record) + bit.flip) & 1)


def ended(program, given):
    m = Row(given)
    try:
        program(m)
    except Stop as stop:
        return m, (stop.how, stop.limit, m.counts)  # the function can measure more before it stops
    return m, (m.taken, m.record, sorted(m.log), m.values, m.counts)


@pytest.mark.parametrize("first", range(0, 160, 40))
def test_all_outcomes_of_random_texts(first, monkeypatch):
    monkeypatch.setattr(texts, "NAMES", NAMES + ["v0"])  # v0 is a name in the function, too
    programs = rows = 0
    for seed in range(first, first + 40):
        depth = 1 + seed % 3
        lines, names, back, _ = Long(Often(seed), True).block(frozenset(), 0, depth, 8)
        if some := [*sorted(names), *(f"rec[-{k}]" for k in range(1, min(back, 6) + 1))]:
            lines.append("SYNDROME " + " ".join(some))
        text = "\n".join(lines)
        try:
            written = dynamic(text, functions=texts.FUNCTIONS)
        except LanguageError as error:
            assert "has no value on every way" in str(error)
            continue
        programs += 1
        interpreter, todo, probability = texts.Interpreter(parse(text)), [[]], 0.0
        for _ in range(100):
            m, right = ended(interpreter, todo.pop())
            other, found = ended(written, m.taken)
            assert found == right, text
            assert len(found) == 3 or abs(m.rho - other.rho).max() < 1e-9, text
            rows += 1
            probability += m.trace(m.rho)
            todo += m.other
            if not todo:
                assert probability == pytest.approx(1)
                break
    assert programs > 35 and rows > 150
