"""Error correction with a flag qubit (arXiv:2305.00784): the theorems are about the circuits of the script, and the numbers follow from them."""

import math
import random
import re
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import pytest
import stim

FOLDER = Path(__file__).parents[1] / "reproductions"
if not FOLDER.exists():
    pytest.skip("the folder reproductions is not part of the package", allow_module_level=True)
sys.path.insert(0, str(FOLDER))

import bounds  # noqa: E402
import p2305_00784 as flags  # noqa: E402
import s2305_00784 as script  # noqa: E402
import theorems  # noqa: E402
from adaptive import _stim, _value  # noqa: E402

KEYS = [*flags.RATES]
"""The codes and the protocols"""
IDEAL = "DEPOLARIZE2(0)"
"""Only the checks of the second round have it."""


def of_the_script(monkeypatch, key, runner, p):
    """The runner does what the program of the script says, one piece after the other."""
    with monkeypatch.context() as patch:
        patch.setattr(script, "dynamic", lambda f: f)
        script.error_correction(*key, p)(runner)
    return runner


# ------------------------------------------------------------------ the decisions and the corrections


class Run:
    """Runs the script. In front of each check of the first round, and then once more, there are some errors."""

    def __init__(self, errors):
        self.state, self.errors = stim.TableauSimulator(seed=1), [*errors]
        self.left = {}

    def __call__(self, text):
        text = str(text)
        if "DEPOLARIZE2" in text:
            if IDEAL not in text:
                self.state.do(self.errors.pop(0))
            elif self.errors:
                self.state.do(self.errors[-1])
                self.errors = []
        before = len(self.state.current_measurement_record())
        self.state.do(stim.Circuit(text))
        new = self.state.current_measurement_record()[before:]
        return new if len(new) > 1 else new[0] if new else None

    def x(self, qubits, when):
        self._flip(self.state.x, qubits, when)

    def z(self, qubits, when):
        self._flip(self.state.z, qubits, when)

    def _flip(self, gate, qubits, when):
        some = [(qubits, when)] if isinstance(qubits, int) else zip(qubits, when, strict=True)
        for q, on in some:
            if on:
                gate(q)

    def compute(self, table, *results):
        return table[tuple(map(int, results))]

    def observable(self, number, result):
        self.left[number] = result


def of_the_program(of, errors):
    """The same for the program: which way it takes, and whether a logical X or Z is left."""
    state, errors, part = stim.TableauSimulator(seed=2), [*errors], of.tree
    for line in of.start:  # the block is in the code, and entangled with the reference
        state.postselect_observable(stim.PauliString(line.removeprefix("MPP ")))
        state.do(stim.Circuit(line))

    def odd(some):
        record = state.current_measurement_record()
        return sum(record[i] for i in some) % 2 == 1

    fresh = True
    while True:
        for line in _stim(part.commands):
            if fresh and line[0] == "C":
                state.do(errors.pop(0))
                fresh = False
            elif errors and line.startswith("MPP"):
                state.do(errors[-1])
                errors = []
            fresh |= line[0] == "M"
            state.do(stim.Circuit(line))
        if part.yes is None:
            break
        part = part.yes if odd(part.asks) else part.no
    (way,) = [i for i, way in enumerate(of.ways) if way.parts[-1] is part]
    values = {s: odd(s) for s in of.ways[way]._some}
    returned = [_value(f, values) for f in of.ways[way].returns]
    state.do(stim.Circuit("\n".join(of.end)))
    many, known = len(state.current_measurement_record()), len(of.known)
    left = [odd((known - 2 + i, many - 2 + i)) for i in range(2)]
    return way, {i: a != b for i, (a, b) in enumerate(zip(left, returned, strict=True))}


def some_errors(rng, n, many):
    """Errors in front of so many checks of n qubits and after them. The two ancillas are flipped in the script by X and Z, and in the program by Z."""
    theirs, ours = [], []
    for _ in range(many + 1):
        data = [f"{rng.choice('XYZ')} {rng.randrange(n)}"] * (rng.random() < 0.3)
        flipped = [rng.random() < 0.15 for _ in range(2)]
        for lines, ancillas in (
            (theirs, (f"X {n + 1}", f"Z {n + 2}")),
            (ours, (f"Z {n}", f"Z {n + 1}")),
        ):
            more = [x for x, on in zip(ancillas, flipped, strict=True) if on]
            lines.append(stim.Circuit("\n".join([*data, *more])))
    return theirs, ours


@pytest.mark.parametrize("key", KEYS)
def test_the_program_decides_and_corrects_as_the_script(monkeypatch, key):
    of, rng, seen = flags.RATES[key], random.Random(5), Counter()
    checks = flags.Twice(*key).checks
    for _ in range(60 * len(checks)):
        theirs, ours = some_errors(rng, len(checks[0]), 2 * len(checks))
        run = of_the_script(monkeypatch, key, Run(theirs), 1e-12)
        way, left = of_the_program(of, ours)
        assert left == run.left
        seen[way, any(left.values())] += 1
    assert {way for way, _ in seen} == set(range(len(of.ways)))
    assert {fails for _, fails in seen} == {False, True}


# ------------------------------------------------------------------------------------------ the noise


class Stop(Exception):
    """The first round is over."""


class Result:
    """A result with its number. Its value is asked only for a decision."""

    def __init__(self, number, decisions):
        self.number, self.decisions, self.value = number, decisions, None

    def __bool__(self):
        if self.value is None:
            self.value = next(self.decisions)
        return self.value

    def __xor__(self, other):
        assert not other
        return self


class Follow:
    """The circuit of the first round if the decisions are these."""

    def __init__(self, decisions):
        self.lines, self.decisions, self.many = [], iter(decisions), 0

    def __call__(self, text):
        text = str(text)
        if IDEAL in text:
            raise Stop
        self.lines.append(text)
        new = stim.Circuit(text).num_measurements
        found = [Result(self.many + i, self.decisions) for i in range(new)]
        self.many += new
        return found if new > 1 else found[0] if new else None

    def x(self, qubit, when):
        self.lines.append(f"CX rec[{when.number - self.many}] {qubit}")

    def z(self, qubit, when):
        self.lines.append(f"CZ rec[{when.number - self.many}] {qubit}")

    def compute(self, table, *results):
        raise Stop


def errors_of(lines, bits, noise=None):
    """How likely the errors are that flip a set of these XORs of results: all places of the circuit with the same set together."""
    circuit = stim.Circuit("\n".join(lines))
    many = circuit.num_measurements
    for some in bits:
        circuit.append("DETECTOR", [stim.target_rec(i - many) for i in some])
    circuit = noise(circuit).circuit if noise else circuit
    assert not circuit.without_noise().compile_detector_sampler().sample(4).any()
    model = circuit.detector_error_model()
    return {
        frozenset(x.val for x in e.targets_copy()): e.args_copy()[0]
        for e in model
        if e.type == "error"
    }


@pytest.mark.parametrize("key", KEYS)
def test_the_noise_is_that_of_the_script(monkeypatch, key):
    """On each way each error flips the same: results that are not the usual ones, the checks at the end of the round, the logical operators, and the two ancillas."""
    of, twice, p = flags.RATES[key], flags.Twice(*key), Fraction(1, 100)
    n, many = twice.n, len(twice.checks)
    for way in of.ways:
        run, checks = Follow(v for _, v in way.decided), []
        real = script.circuit
        with monkeypatch.context() as patch:
            patch.setattr(
                script, "circuit", lambda *known: checks.append(known[:2]) or real(*known)
            )
            with pytest.raises(Stop):
                of_the_script(monkeypatch, key, run, float(p))
        checks = checks[: sum("DEPOLARIZE2" in x for x in run.lines)]
        pairs, idle = [x * (n + 1) for x in "XZ"], "I" * (n + 1)
        ends = [*twice.checks, *pairs, f"{idle}Z", f"{idle}IX"]
        words = ["*".join(f"{x}{q}" for q, x in enumerate(end) if x != "I") for end in ends]
        theirs = errors_of(
            [*run.lines, *(f"MPP {x}" for x in words)], [[i] for i in range(run.many + len(ends))]
        )

        number, a, b, bits = len(of.known), [], [], []
        for check, flagged in checks:
            usual = [int(i) for i in re.findall(r"\d", twice.seen(check))]
            bits.append([number, *a, *usual])
            a, number = [number], number + 1
            if flagged:
                bits.append([number, *b])
                b, number = [number], number + 1
        g, h, f, *rest = range(number, number + many + 2)
        bits += [[r, i] for i, r in enumerate([g, *rest])]
        bits += [[number + many + 2 + i, many + i] for i in range(2)] + [[*a, g, h], [*b, g, f]]
        ours = errors_of([*of.start, *way.lines, *of.end], bits, of.noise(p=p).on)
        assert len(ours) > 60 and ours == pytest.approx(theirs, rel=1e-9)


# ---------------------------------------------------------------------------------------- the numbers


def test_the_published_pseudothresholds(monkeypatch):
    """As if Lean had a record of each theorem. The paper gives no errors: `reading` is that of the crossing, from one point with its 10,000,000 trials. For the Steane code, whether the distance is
    within three standard deviations rests on this calculation of ours. So that number is not counted."""
    monkeypatch.setattr(theorems, "record", lambda of: {"says": of.says, "lean": "", "seconds": 1})
    numbers = {tuple(x.known.values()): x for x in bounds.numbers("2305.00784")}
    assert numbers.keys() == set(KEYS) == flags.ABOUT.curves.keys()
    for key, number in numbers.items():
        low, high = flags.ABOUT.on_curve(key).of.ends
        assert high - low == Fraction(1, 10**7)
        point = number.point
        assert point["reading"] == pytest.approx(flags.error(key), rel=1e-3)
        far = abs(math.log(point["value"] / low)) / point["reading"]
        assert far < 0.5 if key[0] == "[[5,1,3]]" else 1.99 < far < 2.01
        steane = key[0] == "Steane"
        assert ("errors" in point) == (far > 0.5) == steane
        line = bounds.line(number, {})
        assert line["kind"] == (bounds.OUTSIDE if steane else "both ends")
        if steane:
            assert (
                bounds.where(number, bounds.shots(line)) == "above the end, and no error is given"
            )
        assert line["layers"]["decoder"] == [bounds.NEEDLESS, bounds.BY_ITSELF]


@pytest.mark.parametrize("key", KEYS)
def test_the_rate_crosses_p_there(key):
    of = flags.RATES[key]
    low, high = of.beside
    assert of.upper(low) <= low and of.lower(high) >= high
    assert of.numbers[:2] == (0, 0)  # one error never leads to a logical one
    for p in (Fraction(1, 10**4), Fraction(1, 10**3), of.p):
        assert of.lower(p) < of.upper(p) < of.lower(p) * Fraction(11, 10)


def test_the_statement_as_people_read_it():
    of = flags.RATES["[[5,1,3]]", "f = 1 reduction"]
    assert of.spec.splitlines()[:4] == [
        "theorem ShorterFlagRate (p : ℝ)",
        "0 ≤ p ≤ 0.01",
        "{ q : Five, r : 𝒬, X̄(q)·X(r) = 1, Z̄(q)·Z(r) = 1 }",
        "{ L(p) ≤ ℙ[ XXXXX(q)·X(r) ≠ (−1)^x ∨ ZZZZZ(q)·Z(r) ≠ (−1)^z ] ≤ L(p) + 74666437560·p⁸ }",
    ]
    assert of.spec.splitlines()[-2:] == [
        "(q, x, z ← CorrectTwice(q)) ∥ FlagGates(p)",
        "  CorrectTwice(q) : (q, x, z) ⊨ X̄(q) ↦ XXXXX(q), Z̄(q) ↦ ZZZZZ(q)",
    ]
