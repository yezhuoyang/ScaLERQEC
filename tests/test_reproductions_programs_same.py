"""An experiment that was a circuit in Python, and is now a program in LogicalQ, still has the same faults.

The circuits as they were before are in old_reproductions. Each fault of the program flips the same detectors and the same observable, with the same
probability. So a published number is compared with the same experiment as before.
"""

import re
import sys
from collections.abc import Iterable, Mapping
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
import stim

sys.path.insert(0, str(Path(__file__).parents[1] / "reproductions"))

from noises import noise_of
from run import load

from scalerqec import codes, logical_error_rate
from scalerqec.inputs import experiment

from .old_reproductions import (
    s2108_10457,
    s2302_02192,
    s2302_07395,
    s2312_11605,
    s2409_17595,
    s2604_21472,
)


def one_patch_2312_04522(d, compare):
    """One patch without a yoke is written with Stim for the other experiments of this paper."""
    return import_module("s2312_04522").yoked(1, 0, d, 4 * d, compare)


BEFORE = {
    ("2302.02192", "Square grid"): (
        s2302_02192.square_grid,
        [
            {"noise": noise, "basis": basis, "d": d, "p": 0.001}
            for noise in ("uniform", "SI1000")
            for basis in "XZ"
            for d in (3, 5)
        ],
    ),
    ("2302.07395", "Memory of logical X and Z"): (
        s2302_07395.memory,
        [{"basis": basis, "d": d, "p": 0.001} for basis in "XZ" for d in (3, 5)],
    ),
    ("2302.07395", "Three rounds between perfect measurements"): (
        s2302_07395.three_rounds,
        [{"basis": basis, "d": d, "p": 0.001} for basis in "XYZ" for d in (3, 5)],
    ),
    ("2312.04522", "Logical errors of one patch, plain matching"): (
        one_patch_2312_04522,
        [{"d": 3, "compare": compare} for compare in ("X", "Z", "XZ")],
    ),
    ("2312.11605", "Quantum memory"): (
        s2312_11605.memory,
        [{"experiment": e, "d": d, "rounds": d + 1, "p": 0.003} for e in "XZ" for d in (3, 5)],
    ),
    ("2409.17595", "Idling surface code"): (s2409_17595.idling, [{"d": 3, "p": 0.001}]),
    ("2108.10457", "Surface code, SD6 and SI1000, matching"): (
        s2108_10457.surface,
        [
            {"noise": noise, "d": d, "basis": basis, "p": p}
            for noise in ("SD6", "SI1000")
            for basis in "XZ"
            for d, p in ((3, 0.002), (5, 0.0007))
        ],
    ),
}

ALSO = [
    *BEFORE,
    *(("1308.6270", f"Perfect syndromes, {kind}") for kind in ("paths", "loops")),
    *(
        ("2208.05601", f"Figure 3, {x}, d = 3")
        for x in ("Shor", "adaptive strong", "adaptive weak")
    ),
    *(("2208.05601", f"{x}, d = 3") for x in ("Pseudothresholds", "Average number of rounds")),
    ("2604.21472", "Injection with post-selection"),
    ("2409.17595", "Cultivation at distance 3, states S and Z"),
    ("2409.17595", "Bell pairs and teleportation at distance 3, state S"),
]
"""The items that are compared here, by the paper and the name."""


def faults(circuit: stim.Circuit) -> dict[tuple[str, ...], float]:
    """Which detectors and observables are flipped together, and how likely an odd number of these faults is."""
    found: dict[tuple[str, ...], float] = {}
    for e in circuit.detector_error_model().flattened():
        if e.type == "error":
            flips, p = tuple(sorted(map(str, e.targets_copy()))), e.args_copy()[0]
            q = found.get(flips, 0.0)
            found[flips] = p + q - 2 * p * q
    return found


@pytest.mark.parametrize(
    ("paper", "name", "known"),
    [(*key, x) for key, (_, some) in BEFORE.items() for x in some],
    ids=str,
)
def test_the_program_has_the_faults_of_the_circuit(paper, name, known):
    item = next(x for x in load(paper).items if x.name == name)
    before, now = BEFORE[paper, name][0](**known), item.circuit(known)
    assert (before.num_detectors, before.num_observables) == (
        now.num_detectors,
        now.num_observables,
    )
    old, new = faults(before), faults(now)
    assert old.keys() == new.keys() and len(old) > 100
    assert new == pytest.approx(old, rel=1e-9)


@pytest.mark.parametrize("kind", ["paths", "loops"])
@pytest.mark.parametrize("r", [1, 2, 3])
def test_the_codes_with_holes_have_the_graph_of_1308_6270(kind, r):
    """Before, every data qubit was written as an edge between the two checks that see it, or from one check to a hole."""
    p, study = 0.01, load("1308.6270")
    script = sys.modules["s1308_6270"]
    data, checks, logical = script.lattice(r, kind)
    sites = [(2 * i, 2 * j) for j in range(9 * r - 1) for i in range(9 * r - 1)]
    order = sites if kind == "loops" else sorted(checks["Z"], key=lambda q: (q[1], q[0]))
    number = {q: k for k, q in enumerate(order)}
    old = {}
    for q in data:
        seen = [
            f"D{number[c]}" for c in script.neighbors(q, checks["Z" if kind == "paths" else "X"])
        ]
        if len(seen) == 2 or kind == "paths" and script.at_a_hole(r, q, 4 * r):
            old[tuple(sorted(seen + ["L0"] * (q in logical)))] = p
    item = next(x for x in study.items if x.name == f"Perfect syndromes, {kind}")
    assert faults(item.circuit({"r": r, "p": p})) == pytest.approx(old, rel=1e-9)
    assert len(old) > 100


@pytest.mark.parametrize("state", "SZ")
def test_the_cultivation_is_that_of_2409_17595(state, monkeypatch):
    """Every fault has the same detectors and the same probability, if the old circuit has one detector for each result and for
    each check at the end. It had sums of them, but a shot counts only if all are 0, and then this is the same."""
    study, p = import_module("s2409_17595"), 0.001
    now = next(x for x in load("2409.17595").items if x.build is study.cultivated)
    made = now.circuit({"state": state, "p": p})
    each = [[i] for i in (*range(14), *range(15, 21))]
    before = study.DETECTORS
    assert rank(before) == rank(each) == rank([*before, *each]) == len(before) == 20
    sums = [{*study.LOGICAL} ^ {14}, *map(set, before)]
    assert rank(sums) == 20  # the operator at the end, up to detectors
    monkeypatch.setattr(study, "DETECTORS", each)
    monkeypatch.setattr(study, "LOGICAL", [14])
    # the first and the second check stand the other way round, and the three of Z come after those of X
    name = {f"D{14 + i}": f"D{14 + j}" for i, j in enumerate((1, 4, 0, 3, 2, 5))}
    old = faults(stim.Circuit(study.cultivation(state, p)))
    old = {tuple(sorted(name.get(x, x) for x in k)): v for k, v in old.items()}
    assert len(old) > 300
    assert faults(made) == pytest.approx(old, rel=1e-9)


def rank(some: Iterable[Iterable[int]]) -> int:
    """How many of these sums are independent."""
    found: dict[int, int] = {}
    for one in some:
        x = sum(1 << i for i in one)
        while x and x.bit_length() in found:
            x ^= found[x.bit_length()]
        if x:
            found[x.bit_length()] = x
    return len(found)


def marked(circuit: stim.Circuit) -> tuple[stim.Circuit, list[frozenset[int]], frozenset[int]]:
    """The circuit without its detectors, the results whose sum is each of them, and those whose sum is the observable."""
    bare, seen, logical, count = stim.Circuit(), [], frozenset[int](), 0
    for op in circuit.flattened():
        if op.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            of = frozenset(count + t.value for t in op.targets_copy())
            if op.name == "DETECTOR":
                seen.append(of)
            else:
                logical ^= of
        else:
            bare.append(op)
            count += stim.Circuit(str(op)).num_measurements
    return bare, seen, logical


@pytest.mark.parametrize("injection", ["bell", "teleport"])
def test_the_other_cultivations_are_the_circuits_of_the_authors(injection):
    """With the detectors of the authors, every fault flips the same ones with the same probability. The detectors of the program are 0
    exactly if those of the authors are, and then both have the same observable."""
    study, p = import_module("s2409_17595"), 0.001
    item = next(x for x in load("2409.17595").items if x.build is study.injected)
    made, seen, logical = marked(item.circuit({"injection": injection, "d": 3, "p": p}))
    theirs, detectors, observable = marked(study.original(injection, 3, p))
    count = made.num_measurements
    assert count == theirs.num_measurements and made.num_ticks == theirs.num_ticks
    # the tree of the last check, and the perfect measurements at the end, are written in another order
    to = [
        *range(count - 13),
        *(count - 13 + i for i in (5, 4, 2, 1, 3, 0)),
        *(count - 7 + i for i in (6, 1, 4, 0, 3, 2, 5)),
    ]
    frame = {
        3
    }  # for this result, the authors flip two qubits, and the program says it in its signs
    most = rank(seen)

    def said(of: frozenset[int], up_to: frozenset[int] = frozenset()) -> frozenset[int]:
        there = frozenset(to[i] for i in of)
        return next(x for x in (there, there ^ frame) if rank([*seen, x ^ up_to]) == most)

    wanted = [said(x) for x in detectors]
    assert rank(wanted) == most == len(seen) == len(detectors)
    for circuit, some, last in (
        (made, wanted, said(observable, logical)),
        (theirs, detectors, observable),
    ):
        for of in some:
            circuit.append("DETECTOR", [stim.target_rec(i - count) for i in sorted(of)])
        circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(i - count) for i in sorted(last)], 0)
    old, new = faults(theirs), faults(made)
    assert len(old) == {"bell": 370, "teleport": 540}[injection]
    assert new == pytest.approx(old, rel=1e-9)


CIRCUITS = Path(__file__).parents[1] / "stimprograms" / "surface_cz"


def by_place(theirs: stim.Circuit, ours: stim.Circuit, h: int, w: int) -> list[dict[int, int]]:
    """The ways to lay the patch of the authors on ours, so that every layer has the same CZ gates. The data qubits have odd coordinates."""
    place = {q: (int(x), int(y)) for q, (x, y) in theirs.get_final_qubit_coordinates().items()}
    data = [q for q, (x, _) in place.items() if x % 2]

    def beside(circuit: stim.Circuit, name: dict[int, int]) -> dict[frozenset, int]:
        """The other qubits, by the data qubits that they meet in each layer."""
        met: dict[int, set] = {}
        for layer, op in enumerate(op for op in circuit if op.name == "CZ"):
            for one in op.target_groups():
                a, b = sorted((t.value for t in one), key=name.__contains__)
                met.setdefault(a, set()).add((layer, name[b]))
        return {frozenset(x): a for a, x in met.items()}

    found, own = [], beside(ours, {q: q for q in range(h * w)})
    for turned, up, right in np.ndindex(2, 2, 2):
        at = {q: place[q][::-1] if turned else place[q] for q in data}
        rows, columns = (sorted(set(some)) for some in zip(*at.values(), strict=True))
        if (len(rows), len(columns)) == (h, w):
            to = {
                q: columns[:: 1 - 2 * right].index(y) * h + rows[:: 1 - 2 * up].index(x)
                for q, (x, y) in at.items()
            }
            others = beside(theirs, to)
            if others.keys() == own.keys():
                found.append(to | {q: own[x] for x, q in others.items()})
    return found


@pytest.mark.parametrize("path", sorted(CIRCUITS.glob("*.stim")), ids=lambda x: x.stem)
def test_the_memories_of_2307_10147_are_the_circuits_of_the_authors(path):
    """Our memory of Z is the authors' memory of X, and the other way round. With their detectors on our circuit, each error flips the same ones with
    the same probability. Our detectors are the same sums of results, and the logical operators differ by detectors.
    """
    basis, h, w = path.stem[0], *map(int, re.findall(r"[hw](\d)", path.stem))
    study = import_module("s2307_10147")
    theirs, detectors, observable = marked(stim.Circuit.from_file(path))
    made, seen, logical = marked(study.default(basis, h, w).circuit(study.noise(0.001)))
    (to,) = by_place(theirs, made, h, w)

    def results(circuit: stim.Circuit, name: Mapping[int, int]) -> list[tuple[int, int]]:
        """Which qubit is measured, and how often it was before."""
        read = [
            name[t.value] for op in circuit if op.name in ("M", "MX") for t in op.targets_copy()
        ]
        return [(q, read[:i].count(q)) for i, q in enumerate(read)]

    names = {q: q for q in to.values()}
    number = {x: i for i, x in enumerate(results(made, names))}
    move = [number[x] for x in results(theirs, to)]
    wanted, last = (
        [frozenset(move[i] for i in x) for x in detectors],
        frozenset(move[i] for i in observable),
    )
    assert set(wanted) == set(seen) and len(wanted) == len(seen)
    assert rank([*seen, last ^ logical]) == rank(seen)
    count = made.num_measurements
    for circuit, some, sums in ((theirs, detectors, observable), (made, wanted, last)):
        for of in some:
            circuit.append("DETECTOR", [stim.target_rec(i - count) for i in sorted(of)])
        circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(i - count) for i in sorted(sums)], 0)
    old = faults(theirs)
    assert len(old) > 100
    assert faults(made) == pytest.approx(old, rel=1e-9)


@pytest.mark.parametrize(("kind", "d"), [("Toric", 4), ("Toric", 6), ("RotatedToric", 6)])
def test_the_toric_codes_of_2511_15177_are_the_same_with_x_and_z_exchanged(kind, d):
    """The paper has Z errors and X checks, and the theorems have X errors and Z checks. Moving the qubits turns the X checks into the Z checks,
    and both logical X into the logical Z, up to Z checks."""
    sheet = getattr(import_module("p2511_15177"), kind)(d).sheet

    def move(q: int) -> int:
        """In the toric code the two kinds of qubits change places, and one of them moves by a step in both directions. In the rotated code all
        qubits move by one column."""
        row, column = q // d % d, (q + 1) % d
        if kind == "RotatedToric":
            return d * row + column
        return d * ((row + 1) % d) + column if q >= d**2 else d**2 + q

    def sets(rows: Iterable[int]) -> list[set[int]]:
        return [{q for q in range(sheet.n) if row >> q & 1} for row in rows if row]

    x, z = sets(w.x for w in sheet.checks), sets(w.z for w in sheet.checks)
    assert {move(q) for q in range(sheet.n)} == set(range(sheet.n))
    assert len(x) == len(z) and all({move(q) for q in row} in z for row in x)
    logical = [{move(q) for q in row} for row in sets(w.x for w in sheet.X)]
    both = [*z, *logical, *sets(w.z for w in sheet.Z)]
    assert rank(both) == rank([*z, *logical]) == rank(z) + 2


def shifted(new: dict[frozenset[str], float], old: dict[frozenset[str], float]) -> set[str]:
    """Detectors whose sum is the difference of the observable L0 in two lists of faults."""
    rows = dict[
        int, int
    ]()  # equations over the bits "this detector is in the sum": the last bit is the right side
    for flips in new:
        same, other = flips in old, flips ^ {"L0"} in old
        assert same or other
        if same != other:
            row = sum(2 << int(x[1:]) for x in flips if x[0] == "D") | other
            while row > 1 and (first := row.bit_length()) in rows:
                row ^= rows[first]
            assert row != 1, "no such detectors"
            if row:
                rows[row.bit_length()] = row
    found = 1
    for first in sorted(rows):
        rest = rows[first] & found
        if rest.bit_count() % 2:
            found |= 1 << first - 1
    return {f"D{k}" for k in range(found.bit_length() - 1) if found >> k + 1 & 1}


@pytest.mark.parametrize("d", [3, 5])
@pytest.mark.parametrize("state", "XZ")
@pytest.mark.parametrize("place", ["corner", "middle"])
def test_the_injection_has_the_faults_of_the_circuit_of_2604_21472(place, state, d):
    """The checks of the first round stand in the order of the program. In the middle, L is the line of qubits through the injected one, and before it
    was the first line, corrected by results of the first round. So the two differ by detectors.
    """
    load("2604.21472")
    script = sys.modules["s2604_21472"]
    before, of_rounds = s2604_21472.injection(place, state, d, 0.001)
    now, discard = script.noisy_injection(place, state, d, 0.001)
    assert [*discard] == of_rounds and before.num_detectors == now.num_detectors
    assert before.num_observables == now.num_observables == 1
    lines = map(str, import_module("p2604_21472").INJECTION[place, state](d, 2).instances)
    known = [int(x[1]) for y in lines if (x := re.search(r"↦ \(−1\)\^s\[0, (\d+)\]$", y))]
    order = {f"D{k}": f"D{sorted(known).index(i)}" for k, i in enumerate(known)}
    old = {frozenset(x): p for x, p in faults(before).items()}
    new = {frozenset(order.get(x, x) for x in flips): p for flips, p in faults(now).items()}
    difference = shifted(new, old)
    assert bool(difference) == (place == "middle")
    same = {x ^ {"L0"} if len(x & difference) % 2 else x: p for x, p in new.items()}
    assert same == pytest.approx(old, rel=1e-9) and len(old) > 100


STEANE = [(0, 1, 3, 5), (1, 2, 3, 4), (3, 4, 5, 6)]
"""The checks as `p2208_05601` measures them: they are the numbers 1, 0 and 2 of `Color(3)`, and 3 more for Z."""


@pytest.mark.parametrize("basis", "XZ")
def test_the_round_with_cat_states_is_that_of_2208_05601(basis):
    p, study = 0.01, import_module("s2208_05601")
    code = codes.color_code(3).hx
    to = [0, 1, 2, 5, 3, 4, 6]  # the numbers of the qubits in the program
    assert [sorted(to[q] for q in np.flatnonzero(row)) for row in code] == [*map(list, STEANE)]
    groups = [(b, [to[q] for q in np.flatnonzero(row)]) for b in "ZX" for row in code]
    products = ["*".join(f"{b}{q}" for q in face) for b, face in groups]
    look = f"MPP {' '.join(products)} {'*'.join(f'{basis}{q}' for q in range(3))}"
    text = [look, *study.one_round(groups, 7, p), look]
    before, after = {}, {}
    for k, number in enumerate((4, 3, 5, 1, 0, 2)):  # 7 results, then 4 for each check, then 7
        result = " ".join(f"rec[{i - 38}]" for i in range(7 + 4 * k, 11 + 4 * k))
        before[number] = f"DETECTOR rec[{k - 38}] {result}"
        after[number] = f"DETECTOR {result} rec[{k - 7}]"
    text += [some[i] for some in (before, after) for i in range(6)]
    old = faults(stim.Circuit("\n".join([*text, "OBSERVABLE_INCLUDE(0) rec[-32] rec[-1]"])))
    noise = noise_of("2208.05601", "d = 3")(p=p, data=range(7))
    of = import_module("p2208_05601").ShorRound.trial(observables=basis, unproved=True)
    new = faults(of.circuit(noise))
    assert old.keys() == new.keys() and len(old) == 99
    assert new == pytest.approx(old, rel=1e-9)


@pytest.mark.filterwarnings("ignore:.*NOT PROVED", "ignore:.*is not proved")
@pytest.mark.parametrize(
    "rule, exact", [("adaptive weak", 4.17511e-4), ("adaptive strong", 1.66242e-3)]
)
def test_the_rules_of_2208_05601_have_their_rates(rule, exact):
    """The program with the noise and the decoder of the paper. The exact rate is from the distribution of the error on the data and of
    the last syndrome, round by round, for p = 0.001. The circuits of the study have it, too."""
    study = import_module("s2208_05601")
    trial, noise = study.by_program(rule), study.cats(0.001)
    found = logical_error_rate(
        trial, noise=noise, decoder=study.Twice, unproved=True, rel_err=0.03, seconds=30, seed=1
    )
    assert found.ler == pytest.approx(exact, rel=0.08)


@pytest.mark.filterwarnings("ignore:.*NOT PROVED", "ignore:.*is not proved")
@pytest.mark.parametrize("rule", ["Shor", "adaptive strong", "adaptive weak"])
def test_the_programs_have_the_average_number_of_rounds_of_2208_05601(rule):
    """The programs count their `rounds`. The study counts them with its own circuits."""
    study, p = import_module("s2208_05601"), 0.01
    each = dict(noise=study.cats(p), decoder=study.Twice, unproved=True, workers=2)
    program = experiment(study.by_program(rule), **each)

    def precise(count):
        """With so much time that the interval is narrow, also on a slow computer."""
        for seconds in (2, 8, 32, 128):
            value, low, high = count(seconds)
            if high - low < 0.008 * value:
                break
        return value

    def counted(seconds):
        found = program.means(seconds, 0)["𝔼[rounds]"]
        return float(found), found.low, found.high

    def by_study(seconds):
        found = study.rounds(3, rule, p, seconds, 2, 1)
        return found.value, found.low, found.high

    # each standard error is at most 0.2 %, so this is more than four of them for the difference
    assert precise(counted) == pytest.approx(precise(by_study), rel=0.013)


def test_the_table_of_2208_05601():
    """For every pair of errors on one qubit, or none: the table for the first, and then for both together after a correction."""
    study = import_module("s2208_05601")
    code = study.Color(3).check_matrices(unproved=True)
    errors = np.vstack([np.zeros(7, int), np.eye(7, dtype=int)])
    syndromes, flipped = errors @ code.hz.T % 2, errors @ code.logicals[1][0] % 2
    model = stim.DetectorErrorModel(
        "\n".join(f"detector({3 + i}, {t}) D{3 * t + i}" for t in (0, 1) for i in range(3))
        + "\nerror(0.1) D0 L0"
    )
    first, then = (part.ravel() for part in np.mgrid[:8, :8])
    answers = study.Twice(model).decode_batch(
        np.hstack([syndromes[first], syndromes[then]]).astype(bool)
    )
    assert (answers.ravel() == flipped[first] ^ flipped[then]).all()
