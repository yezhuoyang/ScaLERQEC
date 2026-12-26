"""Tests of LeakageSampler.

Small random circuits are compared with exact density matrices, most of them without any statistics:
`law` gives the output space for one course of events, and summing over all of them gives the
complete law. On two QCCD circuits (in `data`) and a larger one the two algorithms are compared with
each other and with Stim. Statistical tests check that the sampler really draws from this law, and
compare it with Clifft. Their seeds are fixed, and with other seeds a correct program would fail
less than once in 10^4 runs.
"""

import gzip
import itertools
import math
import pathlib
import re

import leakage_oracle as oracle
import numpy as np
import pytest
import stim
from scipy import stats

from scalerqec import _engine

DATA = pathlib.Path(__file__).parent / "data"
ONE = [name for name, gate in oracle.UNITARY.items() if gate.is_single_qubit_gate]
TWO = [name for name, gate in oracle.UNITARY.items() if gate.is_two_qubit_gate]
# by the operator on the first qubit
CONTROLLED = {"X": ["XCX", "XCY", "XCZ"], "Y": ["YCX", "YCY", "YCZ"], "Z": ["CX", "CY", "CZ"]}
RETURNS = {
    "zero": (1.0, 0.0),
    "one": (0.0, 1.0),
    "some": (0.3, 0.5),
    "all": (0.4, 0.6),
    "repump_0": (0.78, 0.10),
}


def sampler(text, transitions=RETURNS, leaked_one=0.5, **options):
    matrices = {}
    for name, (zero, one) in transitions.items():
        matrices[name] = np.zeros((5, 5))
        matrices[name][:2, 2:4] = [[zero], [one]]
    return _engine.LeakageSampler(text, matrices, leaked_one, **options)


def random_circuit(rng, qubits, length, noisy=False, leakiness=1.0, outputs="random", budget=5):
    """A random circuit over everything that the sampler supports.

    One line in four has a second operation, which can share qubits with the first one. Without
    `noisy` all noise has probability 0 or 1, and with it one line in ten. Then `budget` limits the
    number of places with random events or choices. The outputs are "random" sets of measurement
    results, "all" results, or "fixed": see `closed`.
    """
    lines, records, chain = [], 0, False
    can_leak = set()  # qubits that may be leaked now

    def pick(options):
        return options[rng.integers(len(options))]

    def p(high=1.0):
        return rng.uniform(0.02, high) if noisy and rng.random() < 0.9 else 1.0

    def disjoint(n):
        q = rng.dirichlet(np.ones(n + 1))[:n] if noisy else np.eye(n + 1)[rng.integers(n + 1)][:n]
        q[rng.random(n) < 0.3] = 0
        return ", ".join(map(repr, q.tolist()))

    kinds = {
        "two": 30,
        "one": 14,
        "product": 3,
        "feedback": 4,
        "leak": 9 * leakiness,
        "return": 9 * leakiness,
        "partner": 5 * leakiness,
        "reset": 4,
        "measure": 8,
        "herald": 2,
        "pauli": 8,
        "chain": 3,
        "joint": 3,
        "heralded": 2,
        "pad": 1,
    }
    names, weights = list(kinds), np.array(list(kinds.values()), float)
    while len(lines) < length:
        kind = names[rng.choice(len(names), p=weights / weights.sum())]
        a, b, *more = rng.permutation(qubits).tolist()
        pairs = [(a, b)] + [tuple(rng.permutation(qubits)[:2].tolist())] * (rng.random() < 0.25)
        ones, twos = " ".join(str(q) for q, _ in pairs), " ".join(f"{q} {r}" for q, r in pairs)
        safe = [q for q in range(qubits) if q not in can_leak]
        if kind in ("leak", "return", "partner", "pauli", "chain", "heralded") and noisy:
            if budget < len(pairs):
                continue
            budget -= len(pairs)
        if kind in ("measure", "joint", "herald", "heralded", "pad"):
            new = (
                len(pairs)
                if kind in ("measure", "herald")
                else int(kind != "joint" or len(safe) > 1)
            )
            if records + new > 9:
                continue
            records += new
        if kind == "two":
            lines.append(f"{pick(TWO)} {twos}")
        elif kind == "one":
            lines.append(f"{pick(ONE)} {ones}")
        elif kind == "product":
            factors = [
                f"{'!' * (rng.random() < 0.2)}{pick('XYZ')}{q}"
                for q in [a, b, *more][: rng.integers(1, 4)]
            ]
            lines.append(f"{pick(['SPP', 'SPP_DAG'])} {'*'.join(factors)}")
        elif kind == "feedback" and records:
            name, bit = (
                pick(["CX", "CY", "CZ", "XCZ", "YCZ"]),
                f"rec[-{rng.integers(1, records + 1)}]",
            )
            lines.append(f"{name} {a} {bit}" if name[1:] == "CZ" else f"{name} {bit} {a}")
        elif kind == "leak":
            lines.append(f"LEAKAGE({p()!r}) {ones}")
            can_leak |= {q for q, _ in pairs}
        elif kind == "return":
            name = pick(["zero", "one", "some", "all"] if noisy else ["zero", "one"])
            lines.append(f"LEVEL_TRANSITION[{name}] {ones}")
            can_leak -= {q for q, _ in pairs if name != "some"}
        elif kind == "partner":
            spread = rng.random() < 0.3
            lines.append(f"LEAKAGE_INTERACTION({disjoint(3)}, {p() if spread else 0.0!r}) {twos}")
            for q, r in pairs:
                can_leak |= {r} if q in can_leak and spread else set()
        elif kind == "reset":
            lines.append(f"{pick(['R', 'RX', 'RY'])} {ones}")
            can_leak -= {q for q, _ in pairs}
        elif kind == "measure":
            name = pick(["M", "MX", "MY", "MR", "MRX", "MRY"])
            lines.append(
                f"{name}{f'({p()!r})' * (rng.random() < 0.2 and not noisy)} "
                + " ".join("!" * (rng.random() < 0.3) + str(q) for q, _ in pairs)
            )
            can_leak -= {q for q, _ in pairs if name[:2] == "MR"}
        elif kind == "herald":
            lines.append(f"HERALD_LEAKAGE_EVENT {ones}")
        elif kind == "pauli":
            name = pick(
                [
                    "X_ERROR",
                    "Y_ERROR",
                    "Z_ERROR",
                    "DEPOLARIZE1",
                    "DEPOLARIZE2",
                    "PAULI_CHANNEL_1",
                    "PAULI_CHANNEL_2",
                ]
            )
            if name.startswith("D") and not noisy:
                continue
            argument = disjoint(3 if name.endswith("1") else 15) if name[0] == "P" else repr(p(0.9))
            lines.append(f"{name}({argument}) {twos if name.endswith('2') else ones}")
        elif kind == "chain":
            name = "ELSE_CORRELATED_ERROR" if chain and rng.random() < 0.6 else "E"
            chain = True
            lines.append(
                f"{name}({p()!r}) "
                + " ".join(f"{pick('XYZ')}{q}" for q in [a, b, *more][: rng.integers(1, 4)])
            )
        elif kind == "joint" and len(safe) > 1:
            a, b, *_ = rng.permutation(safe).tolist()
            name = pick(["MXX", "MYY", "MZZ", "MPP"])
            lines.append(
                f"MPP {'!' * (rng.random() < 0.3)}{pick('XYZ')}{a}*{pick('XYZ')}{b}"
                if name == "MPP"
                else f"{name} {a} !{b}"
            )
        elif kind == "heralded":
            if not safe:
                lines.append(f"R {a}")
                can_leak.discard(a)
                safe = [a]
            lines.append(
                f"HERALDED_ERASE({p()!r}) {pick(safe)}"
                if noisy and rng.random() < 0.5
                else f"HERALDED_PAULI_CHANNEL_1({disjoint(4)}) {pick(safe)}"
            )
        elif kind == "pad":
            lines.append(f"MPAD {rng.integers(2)}")
    if outputs == "fixed":
        return closed(rng, lines, qubits)
    lines += [f"{pick(['M', 'MX', 'MY'])} {q}" for q in range(qubits)]
    records += qubits
    if outputs == "all":
        lines += [f"DETECTOR rec[-{k}]" for k in range(records, 0, -1)]
    else:
        for name in ["DETECTOR"] * 5 + ["OBSERVABLE_INCLUDE(1)"] * 2:
            lines.append(
                f"{name} "
                + " ".join(f"rec[-{k + 1}]" for k in rng.permutation(records)[: rng.integers(1, 5)])
            )
    return "\n".join(lines)


def one_stretch(rng, qubits, length):
    """Qubit 0 leaks and meets the others.

    Most gates see the same operator on it, so that they can share a coin, unless what happens in
    between changes the operator or its value. Placeholders are the same everywhere in a step.
    """
    lines, operator = [], "XYZ"[rng.integers(3)]

    def pick(options):
        return options[rng.integers(len(options))]

    def add(number, steps):
        for step in rng.choice(
            list(steps), size=number, p=np.array(list(steps.values())) / sum(steps.values())
        ):
            b = int(rng.integers(1, qubits))
            lines.append(
                step.format(
                    b=b,
                    q=pick([0, b]),
                    pair=pick([f"0 {b}", f"{b} 0"]),
                    one=pick(["X", "Y", "Z", pick(ONE)]),
                    two=pick(TWO),
                    same=pick(CONTROLLED[operator]),
                    other=pick(CONTROLLED[pick("XYZ")]),
                    R=pick(["R", "RX", "RY"]),
                    value=pick(["zero", "one"]),
                    error=pick(["X_ERROR", "Y_ERROR", "Z_ERROR"]),
                    pauli=", ".join(map(str, np.eye(15)[rng.integers(15)])),
                )
            )

    add(2 * qubits, {"{one} {q}": 3, "{two} {pair}": 1, "{error}(1) {q}": 1, "{R} {b}": 1})
    lines.append("LEAKAGE(1) 0")
    there_and_back = "{other} 0 {b}\n{error}(1) {b}\n{other} 0 {b}"
    both_leaked = "LEAKAGE(1) {b}\n{other} 0 {b}\nLEVEL_TRANSITION[{value}] {b}\n" * 2
    add(
        length,
        {
            "{same} 0 {b}": 8,
            "{one} {q}": 4,
            "{two} {pair}": 1,
            "{error}(1) {q}": 1,
            "PAULI_CHANNEL_2({pauli}) {pair}": 1,
            there_and_back: 1,
            both_leaked: 2,
            "LEVEL_TRANSITION[{value}] {q}": 1,
            "LEAKAGE(1) {q}": 1,
        },
    )
    return closed(rng, lines, qubits)


def closed(rng, lines, qubits):
    """The circuit with the most sensitive outputs: in the end all qubits return, all stabilizers of
    the noiseless state are measured, and the detectors are a basis of all parities of results that
    are fixed without noise.
    """
    lines = lines + [
        f"LEVEL_TRANSITION[{'zero' if rng.random() < 0.5 else 'one'}] {q}" for q in range(qubits)
    ]
    state = stim.TableauSimulator()
    state.do(oracle.noiseless(oracle.instructions("\n".join(lines))))
    state.set_num_qubits(qubits)
    for p in state.canonical_stabilizers():
        lines.append("MPP " + "*".join(f"{'IXYZ'[p[q]]}{q}" for q in range(qubits) if p[q]))

    shots = (
        oracle.noiseless(oracle.instructions("\n".join(lines)))
        .compile_sampler(seed=1)
        .sample(60)
        .tolist()
    )
    records = len(shots[0])
    values = [sum(bit << i for i, bit in enumerate(shot)) for shot in shots]
    # the lead of each basis vector
    random = {b.bit_length() - 1: b for b in affine(0, [v ^ values[0] for v in values])[1]}
    for r in set(range(records)) - set(random):
        lines.append(
            "DETECTOR "
            + " ".join(
                f"rec[-{records - k}]"
                for k in [r] + [lead for lead, b in random.items() if b >> r & 1]
            )
        )
    return "\n".join(lines)


def to_outputs(rows, sampler, detectors):
    """Rows as integers: bit i is detector i, bit detectors + j is observable j."""
    split = 8 * sampler.layout.det_bytes
    if split < 64 and rows.shape[1] == 1:
        rows = rows[:, 0].astype(np.uint64)
        return (
            rows & np.uint64((1 << split) - 1) | rows >> np.uint64(split) << np.uint64(detectors)
        ).tolist()
    values = [int.from_bytes(row.tobytes(), "little") for row in np.ascontiguousarray(rows)]
    return [v & (1 << split) - 1 | v >> split << detectors for v in values]


def affine(constant, generators):
    """A canonical form of the set constant + span(generators): the reduced constant, and the
    reduced basis.
    """
    basis = {}
    for v in generators:
        for lead, b in basis.items():
            if v >> lead & 1:
                v ^= b
        if v:
            lead = v.bit_length() - 1
            basis = {k: b ^ v if b >> lead & 1 else b for k, b in basis.items()} | {lead: v}
    for lead, b in basis.items():
        if constant >> lead & 1:
            constant ^= b
    return constant, sorted(basis.values())


def elements(space):
    constant, basis = space
    out = [constant]
    for b in basis:
        out += [v ^ b for v in out]
    return out


def space(sampler, detectors, events, choices, general=False):
    rows, path = sampler.law(np.array(events, np.uint32), np.array(choices, np.uint8), general)
    values = to_outputs(rows, sampler, detectors)
    return affine(values[0], values[1:]), path


def choice_options(program, transitions, leaked_one):
    """For every classical choice of the circuit, its values and their probabilities, in the order
    of LeakageSampler.law.
    """
    options = []
    for _, name, tag, args, targets in program:
        if name == "LEVEL_TRANSITION":
            zero, one = transitions[tag]
            options += [[(0, 1 - zero - one), (1, zero), (2, one)]] * len(targets)
        elif name == "LEAKAGE_INTERACTION":
            pauli = [1 - sum(args[:3]), *args[:3]]
            each = [
                (k + 4 * s, x * y)
                for s, y in enumerate((1 - args[3], args[3]))
                for k, x in enumerate(pauli)
            ]
            options += [each] * (len(targets) // 2)
        elif name in oracle.MEASURE and leaked_one != 0.5:
            options += [[(0, 1 - leaked_one), (1, leaked_one)]] * len(targets)
    return [[(value, p) for value, p in each if p > 1e-15] for each in options]


def event_options(sampler):
    """Independent factors of the law of the primary events: lists of (events, probability).

    Errors on the same place combine to another error there, so it is enough to know the probability
    of each product.
    """
    leaks, factors = sampler.leaks, []
    rate, group, origin = sampler.rate, sampler.group, sampler.origin
    for e in range(leaks):
        factors.append([((), math.exp(-rate[e])), ((e,), -math.expm1(-rate[e]))])
    for g in range(1, group.max(initial=0) + 1):
        members = np.flatnonzero(group == g)
        total = rate[members].sum()
        factors.append(
            [((), math.exp(-total))]
            + [((e,), -math.expm1(-total) * rate[e] / total) for e in members]
        )
    places = {}
    for e in leaks + np.flatnonzero(group[leaks:] == 0):
        places.setdefault((origin["line"][e], *origin["qubit"][e]), []).append(e)
    for members in places.values():
        law = {0: ((), 1.0)}  # product of the errors: (events that give it, probability)
        for e in members:
            odd, code = (
                -math.expm1(-2 * rate[e]) / 2,
                int(origin["pauli"][e] @ [1, 4]) if len(members) > 1 else 1,
            )
            old, law = law, {}
            for c, (events, p) in old.items():
                for new, chosen, q in ((c, events, 1 - odd), (c ^ code, (*events, e), odd)):
                    before = law.get(new, (chosen, 0.0))
                    law[new] = (min(before[0], chosen, key=len), before[1] + p * q)
        factors.append(list(law.values()))
    return factors


def repeated(rng, sampler, events):
    """The same course of events, written with more of them: an error that happens twice does
    nothing, leaking twice is leaking, and of a group of exclusive events only the first one counts.
    """
    group = sampler.group
    more = [e for e in events if e < sampler.leaks or group[e]] + [
        int(rng.choice(np.flatnonzero(group == group[e]))) for e in events if group[e]
    ]
    if (group[sampler.leaks :] == 0).any():
        more += [sampler.leaks + int(rng.choice(np.flatnonzero(group[sampler.leaks :] == 0)))] * 2
    return [*events, *rng.permutation(np.array(more, int)).tolist()]


def distance(p, q):
    """Total variation distance."""
    return sum(abs(p.get(k, 0) - q.get(k, 0)) for k in p.keys() | q.keys()) / 2


# ---- exact tests on small circuits


def check_course(text, leaked_one=0.5):
    """Both algorithms against density matrices, for a circuit in which all noise is certain.

    Returns the path.
    """
    program = oracle.instructions(text)
    detectors = oracle.outputs(program)[1]
    truth = oracle.exact_law(text, RETURNS, leaked_one)
    assert max(abs(p * len(truth) - 1) for p in truth.values()) < 1e-9, text
    s = sampler(text, leaked_one=leaked_one)
    choices = [value for [(value, _)] in choice_options(program, RETURNS, leaked_one)]
    assert len(choices) == s.choices
    (fast, path), (slow, _) = (
        space(s, detectors, [], choices, general) for general in (False, True)
    )
    assert sorted(elements(fast)) == sorted(truth) == sorted(elements(slow)), text
    return path


@pytest.mark.parametrize(
    "seed, qubits, length, leakiness, outputs",
    [
        (1, 2, 16, 1.0, "random"),
        (2, 3, 30, 1.0, "random"),
        (3, 4, 40, 0.4, "random"),
        (4, 3, 20, 0.6, "all"),
        (5, 5, 40, 0.5, "random"),
        (6, 3, 30, 0.7, "fixed"),
        (7, 4, 30, 0.5, "fixed"),
    ],
)
def test_one_course_of_events(seed, qubits, length, leakiness, outputs):
    rng = np.random.default_rng(seed)
    paths = [
        check_course(
            random_circuit(
                rng, qubits, int(rng.integers(4, length)), leakiness=leakiness, outputs=outputs
            ),
            float(rng.choice([0.5, 0.5, 0.0, 1.0])),
        )
        for _ in range(150)
    ]
    assert paths.count(1) >= 5 and paths.count(2) >= 5


@pytest.mark.parametrize("seed, qubits, length", [(1, 3, 7), (2, 5, 11)])
def test_one_stretch(seed, qubits, length):
    rng = np.random.default_rng(seed)
    paths = [
        check_course(one_stretch(rng, qubits, int(rng.integers(2, length)))) for _ in range(500)
    ]
    assert min(paths.count(1), paths.count(2)) >= 100


@pytest.mark.parametrize(
    "name, flip",
    [("M", "X 0"), ("MR", "X 0"), ("MX", "Z 0"), ("MRX", "Z 0"), ("MY", "I 0"), ("MRY", "I 0")],
)
def test_the_noiseless_shot_behind_the_flips(name, flip):
    """Two results are random and always different.

    The one that is written first is 0 without noise, whatever its qubit.
    """
    for a, b in (0, 1), (1, 0):
        text = (
            f"H 0\nCX 0 1\n{flip}\nLEAKAGE(1) {a}\n{name} {a} !{b}\nDETECTOR rec[-2]\nDETECTOR "
            "rec[-1]"
        )
        check_course(text, leaked_one=1.0)
        flips = sampler(text, leaked_one=1.0).sample(100, seed=1)[0]
        assert (flips & 1).all() and 20 < (flips >> 1).sum() < 80


@pytest.mark.parametrize("seed, leaked_one", [(1, 0.5), (2, 0.5), (3, 0.3)])
def test_complete_law(seed, leaked_one):
    """The sum over all events and choices, with the probabilities that the rates imply, is the law
    of the noisy circuit.
    """
    rng = np.random.default_rng(seed)
    done = grouped = 0
    while done < 40:
        text = random_circuit(
            rng,
            int(rng.integers(2, 4)),
            int(rng.integers(5, 25)),
            noisy=True,
            outputs="fixed" if done % 2 else "random",
        )
        program = oracle.instructions(text)
        s = sampler(text, leaked_one=leaked_one)
        factors = event_options(s) + [
            [((value,), p) for value, p in each]
            for each in choice_options(program, RETURNS, leaked_one)
        ]
        if math.prod(map(len, factors)) > 4000:
            continue
        number_of_factors = len(factors) - s.choices
        law, detectors = {}, oracle.outputs(program)[1]
        lines = np.split(s.origin["line"].astype(int), [s.leaks])
        # also if an ELSE_CORRELATED_ERROR is far from its E
        assert all((np.diff(part) >= 0).all() for part in lines), text
        for course in itertools.product(*factors):
            p = math.prod(q for _, q in course)
            events = sum((e for e, _ in course[:number_of_factors]), ())
            choices = sum((c for c, _ in course[number_of_factors:]), ())
            outputs = elements(space(s, detectors, repeated(rng, s, events), choices)[0])
            for out in outputs:
                law[out] = law.get(out, 0) + p / len(outputs)
        assert distance(law, oracle.exact_law(text, RETURNS, leaked_one)) < 1e-9, text
        done += 1
        grouped += s.group.max(initial=0) > 0
    assert grouped >= 5


def test_rules_that_look_right():
    """Simpler rules would be wrong here."""
    # "It gets a uniformly random Pauli if Z was not fixed": two of them are not independent here.
    text = """H 0
        CX 0 1
        LEAKAGE(1) 0 1
        LEVEL_TRANSITION[zero] 0 1
        M 0 1
        DETECTOR rec[-1]
        DETECTOR rec[-2]
        DETECTOR rec[-1] rec[-2]"""
    assert space(sampler(text), 3, [], [1, 1])[0] == (0, [])
    assert space(sampler(text), 3, [], [1, 2])[0] == (0b101, [])
    # "If the noiseless circuit fixes Z to v, X^(v + b) sets the qubit to |b>": an earlier error may
    # have flipped Z.
    text = "X_ERROR({}) 0\nLEAKAGE(1) 0\nLEVEL_TRANSITION[zero] 0\nM 0\nDETECTOR rec[-1]"
    assert [space(sampler(text.format(p)), 1, [], [1])[0] for p in (0, 1)] == [(0, []), (0, [])]
    # "Gates that see the same operator on the leaked qubit toss the same coin": here the operators
    # are Z and -Z.
    text = """H 0
        LEAKAGE(1) 0
        CX 0 1
        {}
        CX 0 2
        M 1 2
        DETECTOR rec[-1] rec[-2]"""
    assert check_course(text.format("X 0")) == 1
    # "An operator that comes back has the value that it had before": qubit 3 has returned as |1>
    # while Z0 was Z0 Z3.
    skipped = "LEAKAGE(1) 3\nCX 3 0\nLEVEL_TRANSITION[one] 3\n"
    assert check_course(text.format(2 * skipped)) == 2


def test_without_leakage_it_is_the_fault_table():
    """All characters E[(-1)^(a . output)] of the law are those of the fault table of the same
    circuit.
    """

    def characters(masks, constant, coins, columns, rate, group):
        odd = lambda values: np.bitwise_count(np.array(values, np.int64)[None] & masks[:, None]) & 1
        out = np.where(
            (odd(coins) if coins else np.zeros((len(masks), 1))).any(1),
            0.0,
            1.0 - 2 * odd([constant])[:, 0],
        )
        flips = odd(columns) if columns else np.zeros((len(masks), 0))
        for g in range(group.max(initial=0) + 1):
            r = np.where(group == g, rate, 0.0)
            hit = flips @ r
            total = r.sum()
            out = out * (
                np.exp(-2 * hit) if g == 0 else 1 - 2 * -np.expm1(-total) * hit / max(total, 1e-300)
            )
        return out

    rng = np.random.default_rng(1)
    for _ in range(100):
        text = random_circuit(
            rng,
            int(rng.integers(2, 5)),
            int(rng.integers(5, 40)),
            noisy=True,
            leakiness=0,
            budget=8,
            outputs="all" if rng.random() < 0.3 else "random",
        )
        text = re.sub(
            r"HERALD_LEAKAGE_EVENT(.*)", lambda m: "MPAD" + " 0" * len(m[1].split()), text
        )
        s, table = sampler(text), _engine.compile_circuit(text)
        detectors, bits = table.detectors, table.detectors + table.observables
        masks = rng.integers(1 << bits, size=300) if bits > 8 else np.arange(1 << bits)
        rows = [to_outputs(s.law([e], [])[0], s, detectors)[0] for e in range(len(s.rate))]
        constant, *coins = to_outputs(s.law([], [])[0], s, detectors)
        ours = characters(masks, constant, coins, [r ^ constant for r in rows], s.rate, s.group)
        sets = lambda start, flipped: [
            sum(1 << b for b in flipped[i:j].tolist())
            for i, j in itertools.pairwise(start.tolist())
        ]
        theirs = characters(
            masks,
            sum(1 << b for b in table.constant.tolist()),
            sets(table.coin_start, table.coin_bits),
            sets(table.start, table.bits),
            table.rate,
            table.group,
        )
        assert np.abs(ours - theirs).max() < 1e-12, text


# ---- large circuits


class Kit:
    def __init__(self, text, stretch=1.0):
        self.text = re.sub(
            r"LEAKAGE\((.*?)\)", lambda m: f"LEAKAGE({float(m[1]) * stretch!r})", text
        )
        self.program = oracle.instructions(self.text)
        self.masks, self.detectors, _ = oracle.outputs(self.program)
        self.reference = oracle.reference(self.program)
        self.sampler = sampler(self.text)
        origin = self.sampler.origin
        self.line, self.qubit, self.pauli = (
            origin["line"].tolist(),
            origin["qubit"].tolist(),
            origin["pauli"].tolist(),
        )
        # What a leaked qubit can come to: per qubit (line, name, number of the choice)
        self.stops, self.kinds = {}, []
        for line, name, _, _, targets in self.program:
            if name == "LEAKAGE_INTERACTION":
                self.kinds += "P" * (len(targets) // 2)
            elif (
                name == "LEVEL_TRANSITION"
                or name in oracle.RESET
                or name in oracle.MEASURE
                or name in TWO
            ):
                for t in targets:
                    self.stops.setdefault(int(t), []).append((line, name, len(self.kinds)))
                    self.kinds += "T" * (name == "LEVEL_TRANSITION")
        self.kinds = np.array(self.kinds)
        assert len(self.kinds) == self.sampler.choices

    def choices(self, rng, stay):
        """Random choices: a leaked qubit misses each return with probability `stay`, and always
        disturbs its partners.
        """
        returns = rng.choice(3, size=len(self.kinds), p=[stay, (1 - stay) / 2, (1 - stay) / 2])
        return np.where(self.kinds == "T", returns, rng.integers(4, size=len(self.kinds))).astype(
            np.uint8
        )

    def both(self, events, choices):
        fast, path = space(self.sampler, self.detectors, events, choices)
        slow, _ = space(self.sampler, self.detectors, events, choices, general=True)
        assert fast == slow, (path, events)
        return fast, path

    def stim(self, events, choices, seed):
        """The output space according to Stim."""
        errors = {}
        for e in events:
            if e >= self.sampler.leaks:
                key = self.line[e], tuple(q for q in self.qubit[e] if q >= 0)
                errors[key] = [a ^ b for a, b in zip(errors.get(key, (0, 0)), self.pauli[e])]
        errors = {key: "".join("IXZY"[c] for c in codes) for key, codes in errors.items()}
        leaks = {(self.line[e], self.qubit[e][0]) for e in events if e < self.sampler.leaks}
        circuit = oracle.pattern_circuit(self.program, leaks, errors, choices)
        first, *others = oracle.sampled_space(
            circuit, self.masks, self.reference, len(self.masks) + 60, seed
        )
        return affine(first, [first ^ v for v in others])

    def random_events(self, rng, leaks, errors):
        n = self.sampler.leaks
        return [
            *rng.choice(n, leaks, replace=False).tolist(),
            *(n + rng.choice(len(self.line) - n, errors, replace=False)).tolist(),
        ]


@pytest.fixture(scope="module", params=["surface3", "color3"])
def small_kit(request):
    return Kit(gzip.decompress((DATA / f"leakage_{request.param}.clifft.gz").read_bytes()).decode())


def test_every_single_leak(small_kit):
    """Every place where a qubit can leak in the small circuits, with every place where it can
    return, as |0> and as |1>.
    """
    rng, seen, paths = np.random.default_rng(1), set(), [0, 0, 0]
    for e in range(small_kit.sampler.leaks):
        q = small_kit.qubit[e][0]
        ahead = [stop for stop in small_kit.stops.get(q, []) if stop[0] > small_kit.line[e]]
        # nothing happens to the qubit between this leak and one that was tried
        if not ahead or (q, ahead[0]) in seen:
            continue
        seen.add((q, ahead[0]))
        choices = small_kit.choices(rng, 0.0)
        for _, name, number in ahead:
            if name in oracle.RESET:
                break
            if name == "LEVEL_TRANSITION":
                for choices[number] in (1, 2, 0):
                    if choices[number]:
                        paths[small_kit.both([e], choices)[1]] += 1
        paths[small_kit.both([e], choices)[1]] += 1
    assert paths[1] > 2500 and 0 < paths[2] < 0.15 * paths[1]


def test_several_leaks(small_kit):
    rng, paths = np.random.default_rng(2), [0, 0, 0]
    for _ in range(3000):
        events = small_kit.random_events(rng, int(rng.integers(1, 7)), int(rng.integers(0, 5)))
        paths[small_kit.both(events, small_kit.choices(rng, rng.choice([0.1, 0.5, 0.9])))[1]] += 1
    assert min(paths[1:]) > 100


def test_against_stim(small_kit):
    rng = np.random.default_rng(3)
    for seed in range(60):
        events = small_kit.random_events(rng, int(rng.integers(0, 6)), int(rng.integers(0, 6)))
        choices = small_kit.choices(rng, rng.choice([0.1, 0.5, 0.9]))
        assert small_kit.stim(events, choices, seed) == small_kit.both(events, choices)[0], events


def leaky_memory(distance, rounds, random_detectors):
    """Stim's surface code memory, with gates that leak and disturb the partners of leaked qubits,
    and a transition in every round. With `random_detectors` it also reports the first syndrome, of
    which one half is random without noise.
    """
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
    )
    lines, syndromes = [], 0
    data = " ".join(
        str(t.value) for t in next(op for op in circuit if op.name == "RX").targets_copy()
    )
    for op in circuit.flattened():
        if op.name in ("QUBIT_COORDS", "SHIFT_COORDS", "TICK"):
            continue
        lines.append(str(op))
        if op.name == "CX":
            pairs = [(a.value, b.value) for a, b in op.target_groups()]
            lines.append(
                "LEAKAGE_INTERACTION(0.25, 0.25, 0.25, 0) "
                + " ".join(f"{a} {b} {b} {a}" for a, b in pairs)
            )
            lines.append("LEAKAGE(0.0002) " + " ".join(f"{a} {b}" for a, b in pairs))
        elif op.name == "MR":
            if random_detectors and syndromes == 0:
                lines += [f"DETECTOR rec[-{k}]" for k in range(1, distance**2)]
            lines.append(f"LEVEL_TRANSITION[repump_0] {data}")
            syndromes += 1
    return "\n".join(lines)


@pytest.mark.parametrize("random_detectors", [False, True])
def test_a_large_circuit(random_detectors):
    kit = Kit(leaky_memory(7, 7, random_detectors))
    assert (
        (len(kit.sampler.law([], [])[0]) == 1 + 24)
        if random_detectors
        else (len(kit.sampler.law([], [])[0]) == 1)
    )
    rng, paths = np.random.default_rng(4), [0, 0, 0]
    for i in range(400):
        few = i < 200
        events = kit.random_events(
            rng, int(rng.integers(1, 3 if few else 9)), int(rng.integers(0, 6))
        )
        choices = kit.choices(rng, 0.12 if few else 0.6)
        found, path = kit.both(events, choices)
        paths[path] += 1
        if i % 40 == 0:
            assert kit.stim(events, choices, i) == found, events
    assert paths[1] > 350


# ---- the random numbers


def counts_of(values, outcomes):
    """How often each of the outcomes occurs. Fails if anything else does."""
    values, counts = np.unique(np.asarray(values), return_counts=True)
    assert set(values.tolist()) <= set(outcomes), "an impossible output was drawn"
    return np.array([dict(zip(values.tolist(), counts.tolist())).get(o, 0) for o in outcomes])


def p_value(counts, probabilities):
    """The smallest binomial p-value of an outcome, times the number of outcomes.

    So it is exact, or too large.
    """
    shots, probabilities = counts.sum(), np.minimum(probabilities, 1)
    p = np.minimum(
        stats.binom.cdf(counts, shots, probabilities),
        stats.binom.sf(counts - 1, shots, probabilities),
    )
    return 2 * p.min() * len(p)


def squares(counts, probabilities):
    """(count - expectation)^2 / variance, which is 1 on average, for the outcomes that should occur
    at least ten times. The mean over many of them notices small deviations everywhere, and shots
    that are not independent.
    """
    use = (counts.sum() * probabilities > 10) & (probabilities < 0.9)
    expected = counts.sum() * probabilities[use]
    return ((counts[use] - expected) ** 2 / (expected * (1 - probabilities[use]))).tolist()


def packed_outputs(det, obs, detectors):
    """The outputs of bit-packed shots, as integers. For small circuits."""
    return sum(
        (x.astype(np.int64) << 8 * i + first)
        for first, a in ((0, det), (detectors, obs))
        for i, x in enumerate(a.T)
    )


def noisy_circuits(seed, number, **options):
    rng = np.random.default_rng(seed)
    for _ in range(number):
        text = random_circuit(
            rng, int(rng.integers(2, 5)), int(rng.integers(10, 30)), noisy=True, budget=8, **options
        )
        yield text, oracle.outputs(oracle.instructions(text))[1]


def test_samples_have_the_exact_law():
    """Plain sampling, sampling with Poisson numbers of events, and the same with other rates and
    weights.
    """
    p_values, spread, shots = [], [], 1 << 15
    for i, (text, detectors) in enumerate(
        [*noisy_circuits(5, 20), *noisy_circuits(6, 20, outputs="fixed")]
    ):
        leaked_one = 0.5 if i % 2 else 0.8
        law = oracle.exact_law(text, RETURNS, leaked_one)
        outcomes, probability = list(law), np.array(list(law.values()))
        s = sampler(text, leaked_one=leaked_one)
        plain = counts_of(packed_outputs(*s.sample(shots, seed=i), detectors), outcomes)
        rows, _, log_ratio = s.sample_events(
            _engine.poisson_counts(s.total_rate, shots, seed=i), seed=i
        )
        with_counts = counts_of(to_outputs(rows, s, detectors), outcomes)
        p_values += [p_value(plain, probability), p_value(with_counts, probability)]
        spread += squares(plain, probability) + squares(with_counts, probability)
        assert not log_ratio.any()
        if len(s.rate) == 0:
            continue
        tilted = sampler(
            text,
            leaked_one=leaked_one,
            draw_rate=s.rate * np.random.default_rng(i).uniform(0.7, 2.0, len(s.rate)),
        )
        assert np.isclose(tilted.total_rate, s.total_rate)
        rows, _, log_ratio = tilted.sample_events(
            _engine.poisson_counts(tilted.total_draw_rate, shots, seed=i), seed=i
        )
        weight = np.exp(tilted.total_draw_rate - s.total_rate + log_ratio)
        values = np.array(to_outputs(rows, s, detectors))
        for out, p in law.items():
            if p > 0.01:
                x = weight * (values == out)
                p_values.append(2 * stats.norm.sf(abs(x.mean() - p) / (x.std() / shots**0.5)))
    assert len(p_values) > 200 and min(p_values) > 1e-6 / len(p_values)
    assert len(spread) > 500 and 0.75 < np.mean(spread) < 1.25


def test_the_classical_chain():
    """Leaks, stays, returns, spreading and heralds, with many shots."""
    text = (
        "LEAKAGE(0.3) 0\nHERALD_LEAKAGE_EVENT 0 1\n"
        + """LEAKAGE_INTERACTION(0.1, 0.2, 0.3, 0.4) 0 1 1 0
        LEVEL_TRANSITION[some] 0 1
        LEAKAGE(0.05) 1
        HERALD_LEAKAGE_EVENT 0 1
        """
        * 3
        + "M 0 1\n"
        + "\n".join(f"DETECTOR rec[-{k}]" for k in range(1, 11))
    )
    law = oracle.exact_law(text, RETURNS)
    det, obs = sampler(text).sample(1 << 20, seed=1)
    assert len(law) > 100
    counts, probability = (
        counts_of(packed_outputs(det, obs, 10), list(law)),
        np.array(list(law.values())),
    )
    assert p_value(counts, probability) > 1e-6 and 0.4 < np.mean(squares(counts, probability)) < 1.8


@pytest.mark.parametrize("start", ["LEAKAGE(1)", "H"])
def test_every_shot_has_its_own_coins(start):
    """Reading 128 qubits that are leaked, or in the state |+>, gives 128 coins per shot.

    No two shots agree, and the coins are fair and independent.
    """
    qubits, shots = " ".join(map(str, range(128))), 1 << 14
    s = sampler(
        f"{start} {qubits}\nM {qubits}\n" + "\n".join(f"DETECTOR rec[-{k}]" for k in range(1, 129))
    )
    calls = [
        s.sample(shots, seed=seed, first=first)[0] for seed, first in ((1, 0), (1, shots), (2, 0))
    ]
    rows = np.concatenate([*calls, s.sample_events(np.zeros(shots), seed=1)[0].view(np.uint8)])
    assert len(np.unique(rows, axis=0)) == 4 * shots
    signs = np.c_[np.ones(len(rows)), 1.0 - 2 * np.unpackbits(rows, axis=1)]
    assert np.abs(signs.T @ signs / len(rows) - np.eye(129)).max() < 7 / len(rows) ** 0.5


def test_event_frequencies(small_kit):
    def check(events, rate):
        counts, probability = np.bincount(events, minlength=len(rate)), rate / rate.sum()
        assert (
            p_value(counts, probability) > 1e-6
            and 0.9 < np.mean(squares(counts, probability)) < 1.1
        )

    s, shots = small_kit.sampler, 200_000
    counts = np.full(shots, 7, np.uint32)
    check(s.sample_events(counts, seed=1)[1], s.rate)
    draw = np.where(np.arange(len(s.rate)) < s.leaks, 5 * s.rate, s.rate)
    tilted = sampler(small_kit.text, draw_rate=draw)
    _, events, log_ratio = tilted.sample_events(counts, seed=1)
    check(events, draw)
    assert np.allclose(
        log_ratio, -math.log(5) * (events.reshape(shots, 7) < s.leaks).sum(1), atol=1e-8
    )
    # The rates themselves are checked in the exact tests. Here: that they are complete.
    leaks = sum(
        -math.log1p(-args[0]) * len(targets)
        for _, name, _, args, targets in small_kit.program
        if name == "LEAKAGE"
    )
    assert math.isclose(s.rate[: s.leaks].sum(), leaks, rel_tol=1e-9)


def noncomp_sample(text, shots, seed, transitions=RETURNS, leaked_one=0.5):
    """Outputs from Clifft, relative to Stim's reference shot."""
    noncomp = pytest.importorskip("clifft").noncomp
    matrices = {}
    for name, (zero, one) in transitions.items():
        matrices[name] = np.zeros((5, 5))
        matrices[name][:2, 2:4] = [[zero], [one]]
    reading = [1 - leaked_one] * 3, [leaked_one] * 3
    model = noncomp.Model(
        transitions=matrices,
        classifier=noncomp.Classifier([[1, 0, *reading[0]], [0, 1, *reading[1]]]),
    )
    result = noncomp.compile(text, model, execution="online").sample(shots, seed=seed, threads=1)
    program = oracle.instructions(text)
    masks, detectors, _ = oracle.outputs(program)
    flipped = np.array([(oracle.reference(program) & mask).bit_count() % 2 for mask in masks], bool)
    return np.asarray(result.detectors, bool) ^ flipped[:detectors], np.asarray(
        result.observables, bool
    ) ^ flipped[detectors:]


def test_small_circuits_against_clifft():
    """Clifft's shots follow the exact law, so the semantics are the same."""
    p_values = []
    for i, (text, _detectors) in enumerate(noisy_circuits(6, 40, leakiness=1.5)):
        # Clifft does not know these, or not together with leakage, or not in this place.
        text = re.sub(
            r"(?m)^(MPP|MXX|MYY|MZZ|HERALDED_ERASE|HERALDED_PAULI_CHANNEL_1|MPAD).*$", "M 0", text
        )
        text = re.sub(
            r"(?m)^(CX|CY|CZ|XCZ|YCZ) (\d+ )?(rec\S+)( \d+)?$",
            lambda m: f"CX {m[3]} {(m[2] or m[4]).strip()}",
            text,
        )
        text = re.sub(
            r"(?m)^((?!E|ELSE_CORRELATED_ERROR).*\n|^)ELSE_CORRELATED_ERROR", r"\1E", text
        )
        leaked_one = 0.5 if i % 2 else 0.8
        det, obs = noncomp_sample(text, 4000, i + 1, leaked_one=leaked_one)
        law = oracle.exact_law(text, RETURNS, leaked_one)
        bits = np.concatenate([det, obs], axis=1).astype(np.int64)
        values = (bits << np.arange(bits.shape[1])).sum(1)
        p_values.append(p_value(counts_of(values, list(law)), np.array(list(law.values()))))
    assert min(p_values) > 1e-6 / len(p_values)


def test_small_kits_against_clifft(small_kit):
    """Rates of all outputs and of all pairs of outputs, with ten times the leakage."""
    kit, shots, more = Kit(small_kit.text, 10), 12_000, 1 << 21
    bits = np.concatenate(noncomp_sample(kit.text, shots, 1), axis=1).astype(np.float32)
    clifft = (bits.T @ bits).astype(int)
    det, obs = kit.sampler.sample(more, seed=1)
    ours = np.zeros(clifft.shape)
    for i in range(0, more, 1 << 17):
        parts = [
            np.unpackbits(a[i : i + (1 << 17)], axis=1, count=n, bitorder="little")
            for a, n in ((det, kit.detectors), (obs, len(kit.masks) - kit.detectors))
        ]
        bits = np.concatenate(parts, axis=1).astype(np.float32)
        ours += bits.T @ bits
    k, p = clifft[np.triu_indices(len(clifft))], ours[np.triu_indices(len(ours))] / more
    p_values = 2 * np.minimum(stats.binom.cdf(k, shots, p), stats.binom.sf(k - 1, shots, p))
    assert p.max() > 0.02 and p_values.min() > 1e-6 / len(p)


# ---- the interface


def test_shots_do_not_depend_on_threads_or_position(small_kit):
    s = Kit(small_kit.text, 100).sampler
    det, obs = s.sample(5000, seed=3, threads=1)
    assert det.any() and obs.any()
    for threads in (2, 0):
        again = s.sample(5000, seed=3, threads=threads)
        assert np.array_equal(again[0], det) and np.array_equal(again[1], obs)
    later = s.sample(700, seed=3, first=2 * s.chunk_shots)
    assert np.array_equal(later[0], det[2 * s.chunk_shots :][:700])
    assert not np.array_equal(s.sample(5000, seed=4)[0], det)
    counts = _engine.poisson_counts(s.total_rate, 5000, seed=1)
    first, second = (s.sample_events(counts, seed=3, threads=t) for t in (1, 3))
    assert all(np.array_equal(a, b) for a, b in zip(first, second))


def test_render(small_kit):
    s = small_kit.sampler
    shots, rng = 3000, np.random.default_rng(1)
    counts = rng.integers(0, 6, shots).astype(np.uint32)
    tilted = sampler(
        small_kit.text, draw_rate=np.where(np.arange(len(s.rate)) < s.leaks, 20 * s.rate, s.rate)
    )
    rows, events, _ = tilted.sample_events(counts, seed=5)
    seeds = s.shot_seeds(5, shots)
    assert rows.any() and np.array_equal(s.render(counts, events, seeds), rows)
    assert np.array_equal(s.render(counts, events, seeds, threads=3), rows)
    # A row depends on its own events and seed only, not on the order of the events or on the other
    # shots.
    lists = np.split(events, np.cumsum(counts)[:-1])
    order = rng.permutation(shots)
    mixed = [rng.permutation(lists[i]) for i in order]
    assert np.array_equal(s.render(counts[order], np.concatenate(mixed), seeds[order]), rows[order])
    # One more error changes a shot by its own column if no qubit is leaked, and never touches the
    # other random choices: with the same error added twice, everything is as before.
    error = int(np.argmax([s.law([e], [])[0].any() for e in range(s.leaks, len(s.rate))])) + s.leaks
    twice = [np.r_[events_of_shot, error, error] for events_of_shot in lists]
    assert np.array_equal(s.render(counts + 2, np.concatenate(twice), seeds), rows)
    once = s.render(
        counts + 1,
        np.concatenate([np.r_[events_of_shot, error] for events_of_shot in lists]),
        seeds,
    )
    without_leaks = np.array([(events_of_shot >= s.leaks).all() for events_of_shot in lists])
    assert np.array_equal(
        (once ^ rows)[without_leaks], np.repeat(s.law([error], [])[0], without_leaks.sum(), axis=0)
    )
    assert not np.array_equal(s.render(counts, events, seeds + 1), rows)


def test_secondary_choices_belong_to_places():
    """A leak elsewhere does not change what happens to the first qubit."""
    lines = (
        ["LEAKAGE(0.1) 0", "LEAKAGE(0.1) 1"]
        + ["LEVEL_TRANSITION[some] 0 1", "HERALD_LEAKAGE_EVENT 0 1"] * 4
        + ["M 0 1"]
    )
    text = "\n".join(lines + [f"DETECTOR rec[-{k}]" for k in range(1, 11)])
    s, shots = sampler(text), 500
    seeds = s.shot_seeds(1, shots)
    one = s.render(np.full(shots, 1), np.zeros(shots), seeds)
    both = s.render(np.full(shots, 2), np.tile([1, 0], shots), seeds)
    mine = np.uint64(0b1010101010)  # the detectors of qubit 0
    assert (
        np.array_equal(one & mine, both & mine) and len(np.unique(one)) > 5 and (both & ~mine).any()
    )


def test_loops():
    """Nested loops give the same shots, bit by bit, as the circuit that is written out."""
    rng, leaks = np.random.default_rng(14), 0
    for seed in range(30):
        # Joint measurements and heralded channels would be refused, because qubits can come back
        # leaked to the start of a loop.
        a, b, c = (
            re.sub(
                r"(?m)^(MPP|MXX|MYY|MZZ|HERALDED).*$", "M 0", random_circuit(rng, 3, 8, noisy=True)
            )
            for _ in range(3)
        )
        last = "DETECTOR rec[-1] rec[-6]"
        s, t = (
            sampler(f"{a}\nREPEAT 3 {{\n{b}\nREPEAT 2 {{\n{c}\n{last}\n}}\n}}"),
            sampler("\n".join([a, *[b, c, last, c, last] * 3])),
        )
        assert np.array_equal(s.rate, t.rate) and np.array_equal(s.group, t.group)
        assert all(
            np.array_equal(x, y) for x, y in zip(s.sample(500, seed=seed), t.sample(500, seed=seed))
        )
        leaks += s.leaks
    assert leaks > 100


def test_layout_and_origin():
    text = """REPEAT 2 {
            LEAKAGE(0.1) 3
        }
        DEPOLARIZE2(0.1) 1 2
        X_ERROR(0.6) 1
        M(0.01) 1
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(9) rec[-1]"""
    s = sampler(text)
    assert (s.layout.det_bytes, s.layout.obs_bytes, s.layout.words, s.leaks) == (1, 2, 1, 2)
    assert np.allclose(s.rate[:2], -math.log(0.9)) and np.allclose(
        s.rate[2:17], -math.log(1 - 16 / 15 * 0.1) / 16
    )
    origin = s.origin
    assert origin["line"].tolist() == [2, 2] + [4] * 15 + [5, 6]
    assert origin["qubit"][:3].tolist() == [[3, -1], [3, -1], [1, 2]] and origin["qubit"][
        -1
    ].tolist() == [-1, -1]
    assert (
        sorted(map(tuple, origin["pauli"][2:17].tolist()))
        == [(a, b) for a in range(4) for b in range(4)][1:]
    )
    # X_ERROR(0.6) is a flip in every shot, and one with probability 0.4 that undoes it.
    assert s.law([], [])[0].tolist() == [[1 | 1 << 17]] and s.law([17], [])[0].tolist() == [[0]]
    assert s.group[17] == 1 and math.isclose(s.rate[17], -math.log(0.6))


@pytest.mark.parametrize(
    "text, message",
    [
        ("H 0\nT 0", "line 2: T"),
        ("LEVEL_TRANSITION[other] 0", "line 1: no transition named 'other'"),
        ("LEAKAGE(0.1) 0\nMXX 0 1", "line 2: MXX acts on qubit 0, which may be leaked"),
        (
            "LEAKAGE(0.1) 0\nLEAKAGE_INTERACTION(0,0,0,0.1) 0 1 1 2\nMPP X2*X3",
            "line 3: MPP acts on qubit 2",
        ),
        ("LEAKAGE(0.1) 0\nHERALDED_ERASE(0.1) 0", "line 2: HERALDED_ERASE acts on qubit 0"),
        ("MX 0\nOBSERVABLE_INCLUDE(0) X0", "line 2: .*OBSERVABLE_INCLUDE"),
        ("M 0\nDETECTOR rec[-2]", "line 2"),
        ("REPEAT 200000 {\nM 0\n}", "too large"),
    ],
)
def test_unsupported_circuits(text, message):
    with pytest.raises(ValueError, match=message):
        sampler(text)


def test_unsupported_transitions():
    def matrix(**entries):
        m = np.zeros((5, 5))
        for place, value in entries.items():
            m[int(place[1]), int(place[2])] = value
        return m

    text = "LEAKAGE(0.1) 0\nLEVEL_TRANSITION[a] 0\nM 0"
    _engine.LeakageSampler(text, {"a": matrix(t02=0.4, t03=0.4, t12=0.6, t13=0.6, t32=0.0)})
    for wrong, message in [
        (matrix(t02=0.4, t03=0.3), "leaked levels differently"),
        (matrix(t01=0.1), "quantum state"),
        (matrix(t00=1.0), "quantum state"),
        (matrix(t42=0.1, t43=0.1), "loses"),
        (np.zeros((4, 4)), "5 x 5"),
        (matrix(t02=0.8, t03=0.8, t12=0.3, t13=0.3), "more than 1"),
        (matrix(t02=-0.1, t03=-0.1), "probability"),
        (matrix(t02=np.nan, t03=np.nan), "probability"),
    ]:
        with pytest.raises(ValueError, match=message):
            _engine.LeakageSampler(text, {"a": wrong})
    for name in ("CNOT", "h", "MR", "MPP"):  # Clifft would apply it after every such gate
        with pytest.raises(ValueError, match="name of an instruction"):
            _engine.LeakageSampler(text, {"a": np.zeros((5, 5)), name: np.zeros((5, 5))})


def test_unsupported_calls():
    s = sampler("X_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]")
    for call in [
        lambda: s.render([1], [1], [0]),
        lambda: s.render([1, 0], [0], [0]),
        lambda: s.render([2], [0], [0]),
        lambda: s.law([5], []),
        lambda: s.sample(10, seed=1, first=5),
        lambda: sampler("M 0", leaked_one=1.5),
        lambda: sampler("X_ERROR(0.1) 0", draw_rate=[0.0]),
        lambda: sampler("X_ERROR(0.1) 0", draw_rate=[1.0, 1.0]),
        lambda: sampler("X_ERROR(0.1) 0", draw_rate=[1e-300]).sample_events([4_000_000], seed=1),
        lambda: sampler("M 0").sample_events([1], seed=1),
    ]:
        with pytest.raises(ValueError):
            call()
    empty = sampler("")
    assert empty.sample(5, seed=1)[0].shape == (5, 0) and empty.sample_events([0, 0], seed=1)[
        0
    ].tolist() == [[0], [0]]
