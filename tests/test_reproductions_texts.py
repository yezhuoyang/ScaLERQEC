"""Papers whose rounds and noise are texts in LogicalQ have the same circuits as before, when they were written in Python.

Two circuits are the same here if they have the same errors: these flip the same detectors, with the same probabilities, and
each observable of one circuit is a product of observables and detectors of the other one. Then every decoder has the same
task, and the counts that were measured with the old circuit are right for the new one.
"""

import importlib
import itertools
import re
import sys
from pathlib import Path

import numpy as np
import pymatching
import pytest
import stim

from scalerqec import codes
from scalerqec.logicalq import Noise, Trial

from .test_logicalq.test_trial import stim_places
from .test_reproductions_programs_same import ALSO

FOLDER = Path(__file__).parents[1] / "reproductions"
if not FOLDER.exists():
    pytest.skip("the folder reproductions is not part of the package", allow_module_level=True)
sys.path.insert(0, str(FOLDER))

from compare import WRITTEN, call, written  # noqa: E402
from run import load, studies  # noqa: E402


def script(paper, old=False):
    name = f"s{re.sub('[^0-9a-z]', '_', paper)}"
    if old:
        return importlib.import_module(f".old_reproductions.{name}", __package__)
    return importlib.import_module(name)


def table(circuit, name=lambda d: d):
    """For every set of detectors that an error flips: the observables, and how likely this is.

    `name` gives a detector its number in the other circuit, or None if the other one has no such detector.
    """
    found = {}
    for error in circuit.detector_error_model().flattened():
        if error.type != "error":
            continue
        targets = error.targets_copy()
        detectors = (name(t.val) for t in targets if t.is_relative_detector_id())
        seen = tuple(sorted(d for d in detectors if d is not None))
        flips = sum(1 << t.val for t in targets if t.is_logical_observable_id())
        if seen or flips:
            some = found.setdefault(seen, {})
            p, q = some.get(flips, 0.0), error.args_copy()[0]
            some[flips] = p + q - 2 * p * q
    return found


def rank(rows):
    rows, found = list(rows), 0
    while rows:
        if row := rows.pop():
            low, found = row & -row, found + 1
            rows = [r ^ row if r & low else r for r in rows]
    return found


def same_errors(a, b, bits):
    """Whether both tables have the same errors, up to products of observables with each other and with detectors."""
    assert a and a.keys() == b.keys()
    one, two, both = [], [], []
    for detectors, some in a.items():
        x, y = (sorted(t.items(), key=lambda e: e[1]) for t in (some, b[detectors]))
        assert [p for _, p in x] == pytest.approx([p for _, p in y], rel=1e-9)
        if len({round(p, 12) for _, p in x}) < len(x):
            continue  # two of them have the same probability, so nobody knows which one is which
        seen = sum(1 << 2 * bits + d for d in detectors)
        for (f, _), (g, _) in zip(x, y):
            one.append(seen | f)
            two.append(seen | g)
            both.append(seen | f | g << bits)
    assert len(both) > 0.9 * sum(map(len, a.values()))
    assert rank(one) == rank(two) == rank(both)


def test_what_is_different_is_found():
    """The same circuit with another rate, another check and another operator."""

    def memory(p):
        return codes.surface_code(3).phenomenological(
            2, data=f"X_ERROR({p})", readout=0.03, basis="Z"
        )

    a = table(memory(0.01))
    same_errors(a, table(memory(0.01)), 1)
    others = [
        table(memory(0.02)),
        table(memory(0.01), lambda d: d or None),
        {k: {f ^ (len(k) > 1): p for f, p in some.items()} for k, some in a.items()},
    ]
    for other in others:
        with pytest.raises(AssertionError):
            same_errors(a, other, 1)
    # the product of the observable and of a detector is as good as the observable
    same_errors(a, {k: {f ^ (3 in k): p for f, p in some.items()} for k, some in a.items()}, 1)


# Which detector of the new circuit is which one of the old circuit. n is the number of checks.


def only_z(checks):
    """The old circuit has only the Z checks. They are the second half."""

    def name(d):
        number, check = divmod(d, checks)
        return number * checks // 2 + check - checks // 2 if check >= checks // 2 else None

    return name


def only_x(checks):
    """The old circuit has only the X checks. They are the first half."""
    return lambda d: d // checks * checks // 2 + d % checks if d % checks < checks // 2 else None


def z_first(checks, last):
    """The old circuit has the Z checks first. The new one has more detectors at the end."""

    def name(d):
        number, check = divmod(d, checks)
        return number * checks + (check + checks // 2) % checks if d < last else None

    return name


def blocks(size, order):
    """Groups of `size` detectors stand in another order."""
    return lambda d: order[d // size] * size + d % size


def turned(size, back=False):
    """The old circuit has the patch turned by 90°: its qubit (r, c) is the qubit (c, d − 1 − r) of the new one, or, if it is
    turned `back`, (d − 1 − c, r).
    """

    def supports(checks, move=lambda q: q):
        return [frozenset(move(int(q)) for q in np.flatnonzero(row)) for row in checks]

    def there(q):
        r, c = divmod(q, size)
        return (size - 1 - c) * size + r if back else c * size + size - 1 - r

    x, z = codes.surface_code(size).schedule
    old, new = supports([*z, *x], there), supports([*x, *z])
    order = [old.index(check) for check in new]
    return lambda d: d // len(order) * len(order) + order[d % len(order)]


def turned_memory(size, basis, rounds):
    """As above, but the data qubits are prepared and measured in the program. So there are only half as many detectors at the
    start and at the end: those of the basis, which has the other name in the new program.
    """
    turn, half = turned(size, back=True), (size**2 - 1) // 2
    before, last = half * (basis == "X"), half * (2 * rounds - 1)

    def name(d):
        if half <= d < last:
            number, check = divmod(d - half, 2 * half)
            return half + 2 * half * number + (turn(check) + half) % (2 * half)
        start = last if d >= last else 0
        return start + turn(d - start + before) - before

    return name


def by_check(x, z, rounds, ancillas):
    """The old circuit has all detectors of the first check, then those of the second one, and so on. A Z check begins with
    the first and the last one. x and z are the numbers of checks.
    """
    old = [
        (check, *what)
        for check in range(x + z)
        for what in [("first",), ("last",)] * (check >= x)
        + [("pair", i) for i in range(1, ancillas * rounds)]
    ]
    # the pairs inside a round come before those between two rounds
    pairs = sorted(range(1, ancillas * rounds), key=lambda i: (ancillas == 2 and i % 2 == 0, i))
    new = [
        *((check, "first") for check in range(x, x + z)),
        *((check, "pair", i) for i in pairs for check in range(x + z)),
        *((check, "last") for check in range(x, x + z)),
    ]
    number = {what: i for i, what in enumerate(old)}
    return lambda d: number[new[d]]


def of_stim(basis, detectors="XZ"):
    """The old circuit is one of Stim. Its detectors have coordinates."""

    def name(old):
        new = {i: n for n, i in stim_places(old, basis, detectors).items()}
        return new.get

    return name


def by_face(d, rounds, basis="Z", kinds="XZ"):
    """The old circuit has the faces row by row, and its memory is always that of the state 0. For the basis X, its X and Z
    checks are exchanged. The new one has first all faces of the color 0, then those of the color 1 and of the color 2.
    """
    rows = [(a, b, c) for a in range(d // 2) for b in range(3) for c in range(d // 2 - a)]
    order = sorted(range(len(rows)), key=lambda i: (rows[i][1], rows[i][0], rows[i][2]))

    def name(old):
        place = {tuple(map(int, at)): i for i, at in old.get_detector_coordinates().items()}
        new = [
            place.get((face, time, int(kind == basis)))
            for time in range(rounds + 1)
            for kind in (kinds if 0 < time < rounds else basis)
            for face in order
        ]
        return new.__getitem__

    return name


def by_hexagon(d):
    """The old circuit has the X check of a hexagon next to its Z check."""
    colors = [(s % 2 + 2 * j) % 3 for s in range(2 * d // 3) for j in range(d // 2)]
    left_out = {"X": 0, "Z": 2}
    old = [(kind, i) for i, c in enumerate(colors) for kind in "XZ" if c != left_out[kind]]
    order = [old.index(check) for check in sorted(old)]
    return lambda i: i // len(order) * len(order) + order[i % len(order)]


def by_support(d):
    """If (d − 1)/2 is even, the new code is the mirror image of the old one: each row of qubits is read from the right to the
    left. The checks stand in another order.
    """
    of = script("1108.5738", old=True).square_octagon_code(d).hz
    new, half = script("1108.5738").matrices(d)[0], d // 2
    lengths = [2 * (r // 2 + 1) for r in range(d - 1)] + [d]
    ends = np.cumsum([0, *lengths])
    turned = [q for i, j in itertools.pairwise(ends) for q in range(i, j)[:: 1 if half % 2 else -1]]
    order = [np.flatnonzero((of == row[turned]).all(axis=1)).item() for row in new]
    return lambda c: lambda i: i // len(order) * len(order) + order[i % len(order)]


CASES = [
    ("2105.13082", 0, dict(L=4, p=0.1), "perfect_syndromes", lambda c: only_z(32)),
    ("2105.13082", 0, dict(L=5, p=0.1), "perfect_syndromes", lambda c: only_z(50)),
    ("2105.13082", 1, dict(L=4, p=0.03), "noisy_syndromes", lambda c: only_z(32)),
    ("2105.13082", 1, dict(L=5, p=0.03), "noisy_syndromes", lambda c: only_z(50)),
    ("quant-ph/0207088", 0, dict(L=4, p=0.1), "perfect_syndromes", lambda c: only_z(32)),
    ("quant-ph/0207088", 1, dict(L=5, p=0.1), "perfect_syndromes", lambda c: only_z(50)),
    *(
        (
            "2308.07915",
            0,
            dict(code=name, cycles=2, p=0.003),
            "memory",
            lambda c, n=n: z_first(n, 3 * n),
        )
        for name, n in (
            ("[[72,12,6]]", 72),
            ("[[90,8,10]]", 90),
            ("[[108,8,10]]", 108),
            ("[[144,12,12]]", 144),
        )
    ),
    ("2403.03272", 0, dict(d=3, p=0.06), "bell_pair", lambda c: blocks(4, [2, 0, 3, 1])),
    ("2403.03272", 0, dict(d=5, p=0.06), "bell_pair", lambda c: blocks(12, [2, 0, 3, 1])),
    ("2204.13834", 0, dict(d=3, rounds=2, p=0.005), "memory", lambda c: int),
    ("2204.13834", 0, dict(d=5, rounds=5, p=0.005), "memory", lambda c: int),
    *(
        (
            "2204.13834",
            1,
            dict(experiment=name, d=d, rounds=5, pm=pm, pd=0.005),
            "build",
            lambda c: int,
        )
        for name, d, pm in (("memory", 5, 0.02), ("stability", 4, 0.005), ("stability", 4, 0.02))
    ),
    *(
        (
            "2407.13826",
            1,
            dict(experiment=name, ancillas=ancillas, d=d, p=0.002),
            "superconducting",
            lambda c, of=(x, z, d, ancillas): by_check(*of),
        )
        for name, d, x, z in (("memory", 5, 12, 12), ("stability", 4, 12, 5))
        for ancillas in (1, 2)
    ),
    (
        "2407.13826",
        0,
        dict(experiment="stability", ancillas=2, d=4, p=0.002, bias=10),
        "biased",
        lambda c: by_check(12, 5, 4, 2),
    ),
    *(
        ("2307.10147", 0, dict(basis=basis, h=h, w=w, p=0.001), "default", lambda c: int)
        for basis, h, w in (("X", 3, 5), ("Z", 5, 3), ("Z", 7, 7))
    ),
    *(
        ("2604.21472", 0, dict(basis=basis, d=d, p=0.002), "memory", lambda c: int)
        for basis in "XZ"
        for d in (3, 5)
    ),
    *(
        ("2503.10988", 0, dict(code=code, rounds=3, p=0.002), "bicycle_memory", lambda c: int)
        for code in ("[[72,12,6]]", "[[90,8,10]]", "[[108,8,10]]", "[[144,12,12]]")
    ),
    *(
        ("2403.18901", 2, dict(code=code, p=0.02), "data_noise", lambda c: int)
        for code in (72, 90, 288)
    ),
    *(
        ("2510.06159", 0, dict(m=m, cycles=2, p=0.003), "self_dual_code", lambda c: int)
        for m in (7, 11)
    ),
    *(
        ("2404.07482", 0, dict(d=d, p=0.08), "bit_flips", by_face(d, 2, kinds="Z"))
        for d in (3, 5, 9)
    ),
    *(
        ("2404.07482", 2, dict(d=d, T=T, p=0.002, kind=kind), "circuit", by_face(d, T, kind))
        for kind in "XZ"
        for d, T in ((3, 1), (3, 4), (5, 3), (7, 2))
    ),
    *(
        ("2406.19151", 0, dict(code=code, p=0.06), "one_layer", lambda c: int)
        for code in (
            "[[72,12,6]]",
            "[[112,8,5]] w4",
            "[[30,4,5]] w5",
            "[[48,6,6]] w6",
            "[[30,4,5]] w7",
        )
    ),
    *(
        ("2005.07016", 0, dict(code=code, p=0.06), "x_errors", lambda c: int)
        for code in (9, "[[400,16,6]]", "g=1", "g=2")
    ),
    ("2005.07016", 4, dict(code="[[400,16,6]]", p=0.06), "x_errors_and_flag", lambda c: int),
    ("2308.08648", 0, dict(code="[[625,25,6]]", cycles=2, p=0.004), "memory", lambda c: int),
    *(
        ("1904.02703", 0, dict(code=code, p=0.06), "depolarized", lambda c: int)
        for code in ("A2 [[126,28,8]]", "A5 [[180,10]]", "B1 [[882,24]]", "B2 [[882,48,16]]")
    ),
    *(("1108.5738", 0, dict(d=d, p=0.05), "perfect_syndrome", by_support(d)) for d in (3, 5, 7)),
    *(("1108.5738", 2, dict(d=d, p=0.03), "noisy_syndromes", by_support(d)) for d in (3, 5, 7)),
    *(
        (
            "2312.08813",
            0,
            dict(d=d, basis=b),
            "surface",
            lambda c, d=d, b=b: turned_memory(d, b, 4 * d),
        )
        for d in (3, 5)
        for b in "XZ"
    ),
    *(
        ("2312.08813", 2, dict(code=code, d=d), "noisy_checks", lambda c: int)
        for code in ("surface", "repetition")
        for d in (3, 5)
    ),
    ("2312.08813", 3, dict(d=6), "thinned_color_code", lambda c: by_hexagon(6)),
    ("2303.15933", ("memory", "noise"), dict(d=5, p=0.007), "memory", of_stim("X")),
    ("2502.07150", 0, dict(d=3, copies=9, p=0.005), "surface_code", of_stim("Z")),
    ("2406.18655", 2, dict(d=5, p=0.005), "surface_memory", of_stim("Z")),
    ("2406.18655", 3, dict(d=3, p=0.005), "surface_memory", of_stim("Z")),
    *(
        ("2511.15177", 0, dict(code=code, d=d, p=0.01), "bit_flips", lambda c, n=n: only_x(n))
        for code, d, n in (("RT", 4, 16), ("RT", 6, 36), ("UT", 4, 32))
    ),
    ("2511.15177", 2, dict(code="RS", d=6, p=0.002), "circuit_noise", of_stim("X", "X")),
    ("2511.15177", 2, dict(code="BB", d=6, p=0.002), "circuit_noise", lambda c: int),
    *(("2203.04948", 0, dict(d=d, p=0.007), "memory", lambda c, d=d: turned(d)) for d in (3, 5)),
]


@pytest.mark.parametrize("paper, number, labels, old, name", CASES)
def test_the_texts_give_the_old_circuit(paper, number, labels, old, name):
    """`number` is that of an item, or the names of two functions of a script: of the experiment and of its noise."""
    made, noise = (call(of, **labels) for of in functions(paper, number))
    assert isinstance(made, Trial) and isinstance(noise, Noise)
    old, new = call(getattr(script(paper, old=True), old), **labels), made.circuit(noise)
    same_errors(table(old), table(new, name(old)), max(old.num_observables, new.num_observables))


@pytest.mark.parametrize("paper, number", [("2403.18901", 0), ("2406.18655", 0)])
@pytest.mark.parametrize("code, rounds", [(72, 2), (90, 3), (108, 2), (144, 2)])
def test_the_idle_noise_of_the_last_round(paper, number, code, rounds):
    """The old circuit is that of the authors. In the last step of gates of the last round the second half of the data
    qubits is idle, and has no noise there. With it, the errors are the same.
    """
    p = 0.004
    made, noise = (call(of, code=code, rounds=rounds, p=p) for of in functions(paper, number))
    old = script("2406.18655", old=True).bicycle_memory(code, rounds, p)
    new, bits = made.circuit(noise), old.num_observables
    with pytest.raises(AssertionError):
        same_errors(table(old), table(new), bits)
    last = max(i for i, op in enumerate(old) if op.name == "DEPOLARIZE2")
    old.insert(last + 1, stim.CircuitInstruction("DEPOLARIZE1", range(code // 2, code), [p]))
    same_errors(table(old), table(new), bits)


def functions(paper, number):
    if isinstance(number, tuple):
        return [getattr(script(paper), name) for name in number]
    item = script(paper).study.items[number]
    return [item.build, item.noise]


def test_how_every_paper_is_written():
    """Whoever says that an item is a program has to compare it with the old circuit above."""
    pytest.importorskip("ldpc")
    found = {
        (paper, item.name, item.build or item.of): written(study, item)
        for paper in studies()
        for study in [load(paper)]
        for item in study.items
    }
    assert {*found.values()} == {*WRITTEN}
    compared = {functions(paper, number)[0] for paper, number, *_ in CASES}
    compared.add(functions("2403.03272", 1)[0])
    compared.add(functions("2406.18655", 0)[0])  # see the test of the idle noise
    for paper, name in ALSO:
        compared.add(next(item.build or item.of for item in load(paper).items if item.name == name))
    assert {of for (_, _, of), how in found.items() if how == "program"} == compared


@pytest.mark.parametrize("patches, yokes", [(1, 0), (3, 1), (3, 2)])
def test_yoked_patches(patches, yokes):
    """In the old circuit, the checks of a round stand in the opposite order."""
    d, rounds, checks = 3, 2, 8
    old, new = (script("2312.04522", old).yoked(patches, yokes, d, rounds) for old in (True, False))
    assert old.num_detectors == new.num_detectors

    def name(d):
        number, check = divmod(d, checks)
        return d if number == patches * (rounds + 1) else number * checks + checks - 1 - check

    same_errors(table(old), table(new, name), old.num_observables)


@pytest.mark.parametrize("kind", "XZ")
def test_the_two_matchings_of_a_color_code_2404_07482(kind):
    """The decoder finds the color and the type of a check from the number and the time of its detector. The one for the old
    circuit read them from its coordinates.
    """
    d, T, old, new = 5, 3, script("2404.07482", old=True), script("2404.07482")
    a, b = old.circuit(d, T, 0.005, kind), new.memory(d, T, kind).circuit(new.noise(0.005))
    shots, truth = b.compile_detector_sampler(seed=1).sample(5000, separate_observables=True)
    name, theirs = by_face(d, T, kind)(a), np.zeros((5000, a.num_detectors), bool)
    theirs[:, [name(i) for i in range(b.num_detectors)]] = shots
    ours = new.decoder(d, kind)(b.detector_error_model()).decode_batch(shots)[:, 0]
    theirs = old.decoder(d)(a.detector_error_model()).decode_batch(theirs)[:, 0]
    assert (ours != theirs).mean() < 0.002  # two corrections may have the same weight
    assert 0 < (ours != truth[:, 0]).mean() < 0.2


def test_products_of_the_checks_of_two_blocks_2403_03272():
    """The old circuit had these products as detectors. Now they are the task of the decoder, and it gives the same answers."""
    d, q = 5, 12
    item = script("2403.03272").study.items[1]
    new = item.circuit(dict(d=d, p=0.06))
    shots, truth = new.compile_detector_sampler(seed=1).sample(2000, separate_observables=True)
    x_a, z_a, x_b, z_b = (shots[:, i : i + q] for i in range(0, 4 * q, q))
    old = script("2403.03272", old=True).bell_pair_together(d, 0.06)
    matching = pymatching.Matching(old.detector_error_model(decompose_errors=True))
    theirs = matching.decode_batch(np.hstack([z_a, z_a ^ z_b, x_a ^ x_b, x_b]))
    ours = item.decoder(new.detector_error_model()).decode_batch(shots)
    assert (ours == theirs[:, ::-1]).all() and 0 < (ours != truth).any(axis=1).mean() < 0.2
