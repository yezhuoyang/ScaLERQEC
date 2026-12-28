"""Classes of half logical operators: the generator against complete enumeration, and the Lean
command ``cluster_halves``.

On small graphs everything is enumerated: the smallest logical operators and their halves, and the
exact logical error rates of the best decoder, of the worst decoder that explains each syndrome with
the fewest symptoms, and of the worst one that also breaks ties by majority. The limits of the
generator must hold for them. Lean accepts the certificates of the generator and rejects spoiled
ones, unless what it proves is true all the same.
"""

import itertools
import math
import re
from collections import defaultdict
from fractions import Fraction

import numpy as np
import pytest
import stim

from scalerqec.certify import certify, classes, cluster, codes, lean, symptoms

from .test_cluster import all_sets, random_circuit

KINDS = [
    dict(detectors=7, edges=13, observables=2, most=7),
    dict(detectors=6, edges=12, observables=1, most=3),
    dict(detectors=5, edges=12, observables=1, most=2),
    dict(detectors=8, edges=14, observables=1, most=3),
]


def sample(seed):
    """A random circuit whose faults all have different symptoms, with its graph."""
    circuit = random_circuit(seed, **KINDS[seed % len(KINDS)])
    graph = cluster.cluster_graph(circuit)
    return (circuit, graph) if len(graph.edges) == KINDS[seed % len(KINDS)]["edges"] else None


def two_windows(p=0.01):
    """Two copies of a code with two symptoms: both flip the detector of their copy, and one flips
    the observable.
    """
    lines = ["R 0 1 2", f"E({p}) X0 X2", f"E({p}) X0", f"E({p}) X1 X2", f"E({p}) X1", "M 0 1 2"]
    lines += ["DETECTOR rec[-3]", "DETECTOR rec[-2]", "OBSERVABLE_INCLUDE(0) rec[-1]"]
    return stim.Circuit("\n".join(lines))


def theta(paths, length, copies=1, p=0.01):
    """Several paths of the same length between two detectors, each through detectors of its own.
    The first symptom of the first path flips the observable. Two paths form a cycle, and those with
    the first path are the logical operators; so the halves with the two ends as syndrome form one
    group with the first path and one with all the others. With ``copies``, there are so many
    separate graphs of this kind, which share the observable.
    """
    inner = paths * (length - 1)
    detectors = copies * (2 + inner)
    lines = ["R " + " ".join(map(str, range(detectors + 1)))]
    for c in range(copies):
        u = c * (2 + inner)
        v = u + 1
        for k in range(paths):
            nodes = [u, *(v + 1 + k * (length - 1) + i for i in range(length - 1)), v]
            for i in range(length):
                flip = f" X{detectors}" if k == 0 and i == 0 else ""
                lines.append(f"E({p}) X{nodes[i]} X{nodes[i + 1]}{flip}")
    lines.append("M " + " ".join(map(str, range(detectors + 1))))
    lines += [f"DETECTOR rec[{c - detectors - 1}]" for c in range(detectors)]
    lines.append("OBSERVABLE_INCLUDE(0) rec[-1]")
    return stim.Circuit("\n".join(lines))


THETAS = [(3, 2, 1), (4, 2, 1), (3, 3, 1), (3, 2, 2), (5, 2, 1), (4, 3, 1)]


def enumerate_all(graph):
    """By complete enumeration: the distance, the smallest logical operators as masks, and the exact
    logical error rates of the best decoder, of the worst one that takes the fewest symptoms, and of
    the worst one that also breaks ties by majority. Each symptom occurs independently with its
    price.
    """
    flips, size = all_sets(graph)
    n, m = len(graph.edges), graph.detectors
    chance = np.ones(1)
    for price in graph.prices:
        chance = np.concatenate([chance * (1 - float(price)), chance * float(price)])
    syndrome, logical = flips % (1 << m), flips >> m
    shape = (1 << m, 1 << graph.observables)
    total, count = np.zeros(shape), np.zeros(shape, dtype=np.int64)
    np.add.at(total, (syndrome, logical), chance)
    fewest = np.full(1 << m, n + 1)
    np.minimum.at(fewest, syndrome, size)
    best = size == fewest[syndrome]
    np.add.at(count, (syndrome[best], logical[best]), 1)
    seen = count.any(axis=1)
    rates = {
        "best": 1 - total.max(axis=1).sum(),
        "fewest": 1 - np.where(count > 0, total, 2)[seen].min(axis=1).sum(),
        "majority": 1
        - np.where(count == count.max(axis=1, keepdims=True), total, 2)[seen].min(axis=1).sum(),
    }
    operators = np.flatnonzero((syndrome == 0) & (logical != 0))
    if not len(operators):
        return None, [], rates
    d = int(size[operators].min())
    return d, [int(z) for z in operators[size[operators] == d]], rates


def enumerated_numbers(graph, d, smallest):
    """The four numbers of the classes of the halves of the smallest logical operators."""
    flips, _ = all_sets(graph)
    m = graph.detectors
    halves = set()
    for z in smallest:
        bits = [i for i in range(len(graph.edges)) if z >> i & 1]
        halves |= {sum(1 << i for i in a) for a in itertools.combinations(bits, d // 2)}
    groups = defaultdict(lambda: defaultdict(int))
    for a in halves:
        groups[int(flips[a]) % (1 << m)][int(flips[a]) >> m] += 1
    sizes = [list(g.values()) for g in groups.values()]
    every = sum(sum(c) - max(c) for c in sizes)
    cheapest = sum(sum(c) - min(c) for c in sizes)
    pairs = sum(sum(c) ** 2 - sum(x * x for x in c) for c in sizes)
    return every, cheapest, pairs, sum(map(sum, sizes))


def limits_of(graph, symmetric=True):
    moves = cluster.symmetries(graph) if symmetric else cluster.no_symmetries(graph)
    return classes.limits(graph, moves, cluster.search(graph, moves, 2), 10**6)


@pytest.mark.parametrize("seed", range(48))
def test_generator_against_enumeration(seed):
    found = sample(seed)
    if found is None:
        pytest.skip("two faults have the same symptom")
    _, graph = found
    d, smallest, rates = enumerate_all(graph)
    if d is None:
        pytest.skip("no logical operator")
    forest, limits = limits_of(graph, seed % 2 == 0)
    assert forest.distance == d and forest.count(d) == len(smallest)
    tie = Fraction(limits.tie[1], limits.tie[2])
    assert rates["fewest"] <= float(tie) * (1 + 1e-9)
    if d % 2:
        assert limits.classes is None and limits.notes
        return
    C = limits.classes
    assert (C.every, C.cheapest, C.pairs, C.count) == enumerated_numbers(graph, d, smallest)
    assert C.pairs == len(smallest) * math.comb(d, d // 2)
    assert all(
        a == tuple(sorted(a)) and len(set(a)) == d // 2
        for groups in C.classes
        for g in groups
        for a in g
    )
    assert Fraction(*limits.low) <= classes.floor(C, limits.p)
    assert float(Fraction(*limits.low)) <= rates["best"] * (1 + 1e-9)
    assert rates["fewest"] <= float(Fraction(*limits.high.fewest)) * (1 + 1e-9)
    assert rates["majority"] <= float(Fraction(*limits.high.majority)) * (1 + 1e-9)
    assert rates["best"] <= rates["majority"] * (1 + 1e-9) <= rates["fewest"] * (1 + 1e-9) ** 2


@pytest.mark.parametrize("shape", THETAS)
def test_thetas_against_enumeration(shape):
    paths, length, copies = shape
    graph = cluster.cluster_graph(theta(*shape))
    d, smallest, rates = enumerate_all(graph)
    assert d == 2 * length and len(smallest) == copies * (paths - 1)
    for symmetric in (True, False):
        forest, limits = limits_of(graph, symmetric)
        C = limits.classes
        assert forest.distance == d and C.count_windows == copies and C.size == paths * length
        assert (C.every, C.cheapest, C.pairs, C.count) == enumerated_numbers(graph, d, smallest)
        assert C.every < C.cheapest and C.pairs == len(smallest) * math.comb(d, length)
        assert float(Fraction(*limits.low)) <= rates["best"] * (1 + 1e-9)
        assert rates["majority"] <= float(Fraction(*limits.high.majority)) * (1 + 1e-9)
        assert rates["fewest"] <= float(Fraction(*limits.high.fewest)) * (1 + 1e-9)
        assert rates["fewest"] <= float(Fraction(limits.tie[1], limits.tie[2])) * (1 + 1e-9)
        assert rates["majority"] < rates["fewest"]
    table = classes.majority_decoder(graph)
    # the two ends: most of the paths do not flip the observable
    assert table[3] == 0 and table[0] == 0


def test_some_samples_have_classes():
    kept = [s for s in range(48) if sample(s) and (enumerate_all(sample(s)[1])[0] or 1) % 2 == 0]
    assert len(kept) >= 8


def test_two_windows():
    graph = cluster.cluster_graph(two_windows())
    _, limits = limits_of(graph)
    C = limits.classes
    assert (C.count_windows, C.size, C.h) == (2, 2, 1)
    assert (C.every, C.cheapest, C.pairs, C.count) == (2, 2, 4, 4)
    p = Fraction(1, 100)
    one = p * (1 - p)
    assert classes.floor(C, p) == 2 * one - (4 * one) ** 2 / 2
    _, _, rates = enumerate_all(graph)
    assert (
        float(classes.floor(C, p))
        <= rates["best"]
        <= rates["fewest"]
        <= float(Fraction(*limits.high.fewest))
    )


def test_windows_of_noisy_rounds():
    """With noisy rounds the smallest logical operators lie in one round, and a window has the
    errors on the data in it.
    """
    circuit = codes.phenomenological(
        *codes.bicycle("bb72"), 2, 0.001, 0.002, place=codes.places("bb72")
    )
    graph = cluster.cluster_graph(circuit)
    moves = cluster.symmetries(graph)
    forest = cluster.search(graph, moves, 6)
    operators = [z for z in cluster.logical_operators(graph, moves, forest, 6) if len(z) == 6]
    labels, count = classes.windows_of(graph, operators)
    assert count == 3 and [labels.count(t) for t in range(4)] == [72, 72, 72, 72]
    assert {graph.prices[i] for i in range(len(labels)) if labels[i] < 3} == {Fraction(1, 1000)}
    C = classes.classes_of(graph, operators, labels, count)
    assert (C.every, C.cheapest, C.pairs, C.count) == (3 * 744, 3 * 744, 3 * 1680, 3 * 1392)


def test_majority_decoder():
    """It answers with observables of a smallest explanation, those that most of them flip, and the
    bound holds for it.
    """
    for seed in (s for s in range(48) if sample(s)):
        graph = sample(seed)[1]
        _, _, rates = enumerate_all(graph)
        table = classes.majority_decoder(graph)
        flips, _ = all_sets(graph)
        m = graph.detectors
        chance = np.ones(1)
        for price in graph.prices:
            chance = np.concatenate([chance * (1 - float(price)), chance * float(price)])
        answer = np.array([table[int(s)] for s in flips % (1 << m)])
        rate = chance[answer != flips >> m].sum()
        assert rates["best"] * (1 - 1e-9) <= rate <= rates["majority"] * (1 + 1e-9)


def test_answers_of_decoders():
    """The decoder that takes the fewest symptoms is wrong on some group of each class, and never
    outside of the list.
    """
    from scalerqec.certify import lightest
    from scalerqec.certify.model import plain_model

    circuit = codes.capacity(*codes.bicycle("bb72"), 0.001, place=codes.places("bb72"))
    graph = cluster.cluster_graph(circuit)
    _, limits = limits_of(graph)
    C = limits.classes
    guard = lightest.guarded("lightest", lightest.Hypergraph.from_model(plain_model(circuit)))
    found = classes.answered(C, guard)
    assert found.classes == len(C.classes) and found.outside == 0
    assert C.every <= found.wrong <= C.cheapest
    nothing = classes.answered(C, lambda x: np.zeros((len(x), graph.observables), dtype=np.uint8))
    assert nothing.outside > 0 and nothing.wrong > C.cheapest


def test_ties_bound():
    counts = [0, 0, 3, 5, 7, 11, 13]
    q, T = Fraction(1, 100), Fraction(1, 5)
    usual = cluster.union_bound(lambda w: counts[w], q, T, 6)
    tied = classes.ties_bound(lambda w: counts[w], q, T, 6)
    saved = sum(counts[w] * Fraction(math.comb(w, w // 2), 2) * q ** (w // 2) for w in (2, 4, 6))
    extra = sum(counts[w] * math.comb(w, w // 2 + 1) * q ** (w // 2 + 1) for w in (2, 4, 6))
    assert tied == usual - saved + extra


# --------------------------------------------------------------------------------------------------
# Lean
# --------------------------------------------------------------------------------------------------

ATTEMPT = """import LerProof.LoadHalves
open Lean Elab Command

/-- Load a certificate and its classes.  Say what was proved, or why it was rejected.  Nothing is kept. -/
elab "attempt " circuit:str cert:str file:str : command => do
  let before ← get
  let answer ← try
      elabCommand (← `(cluster_certificate $(mkIdent `c) $circuit $cert))
      elabCommand (← `(cluster_halves $(mkIdent `c) $cert $file))
      if let some e := (← get).messages.toList.find? (·.severity == .error) then throwError e.data
      let mut axioms : Array Name := #[]
      for n in [`c.checked, `c.floor, `c.classes, `c.majority, `c.ties, `c.interval, `c.intervalMajority] do
        if (← getEnv).contains n then axioms := axioms ++ (← collectAxioms n)
      unless axioms.all [``propext, ``Classical.choice, ``Quot.sound].contains do throwError "{axioms}"
      let some last := (← get).messages.toList.getLast? | throwError "no message"
      pure s!"accepted {← last.data.toString}"
    catch e => pure s!"rejected {← e.toMessageData.toString}"
  set before
  logInfo answer
"""


def attempts(folder, cases):
    """What Lean says about each case: a circuit, the certificate of its graph, and the file of the
    classes.
    """
    lines = [ATTEMPT]
    for i, (circuit, certificate, halves) in enumerate(cases):
        (folder / f"{i}.stim").write_text(str(circuit) + "\n", encoding="utf8")
        (folder / f"{i}.cert").write_text(certificate, encoding="utf8")
        (folder / f"{i}.txt").write_text(halves, encoding="utf8")
        lines.append(f'attempt "{i}.stim" "{i}.cert" "{i}.txt"')
    (folder / "Attempts.lean").write_text("\n".join(lines) + "\n", encoding="utf8")
    said = lean.compile_file(folder, "Attempts", memory=3000).messages
    assert len(said) == len(cases)
    return said


def proved(message):
    """The numbers in the message of an accepted certificate: the floor, the two bounds from the
    classes, and the bound with ties, where they were proved.
    """
    patterns = {
        "floor": r"logical error rate at least (\d+)/(\d+) for every decoder",
        "fewest": r"at most (\d+)/(\d+) with the fewest symptoms, at most",
        "majority": r"at most (\d+)/(\d+) with ties by majority",
        "ties": r"at most (\d+)/(\d+) with the fewest symptoms if a tie counts once",
    }
    found = {name: re.search(pattern, message) for name, pattern in patterns.items()}
    return {name: Fraction(int(x[1]), int(x[2])) for name, x in found.items() if x}


class Case:
    """A circuit with the certificate of its graph and the lines of the file of its classes, so that
    they can be changed.
    """

    def __init__(self, circuit, symmetric=True):
        self.circuit = circuit
        self.graph = cluster.cluster_graph(circuit)
        moves = cluster.symmetries(self.graph) if symmetric else cluster.no_symmetries(self.graph)
        forest, self.limits = classes.limits(
            self.graph, moves, cluster.search(self.graph, moves, 2), 10**6
        )
        self.certificate = cluster.certificate_text(
            self.graph, moves, forest, cluster.bounds(self.graph, forest)
        )
        text = self.limits.text() if self.limits.classes else ""
        self.lines = [[int(x, 16) for x in line.split()] for line in text.split("\n")[:-1]]

    def text(self, lines=None):
        return (
            "\n".join(
                " ".join(f"{x:x}" for x in line)
                for line in (self.lines if lines is None else lines)
            )
            + "\n"
        )

    def copy(self):
        return [line.copy() for line in self.lines]

    def true(self, said):
        """Whether what Lean says it has proved is true, by complete enumeration."""
        _, _, rates = enumerate_all(self.graph)
        ends = proved(said)
        return (
            float(ends.get("floor", 0)) <= rates["best"] * (1 + 1e-9)
            and all(
                rates["fewest"] <= float(ends[name]) * (1 + 1e-9)
                for name in ("fewest", "ties")
                if name in ends
            )
            and (
                "majority" not in ends or rates["majority"] <= float(ends["majority"]) * (1 + 1e-9)
            )
        )


def cases_with_classes(most=6):
    """Graphs of several paths, the one with two windows, and random circuits whose smallest logical
    operators have an even number of symptoms.
    """
    out = [
        Case(theta(3, 2)),
        Case(theta(3, 3), False),
        Case(theta(3, 2, 2)),
        Case(two_windows()),
        Case(theta(4, 2), False),
    ]
    for seed in range(48):
        found = sample(seed)
        if found and len(out) < most:
            case = Case(found[0], seed % 2 == 0)
            if case.limits.classes and case.limits.high:
                out.append(case)
    return out[:most]


def test_lean_accepts_the_generator(library, tmp_path):
    cases = cases_with_classes()
    said = attempts(tmp_path, [(c.circuit, c.certificate, c.text()) for c in cases])
    for case, message in zip(cases, said):
        assert message.startswith("accepted "), message
        ends, limits = proved(message), case.limits
        assert ends["floor"] == Fraction(*limits.low)
        assert ends["fewest"] == Fraction(*limits.high.fewest) and ends["majority"] == Fraction(
            *limits.high.majority
        )
        assert ends["ties"] == Fraction(limits.tie[1], limits.tie[2])
        assert case.true(message)


def test_lean_joins_parts(library, tmp_path):
    """Classes that are checked in three files give the same theorems as in one file; if a part is
    missing, they do not.
    """
    case = Case(theta(4, 3))
    assert len(case.lines) >= 4 + 6
    for name, text in (
        ("0.stim", str(case.circuit) + "\n"),
        ("0.cert", case.certificate),
        ("0.txt", case.text()),
    ):
        (tmp_path / name).write_text(text, encoding="utf8")
    files = '"0.cert" "0.txt"'
    begin = 'import LerProof.LoadHalves\ncluster_certificate c "0.stim" "0.cert"\n'
    last = f"cluster_halves c {files}\n#print axioms c.interval\n#print axioms c.intervalMajority\n#print axioms c.ties\n"
    sources = {"One": begin + last, "Base": begin + f"cluster_halves_begin c {files}\n"}
    for k in range(3):
        sources[f"Part{k}"] = f"import Base\ncluster_halves_part c {files} {k} 3\n"
    sources["Whole"] = "import Part0\nimport Part1\nimport Part2\n" + last
    sources["Gap"] = "import Part0\nimport Part2\n" + last
    said = {}
    for name, text in sources.items():
        (tmp_path / f"{name}.lean").write_text(text, encoding="utf8")
        if name != "Gap":
            said[name] = lean.compile_file(tmp_path, name, memory=3000).messages
    sizes = [int(re.search(r"(\d+) classes", said[f"Part{k}"][-1])[1]) for k in range(3)]
    assert sum(sizes) == len(case.lines) - 4 and min(sizes) > 0
    one, whole = proved(said["One"][1]), proved(said["Whole"][0])
    assert one == whole and set(one) == {"floor", "fewest", "majority", "ties"}
    for name in ("c.interval", "c.intervalMajority", "c.ties"):
        assert lean.axioms_of(said["Whole"], name) <= {"propext", "Classical.choice", "Quot.sound"}
    with pytest.raises(lean.LeanError):
        lean.compile_file(tmp_path, "Gap", memory=3000)


def test_route_reports_both_ends(library, tmp_path, monkeypatch):
    """``certify`` with ``classes=True`` reports the floor and the intervals, also if the classes
    are checked in parts.
    """
    circuit = theta(4, 3)
    _, _, rates = enumerate_all(cluster.cluster_graph(circuit))
    options = dict(route="cluster", classes=True, shots=0, factors=())
    one = certify(circuit, "lightest", directory=tmp_path / "one", **options)
    monkeypatch.setattr(symptoms, "PARTS", 5)
    parts = certify(circuit, "lightest", directory=tmp_path / "parts", **options)
    assert (tmp_path / "parts" / "Part1.lean").exists() and not (
        tmp_path / "one" / "Part0.lean"
    ).exists()
    assert [(c.theorem, c.lower, c.upper) for c in one.claims] == [
        (c.theorem, c.lower, c.upper) for c in parts.claims
    ]
    claims = {c.theorem: c for c in parts.claims}
    assert set(parts.axioms) <= {"propext", "Classical.choice", "Quot.sound"}
    assert 0 < claims["every_decoder"].lower <= rates["best"] * (1 + 1e-9)
    assert (
        claims["fewest_interval"].lower
        == claims["majority_interval"].lower
        == claims["every_decoder"].lower
    )
    for name in ("fewest_interval", "fewest_ties", "fewest_bound"):
        assert rates["fewest"] <= float(claims[name].upper) * (1 + 1e-9)
    assert rates["majority"] <= float(claims["majority_interval"].upper) * (1 + 1e-9)
    assert (
        claims["majority_interval"].upper
        <= claims["fewest_interval"].upper
        <= claims["fewest_bound"].upper
    )


def spoiled(case):
    """Certificates in which one thing is wrong. Lean has to reject each of them."""
    h = case.lines[0][0]
    first = 4
    rows = range(first, len(case.lines))

    def patterns(line):
        groups = line[0]
        sizes, rest = line[1 : 1 + groups], line[1 + groups :]
        return sizes, [rest[i : i + h] for i in range(0, len(rest), h)]

    def row(sizes, found):
        return [len(sizes), *sizes, *(i for a in found for i in a)]

    out = {}
    big = next(i for i in rows if sum(patterns(case.lines[i])[0]) >= 2)
    sizes, found = patterns(case.lines[big])
    lines = case.copy()  # one pattern less
    lines[big] = (
        row([sizes[0] - 1, *sizes[1:]], found[1:]) if sizes[0] > 1 else row(sizes[1:], found[1:])
    )
    out["a pattern is missing"] = lines
    lines = case.copy()  # the same pattern twice
    lines[big] = row([sizes[0] + 1, *sizes[1:]], [found[0], *found])
    out["a pattern is there twice"] = lines
    lines = case.copy()  # one more pattern, which flips something else
    used = {tuple(a) for i in rows for a in patterns(case.lines[i])[1]}
    other = next(
        (a for a in itertools.combinations(range(len(case.graph.edges)), h) if a not in used), None
    )
    if other:
        more = sorted([list(other), *found[: sizes[0]]], key=lambda a: a[::-1]) + found[sizes[0] :]
        lines[big] = row([sizes[0] + 1, *sizes[1:]], more)
        out["a pattern that does not belong there"] = lines
    if len(sizes) > 1:
        lines = case.copy()  # a pattern in the group of other observables
        lines[big] = (
            row(
                [sizes[0] - 1, sizes[1] + 1, *sizes[2:]],
                found[1 : sizes[0]]
                + sorted([found[0], *found[sizes[0] : sizes[0] + sizes[1]]], key=lambda a: a[::-1])
                + found[sizes[0] + sizes[1] :],
            )
            if sizes[0] > 1
            else None
        )
        if lines[big]:
            out["a pattern with other observables"] = lines
        lines = case.copy()  # the groups in the other order
        lines[big] = row(
            sizes[::-1],
            [
                a
                for g in reversed(
                    [found[sum(sizes[:k]) : sum(sizes[: k + 1])] for k in range(len(sizes))]
                )
                for a in g
            ],
        )
        out["groups in the wrong order"] = lines
    if len(rows) > 1:
        lines = case.copy()  # a pattern in another class
        other_row = next(i for i in rows if i != big)
        s2, f2 = patterns(case.lines[other_row])
        lines[other_row] = row(
            [s2[0] + 1, *s2[1:]],
            sorted([found[0], *f2[: s2[0]]], key=lambda a: a[::-1]) + f2[s2[0] :],
        )
        lines[big] = (
            row([sizes[0] - 1, *sizes[1:]], found[1:])
            if sizes[0] > 1
            else row(sizes[1:], found[1:])
        )
        out["a pattern in another class"] = lines
        lines = case.copy()  # the classes in another order
        lines[first], lines[first + 1] = lines[first + 1], lines[first]
        out["classes in the wrong order"] = lines
    wide = next((i for i in rows if max(patterns(case.lines[i])[0]) >= 2), None)
    if wide:
        lines = case.copy()  # two patterns of a group in the other order
        s3, f3 = patterns(case.lines[wide])
        k = next(k for k in range(len(s3)) if s3[k] >= 2)
        at = sum(s3[:k])
        f3[at], f3[at + 1] = f3[at + 1], f3[at]
        lines[wide] = row(s3, f3)
        out["patterns in the wrong order"] = lines
    if h > 1:
        lines = case.copy()  # the symptoms of a pattern in another order
        lines[big] = row(sizes, [found[0][::-1], *found[1:]])
        out["a pattern that is not sorted"] = lines
        lines = case.copy()  # a symptom twice in a pattern
        lines[big] = row(sizes, [[found[0][0]] * h, *found[1:]])
        out["a symptom twice"] = lines
    lines = case.copy()  # a symptom of a pattern lies in no window
    lines[1][found[0][0]] = lines[0][1]
    out["a symptom outside of the windows"] = lines
    if case.lines[0][1] > 1:
        lines = case.copy()  # a symptom of a pattern lies in another window
        lines[1][found[0][0]] = (lines[1][found[0][0]] + 1) % lines[0][1]
        out["a symptom in another window"] = lines
    for name, place in (
        ("the floor", (2, 0)),
        ("the bound from the classes", (3, 3)),
        ("the bound for ties by majority", (3, 5)),
        ("the bound with ties", (3, 8)),
        ("the bound for the larger operators", (3, 1)),
    ):
        lines = case.copy()
        lines[place[0]][place[1]] += 1 if name == "the floor" else -1
        out[f"{name} is too good"] = lines
    lines = case.copy()  # another probability
    lines[0][3] += 1
    out["another probability"] = lines
    lines = case.copy()  # patterns of another size
    lines[0][0] += 1
    out["another size of the patterns"] = lines
    return out


HARMLESS = ("the bound for the larger operators is too good", "a pattern that is not sorted")
"""Changes after which the theorems can still be true: the bound for the larger operators is rounded
up more than the final ones, and the order of the symptoms within a pattern means nothing.
"""


def test_lean_rejects_spoiled_certificates(library, tmp_path):
    cases = cases_with_classes(4)
    tried = [(case, name, lines) for case in cases for name, lines in spoiled(case).items()]
    said = attempts(tmp_path, [(c.circuit, c.certificate, c.text(lines)) for c, _, lines in tried])
    kinds = {name for _, name, _ in tried}
    assert len(kinds) >= 19, kinds
    for (case, name, _), message in zip(tried, said):
        assert message.startswith("rejected ") or case.true(message), (name, message)
        if name not in HARMLESS:
            assert message.startswith("rejected "), (name, message)


def mutate(case, rng):
    """Change one number of the file, or the shape of one line."""
    lines = case.copy()
    at = int(rng.integers(len(lines)))
    line = lines[at]
    how = ["plus", "minus", "bit", "copy", "drop", "double", "swap", "line", "tail"][
        rng.integers(9)
    ]
    if not line:
        line.append(int(rng.integers(4)))
        return lines, f"line {at}: a number in an empty line"
    i = int(rng.integers(len(line)))
    x = line[i]
    if how == "plus":
        line[i] = x + 1
    elif how == "minus":
        line[i] = max(x - 1, 0)
    elif how == "bit":
        line[i] = x ^ 1 << int(rng.integers(max(x.bit_length() + 1, 4)))
    elif how == "copy":
        line[i] = line[int(rng.integers(len(line)))]
    elif how == "drop":
        del line[i]
    elif how == "double":
        line.insert(i, x)
    elif how == "swap":
        j = min(i + 1, len(line) - 1)
        line[i], line[j] = line[j], line[i]
    elif how == "line":
        lines[at] = lines[int(rng.integers(len(lines)))].copy()
    else:
        del line[i:]
    return lines, f"line {at}: {how} at {i}"


def test_random_changes_prove_nothing_false(library, tmp_path):
    """A changed file is rejected, or what Lean proves from it is true."""
    rng = np.random.default_rng(5)
    cases = cases_with_classes(4)
    tried = []
    for case in cases:
        for _ in range(12):
            lines, what = mutate(case, rng)
            if lines != case.lines:
                tried.append((case, what, lines))
    said = attempts(tmp_path, [(c.circuit, c.certificate, c.text(lines)) for c, _, lines in tried])
    accepted = 0
    for (case, what, _), message in zip(tried, said):
        if message.startswith("accepted "):
            accepted += 1
            assert case.true(message), (what, message)
    assert accepted < len(tried) / 2
