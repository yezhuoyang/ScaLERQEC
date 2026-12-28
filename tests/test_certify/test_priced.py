"""Union bounds with the own prices of the symptoms, and with weights that follow the noise
(``priced.py``).

On codes with 18 qubits and unequal error rates the lists of logical operators are the exact ones,
the cost of an operator is the sum over its parts, and the bounds are not below the exact logical
error rate of the worst decoder that meets the specification. The Lean commands ``cluster_prices``
and ``cluster_weights`` accept these lists and reject changed ones.
"""

import itertools
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import stim

from scalerqec.certify import cluster, codes, lean, priced

from .test_cluster import SMALL, all_sets, random_circuit

RATES = [0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.01]
"""Error rates that are spread over a factor ten."""


def uneven(circuit, seed):
    """The circuit with an own rate for each qubit, in every line of errors."""
    rng = np.random.default_rng(seed)
    out = stim.Circuit()
    for ins in circuit:
        if ins.name == "X_ERROR":
            for t in ins.targets_copy():
                out.append("X_ERROR", [t], float(rng.choice(RATES)))
        elif ins.name == "E":
            out.append("E", ins.targets_copy(), float(rng.choice(RATES)))
        else:
            out.append(ins)
    return out


def small_circuit(name, seed, rounds=0):
    """A code with 18 qubits whose qubits have unequal error rates; with rounds, the measurements
    are wrong three times as often as the first qubit.
    """
    old = codes.BICYCLE.get(name)
    codes.BICYCLE[name] = SMALL[name]
    try:
        code, place = codes.bicycle(name), codes.places(name)
        circuit = (
            codes.phenomenological(*code, rounds, 0.001, 0.003, place=place)
            if rounds
            else codes.capacity(*code, 0.001, place=place)
        )
    finally:
        if old is None:
            del codes.BICYCLE[name]
        else:
            codes.BICYCLE[name] = old
    return uneven(circuit, seed)


class Case:
    """A circuit with its graph, the searches up to a size, the lists of logical operators, and the
    two bounds.
    """

    def __init__(self, circuit, size, symmetric=True, base=Fraction(2, 3), kappa=0):
        self.circuit = circuit
        self.graph = cluster.cluster_graph(circuit)
        self.moves = (
            cluster.symmetries(self.graph) if symmetric else cluster.no_symmetries(self.graph)
        )
        self.forest = cluster.search(self.graph, self.moves, size)
        self.claims = cluster.bounds(self.graph, self.forest)
        self.den = priced.denominator(circuit)
        self.ops = priced.all_operators(self.graph, self.moves, self.forest)
        self.priced = priced.priced_bound(
            self.graph, self.forest, self.ops, self.den, len(self.ops) - 1
        )
        self.weights = priced.rounded_weights(self.graph, base)
        self.kappa = kappa
        self.weighted = priced.weighted_bound(
            self.graph, self.forest, self.ops, self.den, self.weights, kappa
        )

    def certificate(self):
        return cluster.certificate_text(self.graph, self.moves, self.forest, self.claims)

    def lists(self, weighted=False):
        """The numbers of the file for ``cluster_prices`` or ``cluster_weights``, line by line."""
        bound, weights = (self.weighted, self.weights) if weighted else (self.priced, None)
        text = priced.lists_text(self.graph, self.ops, self.den, bound, weights)
        return [[int(x, 16) for x in line.split()] for line in text.splitlines()]


def irreducible(graph):
    """All irreducible logical operators of a graph with few edges, by size: they contain no smaller
    cycle.
    """
    flips, _ = all_sets(graph)
    n, m = len(graph.edges), graph.detectors
    cycles = np.flatnonzero(flips % (1 << m) == 0)[1:]
    out = [[] for _ in range(n + 1)]
    for z in cycles[flips[cycles] >> m != 0]:
        if np.count_nonzero(cycles & ~z == 0) == 1:
            F = tuple(i for i in range(n) if z >> i & 1)
            out[len(F)].append(F)
    return out


def worst(graph, weights, kappa=0):
    """The exact logical error rate of the worst decoder that returns the observables of an
    explanation whose weight is within ``kappa`` of the least one, if each symptom occurs on its own
    with its price.
    """
    flips, _ = all_sets(graph)
    m = graph.detectors
    weight, chance = np.zeros(1, dtype=np.int64), np.ones(1)
    for w, p in zip(weights, graph.prices):
        weight = np.concatenate([weight, weight + w])
        chance = np.concatenate([chance * float(1 - p), chance * float(p)])
    far = int(weight.max()) + kappa + 1
    classes = 1 << (int(flips.max()) >> m).bit_length()
    least = np.full((classes, 1 << m), far, dtype=np.int64)  # for each answer and syndrome
    np.minimum.at(least, (flips >> m, flips % (1 << m)), weight)
    best = least.min(axis=0)
    wrong = np.zeros(len(flips), dtype=bool)
    for answer in range(classes):
        allowed = least[answer] <= best + kappa
        wrong |= allowed[flips % (1 << m)] & (flips >> m != answer)
    return float(chance[wrong].sum())


def test_denominator():
    assert (
        priced.denominator(
            stim.Circuit("X_ERROR(0.001) 0\nM(0.0125) 0\nDETECTOR(3.14159, 2) rec[-1]")
        )
        == 15 * 10**4
    )
    assert priced.denominator(stim.Circuit("X_ERROR(1e-5) 0\nM 0")) == 15 * 10**5


@pytest.mark.parametrize("name", list(SMALL))
@pytest.mark.parametrize("size", [4, 6])
def test_lists_are_exact(name, size):
    c = Case(small_circuit(name, 0), size)
    exact = irreducible(c.graph)
    assert not c.moves.extra and any(c.ops)
    # from twice the distance on, a search finds too much
    assert len(c.ops) == (min(size, 5) if name == "toric" else size) + 1
    for w, ops in enumerate(c.ops):
        assert ops == sorted(exact[w], key=lambda F: F[::-1])
        assert all(list(F) == sorted(set(F)) for F in ops)


@pytest.mark.parametrize("seed", range(4))
def test_lists_without_symmetries(seed):
    circuit = uneven(random_circuit(seed, detectors=6, edges=14, most=3), seed)
    c = Case(circuit, 5, symmetric=False)
    exact = irreducible(c.graph)
    assert c.ops and [sorted(ops) for ops in c.ops] == [sorted(ops) for ops in exact[: len(c.ops)]]


def reducible_circuit():
    """A model in which the searches for five edges count a logical operator together with a cycle
    that flips nothing.
    """
    return stim.Circuit((Path(__file__).parent / "reducible81.stim").read_text(encoding="utf8"))


@pytest.mark.parametrize("symmetric", [False, True])
def test_lists_stop_where_a_search_counts_too_much(symmetric):
    c = Case(reducible_circuit(), 5, symmetric=symmetric)
    exact = irreducible(c.graph)
    # all 21 irreducible operators with five edges are found, but one search counts a set more,
    # which contains a cycle
    n = len(c.graph.edges)
    own = [(k, start) for k, (start, _) in enumerate(c.moves.starts) if start < n]
    through = [sum(start in F for F in exact[5]) for _, start in own]
    counted = [int(c.forest.tables[k][0, 5]) for k, _ in own]
    assert all(a <= b for a, b in zip(through, counted)) and through != counted
    assert len(c.ops) == 5 and [sorted(ops) for ops in c.ops] == [sorted(ops) for ops in exact[:5]]
    assert c.priced.size == c.weighted.size == 4
    # up to four edges the searches count the irreducible operators only
    for w in range(5):
        assert [sum(start in F for F in exact[w]) for _, start in own] == [
            int(c.forest.tables[k][0, w]) for k, _ in own
        ]


def test_lists_with_extra_edges():
    c = Case(small_circuit("toric", 1, rounds=2), 5)
    n = len(c.graph.edges)
    assert c.moves.extra
    counts = [c.forest.count(w) for w in range(6)]
    own = [sum(F[-1] < n for F in ops) for ops in c.ops]
    assert all(a <= b for a, b in zip(own, counts)) and own[3] > 0
    assert any(F[-1] >= n for ops in c.ops for F in ops)
    edges, flips = c.graph.edges + c.moves.extra, c.graph.flips + c.moves.flips
    for F in (F for ops in c.ops for F in ops):
        odd = [d for d in range(c.graph.detectors) if sum(d in edges[i] for i in F) % 2]
        assert not odd and np.bitwise_xor.reduce([flips[i] for i in F]) != 0


@pytest.mark.parametrize("seed", range(3))
def test_cost_is_the_sum_over_the_parts(seed):
    rng = np.random.default_rng(seed)
    den, n = 1000, 9
    a = [int(x) for x in rng.integers(1, 50, n)]
    weights = [int(x) for x in rng.integers(1, 6, n)]
    F = tuple(sorted(rng.choice(n, 6, replace=False).tolist()))
    for need in range(len(F) + 1):
        parts = itertools.combinations(F, need)
        assert priced.cost(F, a, den, need) == sum(
            math.prod(a[i] for i in P) * den ** (len(F) - need) for P in parts
        )
    for need in range(sum(weights[i] for i in F) + 1):
        total = 0
        for k in range(len(F) + 1):
            # chosen in the order of F, until they weigh enough
            for P in itertools.combinations(F, k):
                heavy = sum(weights[i] for i in P)
                if heavy >= need and (not P or heavy - weights[P[-1]] < need) and (P or need == 0):
                    total += math.prod(a[i] for i in P) * den ** (len(F) - k)
        assert priced.cost(F, a, den, need, weights) == total
    assert (
        priced.need(F) == 3 and priced.need(F, weights, 0) == (sum(weights[i] for i in F) + 1) // 2
    )
    assert priced.need(F, weights, 10**6) == 0


@pytest.mark.parametrize("name", list(SMALL))
@pytest.mark.parametrize("seed", range(3))
def test_bounds_hold_for_the_worst_decoder(name, seed):
    c = Case(small_circuit(name, seed), 6)
    unit = [1] * len(c.graph.edges)
    exact = worst(c.graph, unit)
    for size in range(len(c.ops)):
        bound = priced.priced_bound(c.graph, c.forest, c.ops, c.den, size)
        assert exact <= bound.value * (1 + 1e-12)
    best = priced.priced_bound(c.graph, c.forest, c.ops, c.den)
    # never worse than charging the largest price
    assert best.value <= c.claims[0].value * (1 + 1e-12)
    for base, kappa in [
        (Fraction(2, 3), 0),
        (Fraction(2, 3), 2),
        (Fraction(9, 10), 0),
        (Fraction(9, 10), 7),
    ]:
        weights = priced.rounded_weights(c.graph, base)
        bound = priced.weighted_bound(c.graph, c.forest, c.ops, c.den, weights, kappa)
        assert worst(c.graph, weights, kappa) <= bound.value * (1 + 1e-12)
        lo, hi, K = bound.lo, bound.hi, bound.top
        assert 2 * hi * K + kappa < lo * (bound.size + 1) + 2 * hi <= 2 * hi * (K + 1) + kappa


def test_rounded_weights():
    c = Case(small_circuit("toric", 5), 4)
    for base in (Fraction(1, 2), Fraction(9, 10), Fraction(50, 51)):
        for p, w in zip(c.graph.prices, priced.rounded_weights(c.graph, base)):
            odds = p / (1 - p)
            assert base ** (2 * w + 1) <= odds**2 and odds**2 * base <= base ** (2 * w)


ATTEMPT = """import LerProof.LoadPriced
open Lean Elab Command

/-- Load lists of logical operators for a graph.  Say that they are accepted, or why not.  Nothing is kept. -/
elab "attempt " name:ident file:str weights:num : command => do
  let before ← get
  let answer ← try
      let theorems := if weights.getNat = 0 then [`prices, `listed] else [`cover]
      if weights.getNat = 0 then elabCommand (← `(cluster_prices $name $file))
      else elabCommand (← `(cluster_weights $name $file))
      if let some e := (← get).messages.toList.find? (·.severity == .error) then throwError e.data
      for t in theorems do
        let axioms ← collectAxioms (name.getId ++ t)
        unless axioms.all [``propext, ``Classical.choice, ``Quot.sound].contains do throwError "{axioms}"
      pure "accepted"
    catch e => pure s!"rejected {← e.toMessageData.toString}"
  set before
  logInfo answer
"""


def attempts(folder, cases):
    """What Lean says about lists for some graphs. A case has a :class:`Case` and files, each with
    its lines of numbers and whether it has weights.
    """
    lines = [ATTEMPT]
    for i, (c, files) in enumerate(cases):
        (folder / f"{i}.stim").write_text(str(c.circuit), encoding="utf8")
        (folder / f"{i}.cert").write_text(c.certificate(), encoding="utf8")
        lines.append(f'cluster_certificate c{i} "{i}.stim" "{i}.cert"')
        for j, (rows, weighted) in enumerate(files):
            text = "\n".join(" ".join(f"{x:x}" for x in row) for row in rows) + "\n"
            (folder / f"{i}_{j}.txt").write_text(text, encoding="utf8")
            lines.append(f'attempt c{i} "{i}_{j}.txt" {int(weighted)}')
    (folder / "Attempts.lean").write_text("\n".join(lines) + "\n", encoding="utf8")
    said = [
        x
        for x in lean.compile_file(folder, "Attempts", memory=1200).messages
        if x.startswith(("accepted", "rejected"))
    ]
    assert len(said) == sum(len(files) for _, files in cases)
    return said


def cases_for_lean():
    yield Case(small_circuit("toric", 0), 6)
    yield Case(small_circuit("three", 1), 6, kappa=3)
    yield Case(small_circuit("toric", 2, rounds=1), 4)
    yield Case(small_circuit("toric", 3, rounds=2), 3)  # with extra edges
    yield Case(
        uneven(random_circuit(1, detectors=6, edges=14, most=3), 1),
        5,
        symmetric=False,
        base=Fraction(9, 10),
    )
    yield Case(reducible_circuit(), 5, symmetric=False)  # the lists stop before the size five


def test_right_lists(library, tmp_path):
    cases = list(cases_for_lean())
    assert any(c.moves.extra for c in cases) and all(any(c.ops[: c.priced.size + 1]) for c in cases)
    said = attempts(tmp_path, [(c, [(c.lists(), False), (c.lists(True), True)]) for c in cases])
    assert said == ["accepted"] * (2 * len(cases))


def changed(rows, line, column, value):
    out = [list(row) for row in rows]
    out[line][column] = value(out[line][column]) if callable(value) else value
    return out


def without_operator(rows, line, size, which):
    """The lists without one operator of a size, or with its last edge replaced by another edge."""
    out = [list(row) for row in rows]
    row = out[line]
    count = (len(row) - 1) // size
    k = which % count
    out[line] = row[: 1 + k * size] + row[1 + (k + 1) * size :]
    return out


def resum(c, rows, line, size):
    """The lists with the cost of one line computed anew, as someone would do who wants a wrong list
    to be accepted.
    """
    weighted = len(rows[0]) > 6
    a, weights, kappa = rows[1], rows[2] if weighted else None, rows[0][6] if weighted else 0
    row = rows[line]
    ops = [row[1 + k * size : 1 + (k + 1) * size] for k in range((len(row) - 1) // size)]
    own = [F for F in ops if max(F) < len(c.graph.edges)]
    return changed(
        rows,
        line,
        0,
        sum(priced.cost(F, a, c.den, priced.need(F, weights, kappa), weights) for F in own),
    )


def wrong_prices(c):
    """Changes of the lists for ``cluster_prices`` after which the theorem would be wrong or is not
    proved.
    """
    rows = c.lists()
    W = rows[0][0]
    first = 2  # the line of the size 0
    size = next(w for w in range(W + 1) if len(rows[first + w]) > 1)
    line = first + size
    yield "an operator is missing", resum(c, without_operator(rows, line, size, 0), line, size)
    yield (
        "the last operator is missing",
        resum(c, without_operator(rows, line, size, -1), line, size),
    )
    yield "an operator is missing, the old sum", without_operator(rows, line, size, 0)
    yield (
        "an operator twice",
        resum(c, [*rows[:line], rows[line] + rows[line][-size:], *rows[line + 1 :]], line, size),
    )
    other = changed(
        rows, line, 1, lambda e: e + 1 if e + 1 != rows[line][2] else e - 1 if e else e + 2
    )
    yield "no cycle", resum(c, other, line, size)
    yield (
        "edges descend",
        resum(
            c, changed(changed(rows, line, 1, rows[line][2]), line, 2, rows[line][1]), line, size
        ),
    )
    if len(rows[line]) > 1 + 2 * size:
        swapped = [
            rows[line][0],
            *rows[line][1 + size : 1 + 2 * size],
            *rows[line][1 : 1 + size],
            *rows[line][1 + 2 * size :],
        ]
        yield "operators in another order", [*rows[:line], swapped, *rows[line + 1 :]]
    yield "a smaller sum", changed(rows, line, 0, lambda s: s - 1)
    yield "a larger sum", changed(rows, line, 0, lambda s: s + 1)
    yield "a smaller price", changed(rows, 1, rows[line][1], lambda a: a - 1)
    yield "a larger price", changed(rows, 1, 0, lambda a: a + 1)
    yield "a price is missing", [rows[0], rows[1][:-1], *rows[2:]]
    yield "no prices", [rows[0], [], *rows[2:]]
    yield "less for the lists", changed(rows, 0, 2, lambda x: x - 1)
    yield "less for the rest", changed(rows, 0, 4, lambda x: x - 1)
    if W == c.forest.size:
        yield "lists beyond the searches", [changed(rows, 0, 0, W + 1)[0], *rows[1:], [0]]
    yield "a line is missing", rows[:-1]
    if W > 0:
        yield "counted up to a smaller size", changed(rows, 0, 1, W - 1)


def wrong_weights(c):
    """The same for ``cluster_weights``. With other weights or another tolerance the theorem is
    about another decoder, and it is wrong only if the cost of a list changes.
    """
    rows = c.lists(True)
    W, K = rows[0][0], rows[0][1]
    first = 3
    size = next(w for w in range(W + 1) if len(rows[first + w]) > 1)
    line = first + size
    edge = rows[line][1]
    a = rows[1]

    def other_costs(weights, kappa):
        return priced._sums(c.graph, c.ops[: W + 1], a, c.den, weights, kappa) != [
            row[0] for row in rows[first:]
        ]

    yield "an operator is missing", resum(c, without_operator(rows, line, size, 1), line, size)
    other = changed(rows, line, size, lambda e: e - 1 if e - 1 != rows[line][size - 1] else e + 1)
    yield "no cycle", resum(c, other, line, size)
    yield "a weight above the largest", resum(c, changed(rows, 2, edge, rows[0][8] + 1), line, size)
    yield "a smaller sum", changed(rows, line, 0, lambda s: s - 1)
    for name, step in [("a heavier symptom", 2), ("a lighter symptom", -2)]:
        weights = changed(rows, 2, edge, lambda w: w + step)[2]
        if other_costs(weights, c.kappa) or not rows[0][7] <= weights[edge] <= rows[0][8]:
            yield name, changed(rows, 2, edge, lambda w: w + step)
    yield "a weight is missing", [*rows[:2], rows[2][:-1], *rows[3:]]
    yield "a larger least weight", changed(rows, 0, 7, lambda lo: lo + 1)
    yield "a smaller largest weight", changed(rows, 0, 8, lambda hi: hi - 1)
    for name, kappa in [
        ("a larger tolerance", c.kappa + 2),
        ("a much larger tolerance", c.kappa + 2 * rows[0][8]),
    ]:
        if other_costs(c.weights, kappa):
            yield name, changed(rows, 0, 6, kappa)
    yield "more symptoms at once", changed(rows, 0, 1, K + 1)
    yield "no symptoms at once", changed(rows, 0, 1, 0)
    yield "less for the lists", changed(rows, 0, 2, lambda x: x - 1)
    yield "less for the tail", changed(rows, 0, 4, lambda x: x - 1)
    yield "a smaller price", changed(rows, 1, edge, lambda a: a - 1)


def test_wrong_lists(library, tmp_path):
    cases, names = [], []
    for i, c in enumerate(list(cases_for_lean())[1:4]):
        wrong = [(name, rows, False) for name, rows in wrong_prices(c)] + [
            (name, rows, True) for name, rows in wrong_weights(c)
        ]
        names += [f"{i}: {name}{' (weights)' * weighted}" for name, _, weighted in wrong]
        cases.append((c, [(rows, weighted) for _, rows, weighted in wrong]))
    said = attempts(tmp_path, cases)
    assert len(said) > 80
    assert not [name for name, answer in zip(names, said) if answer == "accepted"]


LEFTOVER = """import LerProof.LoadPriced
open Lean Elab Command

/-- Run one of the commands as it is, without undoing anything.  Say whether it failed, how many constants below the name it
has added, and which of its theorems and definitions a later command can use. -/
elab "leftover " name:ident file:str weights:num : command => do
  let before ← getEnv
  let failed ← try
      if weights.getNat = 0 then elabCommand (← `(cluster_prices $name $file))
      else elabCommand (← `(cluster_weights $name $file))
      pure (← get).messages.hasErrors
    catch _ => pure true
  modify fun s => { s with messages := {} }
  let env ← getEnv
  let added := env.constants.fold (fun acc n _ => if name.getId.isPrefixOf n && !before.contains n then n :: acc else acc) []
  let mut usable := #[]
  for t in [`prices, `listed, `cover, `weights, `weighted] do
    let works ← try
        elabCommand (← `(#check @$(mkIdent (name.getId ++ t))))
        pure !(← get).messages.hasErrors
      catch _ => pure false
    modify fun s => { s with messages := {} }
    if works then usable := usable.push t
  logInfo s!"{if failed then "rejected" else "accepted"}, {added.length} added {added.take 3}, usable {usable}"
"""


def test_nothing_is_left_after_a_rejection(library, tmp_path):
    """A rejected file leaves no constant behind, whatever the reason was: the theorems of the
    command cannot be used by what follows, and the right file is accepted afterwards under the same
    name.
    """
    lines, expected, names = [LEFTOVER], [], []
    for i, c in enumerate(list(cases_for_lean())[1:4]):
        (tmp_path / f"{i}.stim").write_text(str(c.circuit), encoding="utf8")
        (tmp_path / f"{i}.cert").write_text(c.certificate(), encoding="utf8")
        lines.append(f'cluster_certificate c{i} "{i}.stim" "{i}.cert"')
        files = [(name, rows, False, False) for name, rows in wrong_prices(c)]
        files += [(name, rows, True, False) for name, rows in wrong_weights(c)]
        files += [
            ("the right lists", c.lists(), False, True),
            ("the right lists", c.lists(True), True, True),
        ]
        for j, (name, rows, weighted, right) in enumerate(files):
            text = "\n".join(" ".join(f"{x:x}" for x in row) for row in rows) + "\n"
            (tmp_path / f"{i}_{j}.txt").write_text(text, encoding="utf8")
            lines.append(f'leftover c{i} "{i}_{j}.txt" {int(weighted)}')
            names.append(f"{i}: {name}{' (weights)' * weighted}")
            expected.append(right)
        # after the right files the constants are there: the command above would see them
        lines.append(f"#check @c{i}.cover\n#check @c{i}.prices")
    (tmp_path / "Leftover.lean").write_text("\n".join(lines) + "\n", encoding="utf8")
    said = [
        x
        for x in lean.compile_file(tmp_path, "Leftover", memory=1400).messages
        if x.startswith(("accepted", "rejected"))
    ]
    assert len(said) == len(names) > 90
    wrong = []
    for name, right, answer in zip(names, expected, said):
        if right:
            usable = (
                "#[prices, listed, cover, weights, weighted]"
                if "(weights)" in name
                else "#[prices, listed]"
            )
            if not (
                answer.startswith("accepted, ")
                and not answer.startswith("accepted, 0 added")
                and answer.endswith(usable)
            ):
                wrong.append((name, answer))
        elif answer != "rejected, 0 added [], usable #[]":
            wrong.append((name, answer))
    assert not wrong
