"""Writes BicycleSix.lean, the derivation of both ends for six rounds of the bicycle code [[72,12,6]] with flipped results, and its
certificates in BicycleSix/: all unseen sets for the upper end, and for the lower end the families of sets of three errors with the same
checks and different logical operators.

    python verified/prob/bicycle_six.py        then `lake build BicycleSix` in verified/prob: about nine minutes, 2.3 GB

The kernel of Lean searches the graph of ONE round, 72 errors and 36 checks, as a tree. `H_rounds` (LogicalQ/StepsRounds.lean) goes from
one round to six. Python says only where the tree stops, and which numbers come out: this is a proposal, and the kernel counts again.

A node of the tree may stop anywhere. Then the sets below it are not searched, and a bound for their number counts instead (`close` in
LogicalQ/PieceWays.lean). `STOP` says how small the part of the upper end has to be for that. A smaller `STOP` gives a larger tree and a
better upper end.
"""

import sys
from collections.abc import Sequence
from functools import lru_cache, reduce
from itertools import combinations, pairwise
from math import comb
from operator import or_
from pathlib import Path

import bicycle72
from rounds import RoundsDerivation, Search, half

from scalerqec import decoders
from scalerqec.claims.derived import lean
from scalerqec.claims.theorems import Theorem, theorem

FOLDER = Path(__file__).with_name("BicycleSix")
QUBITS, CHECKS, LOGICAL, ROUNDS, DEGREE = 72, 36, 12, 6, 6
LEAST = 3
"""A set of errors in one round lights no check, or at least so many (`three_or_none`)."""
SHORTEST = 6
"""No unseen set of one round has fewer errors."""
MOST = 16
"""Sets with up to so many errors: twice the 8 errors for which the decoder has an answer."""
STOP = 3e-12
CUT = 12_000
"""A node with more nodes below it is cut into its next nodes, so that no theorem needs much memory."""
BASE = 1 << 96
"""The tree counts all classes at once, in the digits of one number."""
CLASSES = [
    (16, False),
    (14, False),
    (12, False),
    (10, False),
    (8, False),
    (6, False),
    (6, True),
    (4, False),
    (2, False),
]
"""How many errors, and whether a logical operator has to change."""
FILES = 3
PART = 108
"""So many families of the lower end in one theorem."""

Node = tuple[int, int, int, int, int]
"""Errors so far, what is flipped, lit checks, the numbers for `pick`, and the errors that are gone."""


BOTH = "4464·p³ − 110160·p⁴ − 1300000·p⁵ ≤ ℙ[ E ] ≤ 4464·p³ + 225828·p⁴ + 300000000·p⁵ + 7·10¹⁹·p⁹"
"""Both ends. `derivation` has the lines that prove them."""


def text(ends: str = BOTH) -> str:
    """The theorem with six rounds. ``E`` stands for the event: one of the 12 logical qubits has another sign than the decoder says."""
    known = ", ".join(f"Z̄[{j}](q) = 1" for j in range(LOGICAL))
    event = " ∨ ".join(f"Z̄[{j}](q) ≠ (−1)^c[{j}]" for j in range(LOGICAL))
    ends = ends.replace("ℙ[ E ]", f"ℙ[ {event} ]")
    each, last = f"i ∈ {{0..{CHECKS - 1}}}", ROUNDS - 1
    keeps = f"Z̄[j](q) ↦ Z̄[j](q) | j ∈ {{0..{LOGICAL - 1}}}"
    return f"""\
{bicycle72.CODE}
def Wait (q : Bicycle) : (q : Bicycle, a : 𝔹^{CHECKS}) ⊨ {keeps}, 1 ↦ (−1)^a[i] | {each} ≔
  for {each} {{ a[i] ← M(S[{CHECKS} + i](q)) }} ;
  return q, a

-- What has changed since the round before, and the checks once more
def Checks (q : Bicycle[?]) (a : 𝔹^({ROUNDS} × {CHECKS})) : (q : Bicycle[?], d : 𝔹^({ROUNDS + 1} × {CHECKS})) ⊨ {keeps} ≔
  for {each} {{ b[i] ← M(S[{CHECKS} + i](q)) }} ;
  for {each} {{ d[0, i] ← a[0, i] }} ;
  for t ∈ {{1..{last}}}, {each} {{ d[t, i] ← a[t − 1, i] ⊕ a[t, i] }} ;
  for {each} {{ d[{ROUNDS}, i] ← a[{last}, i] ⊕ b[i] }} ;
  return q, d

noise Flip (p : ℝ) ⊨ p ≤ 1/2, independent, local, Pauli, at round = p ≔
  at round ↦ {{X : p}} ; joint ↦ wrong(p)

{decoders.fewest(MOST // 2, 8)}

theorem BicycleSix (p : ℝ)
  ⊨ 0 ≤ p ≤ 1/4, {{ q : Bicycle, {known} }} ↦ {{ {ends} }}
  ≔ for t ∈ {{0..{last}}} {{ (q, a[t] ← Wait(q)) ∥ Flip(p) }} ;
    (q, d ← Checks(q, a)) ∥ nothing ;
    c ← Fewest(d)
"""


@lru_cache(None)
def ways(more: int, lit: int) -> int:
    """In at most how many ways `more` errors put out `lit` checks. `goodTable` checks these numbers."""
    if lit == 0:
        return int(more == 0)
    if lit > 3 * more:
        return 0
    best = 0
    for two in range(min(DEGREE, (lit - 1) // 2) + 1):
        for one in range(DEGREE + 1 - two):
            if 2 * two + one < lit:
                three = two * ways(more - 1, lit - 3) if lit >= 3 else 0
                best = max(
                    best,
                    three
                    + one * ways(more - 1, lit - 1)
                    + (DEGREE - one - two) * ways(more - 1, lit + 1),
                )
    return best


def pack(digits: list[int]) -> int:
    return sum(v * BASE**i for i, v in enumerate(digits))


class Tree:
    """The same tree as `tree` in LogicalQ/PieceTree.lean."""

    def __init__(self, flips: list[int]) -> None:
        self.flips = flips
        lit = [[v for v in range(CHECKS) if f >> (LOGICAL + v) & 1] for f in flips]
        self.numbers = [sum(16**v for v in vs) for vs in lit]
        self.row = [[q for q in range(QUBITS) if v in lit[q]] for v in range(CHECKS)]
        self.stops: list[int] = []
        for errors in range(1, MOST + 1):
            on = [n for n in range(1, CHECKS + 1) if self.rate(errors, n) >= STOP]
            if not on:
                break
            self.stops.append(max(on) + 1)
        self.last = len(self.stops) + 1
        self.nodes = 0
        self.big: dict[Node, list[tuple[Node, int]]] = {}
        self.ends = {
            (s, n): pack([ways(w - s, n) if s <= w else 0 for w, _ in CLASSES])
            for s in range(1, self.last + 1)
            for n in range(CHECKS + 1)
        }
        self.done = [pack([int(c == (s, False)) for c in CLASSES]) for s in range(MOST + 2)]

    @staticmethod
    def rate(errors: int, lit: int, p: float = 1e-3) -> float:
        """What the sets below such a node add to the upper end, at most."""
        return sum(
            ways(w - errors, lit) * ROUNDS * half(w) * p ** ((w + 1) // 2)
            for w in range(max(errors, SHORTEST), MOST + 1)
        )

    @staticmethod
    def pick(gone: int, lit: int) -> int:
        """The lit check with the fewest errors that are left."""
        best = most = 0
        while lit:
            v = lit.bit_length() - 1
            lit -= 1 << v
            if (a := gone >> 4 * v & 15) >= most:
                best, most = v, a
        return best

    def below(self, node: Node) -> int:
        self.nodes += 1
        errors, flipped, lit, numbers, gone = node
        if errors == self.last:
            return self.ends[errors, lit]
        if flipped == 0:
            return self.done[errors]
        if (
            lit == 0 or lit >= self.stops[errors - 1]
        ):  # no lit check, but a logical operator changes: `ends` counts the set itself
            return self.ends[errors, lit]
        before, total, kids = self.nodes, 0, []
        for q in self.row[self.pick(numbers, flipped >> LOGICAL)]:
            if gone >> q & 1:
                continue
            gone |= 1 << q
            numbers += self.numbers[q]
            now = flipped ^ self.flips[q]
            kid = (errors + 1, now, (now >> LOGICAL).bit_count(), numbers, gone)
            value = self.below(kid)
            total += value
            kids.append((kid, value))
        if self.nodes - before > CUT:
            self.big[node] = kids
        return total


def relations(row: list[list[int]]) -> list[int]:
    """In which products of checks that are 1 each check is."""
    seen: dict[int, tuple[int, int]] = {}
    found = []
    for v, errors in enumerate(row):
        x, who = sum(1 << q for q in errors), 1 << v
        while x and x.bit_length() in seen:
            y, other = seen[x.bit_length()]
            x, who = x ^ y, who ^ other
        if x:
            seen[x.bit_length()] = (x, who)
        else:
            found.append(who)
    return [sum((z >> v & 1) << j for j, z in enumerate(found)) for v in range(len(row))]


def all_rounds(a: list[int], e: list[int]) -> tuple[tuple[int, ...], ...]:
    """`allRounds` in LogicalQ/RoundSets.lean: how many smallest unseen sets there are at most, with ``s = 0, 1, …`` steps from the first round
    with an error to the last one, and with ``0, 1, …`` errors on qubits. Each step has at least three flipped results.
    """

    def times(x: list[int], y: list[int]) -> list[int]:
        z = [0] * (MOST + 1)
        for i, u in enumerate(x):
            for j, v in enumerate(y[: MOST + 1 - i]):
                z[i + j] += u * v
        return z

    def spread(rounds: int, odd: int) -> list[int]:
        z = [1] + [0] * MOST
        for q in range(QUBITS):
            z = times(z, [comb(rounds, i) if i % 2 == (q < odd) else 0 for i in range(MOST + 1)])
        return z

    made = [a[k] + sum(a[i] * e[k - i] for i in range(k + 1)) for k in range(MOST + 1)]
    result = [tuple(ROUNDS * x for x in a)]
    for steps in range(1, MOST // LEAST + 1):
        rounds = max(ROUNDS - steps, 0)
        ways = [(x, spread(steps + 1, k)) for k, x in enumerate(made) if x and rounds]
        size = MOST - LEAST * steps + 1
        result.append(tuple(rounds * sum(x * z[n] for x, z in ways) for n in range(size)))
    return tuple(result)


def groups(flips: list[int]) -> tuple[list[list[int]], list[int], list[tuple[int, ...]]]:
    """The families of sets of three errors with the same checks and different logical operators, the kind of each family, and the numbers of
    the kinds.

    A set of another family can only come in with errors far away if its places near a family are all in one set of the family. A kind says
    how many sets a family has, and how many such sets of other families have one, two and three errors outside of its places.
    """
    by_checks: dict[int, dict[int, list[int]]] = {}
    for a, b, c in combinations(range(len(flips)), 3):
        flip = flips[a] ^ flips[b] ^ flips[c]
        by_checks.setdefault(flip >> LOGICAL, {}).setdefault(flip, []).append(
            1 << a | 1 << b | 1 << c
        )
    found = [
        sorted(sets[0] for sets in by.values())
        for _, by in sorted(by_checks.items())
        if len(by) > 1
    ]
    every = [h for group in found for h in group]
    numbers = []
    for group in found:
        places = reduce(or_, group)
        far = [0, 0, 0, 0]
        for h in every:
            inside = h & places
            far[(h & ~places).bit_count()] += h not in group and any(
                inside & k == inside for k in group
            )
        numbers.append((len(group), *far[1:]))
    kinds = sorted(set(numbers))
    return found, [kinds.index(x) for x in numbers], kinds


class Counted:
    """What the search finds in one round, and what follows for all rounds."""

    def __init__(self) -> None:
        experiment = theorem(bicycle72.text()).experiment
        assert experiment is not None and experiment.errors is not None
        errors = experiment.errors
        assert (len(errors.flips), errors.detectors) == (QUBITS, CHECKS)
        self.flips = [v >> CHECKS | (v % (1 << CHECKS)) << LOGICAL for (v,) in errors.flips]
        self.tree = tree = Tree(self.flips)
        self.starts: list[Node] = []
        self.values: list[int] = []
        self.sizes: list[int] = []
        self.before: list[int] = []
        numbers = 0
        for q in range(QUBITS):
            self.before.append(numbers)
            numbers += tree.numbers[q]
            self.starts.append((1, self.flips[q], 3, numbers, (2 << q) - 1))
            now = tree.nodes
            self.values.append(tree.below(self.starts[q]))
            self.sizes.append(tree.nodes - now)
        self.found = [sum(self.values) // BASE**i % BASE for i in range(len(CLASSES))]
        self.a, self.e = [0] * (MOST + 1), [0] * (MOST + 1)
        for (w, flag), x in zip(CLASSES, self.found, strict=True):
            if flag or w != SHORTEST:
                self.a[w] = x
            if not flag:
                self.e[w] = x
        self.all = all_rounds(self.a, self.e)

    def show(self) -> None:
        """The numbers, for people."""
        tree = self.tree
        print(
            f"{tree.nodes:,} nodes; a node with 1, 2, … errors stops from so many lit checks on: {tree.stops}, and always with {tree.last} errors"
        )
        print("one round:", {c: x for c, x in zip(CLASSES, self.found, strict=True) if x})
        for s, row in enumerate(self.all):
            print(f"six rounds, {s} steps:", {n: x for n, x in enumerate(row) if x})


def derivation(
    of: Theorem,
    counted: Counted,
    shares: tuple[int, int] = (1, 1),
    parts: int = 1,
    scale: int = 4,
    flips: list[int] | None = None,
) -> RoundsDerivation:
    """The derivation of the theorem in `text`, from what the search has found.

    `shares`, `parts` and `scale` are those of `Search`. With `flips`, the graph is the one of the X checks in `bicycle_noise.py`.
    """
    x = "X" if flips else ""
    _, kind, kinds = groups(flips or counted.flips)
    search = Search(
        space=f"Layers.Bicycle{x}",
        imports=("BicycleSix.GraphX", "BicycleSix.GroupsX")
        if x
        else ("BicycleSix.Rounds", "BicycleSix.Groups"),
        errors=QUBITS,
        checks=CHECKS,
        logical=LOGICAL,
        rounds=ROUNDS,
        degree=DEGREE,
        most=MOST // 2,
        shortest=SHORTEST,
        classes=tuple(CLASSES),
        found=tuple(counted.found),
        kinds=counted.all,
        families=tuple((kind.count(i), k) for i, k in enumerate(kinds)),
        shares=shares,
        parts=parts,
        scale=scale,
    )
    return RoundsDerivation(of.experiment, of.built, search)


HEAD = """set_option maxRecDepth 1000000
set_option linter.dupNamespace false
set_option Elab.async false
namespace LogicalQ.Layers.Bicycle
open Finset
"""
END = "end LogicalQ.Layers.Bicycle\n"


def numbers_(l: Sequence[int]) -> str:
    return "[" + ", ".join(map(str, l)) + "]"


def families_file(flips: list[int], graph: str, by: str) -> str:
    """The text of the file with the families of one graph, which is in the file `graph`. The script `by` writes it."""
    sets, kind, kinds = groups(flips)
    parts = range((len(sets) + PART - 1) // PART)
    lists = "".join(
        f"""def g{i} : List (List ℕ) := [{", ".join("[" + ", ".join(map(hex, x)) + "]" for x in sets[i * PART : (i + 1) * PART])}]
def k{i} : List ℕ := {numbers_(kind[i * PART : (i + 1) * PART])}
"""
        for i in parts
    )
    scans = "".join(
        f"theorem scan{i} : scans kind flat g{i} k{i} = true := by decide +kernel\n" for i in parts
    )
    together = f"scan{parts[-1]}"
    for i in reversed(parts[:-1]):
        together = f"(scans_append (by decide +kernel) scan{i} {together})"
    which = "".join(f"  | {i} => ({', '.join(map(str, x))})\n" for i, x in enumerate(kinds[:-1]))
    return f"""import {graph}
import LogicalQ.FarGroups
/-!
# The families for the lower end: [[72,12,6]]

Written by `verified/prob/{by}`.  Each number is a set of three errors of one round: bit `q` says that error `q` is in it.  The sets of a family have the same checks and
different logical operators (`round`), so whatever a decoder answers, all of them but one end in the event.  `look` counts, for each family, the sets of other families that can come
in with errors far away.
-/
{HEAD}open Far
{lists}/-- The families of one round. -/
def groups : List (List ℕ) := {" ++ (".join(f"g{i}" for i in parts)}{")" * (len(parts) - 1)}
/-- The kind of each family. -/
def kinds : List ℕ := {" ++ (".join(f"k{i}" for i in parts)}{")" * (len(parts) - 1)}
/-- How many sets a family of this kind has, and how many sets of other families have one, two and three errors outside of its places. -/
def kind : ℕ → ℕ × ℕ × ℕ × ℕ
{which}  | _ => ({", ".join(map(str, kinds[-1]))})
/-- All sets. -/
def flat : List ℕ := [{", ".join(hex(h) for x in sets for h in x)}]
theorem flat_right : groups.flatten = flat := by decide +kernel
theorem round : Round {QUBITS} {CHECKS} {LOGICAL} col groups := .of (by decide +kernel) (by decide +kernel) (by decide +kernel)
{scans}theorem lengths : groups.length = kinds.length := by decide +kernel
theorem look : scans kind groups.flatten groups kinds = true := by rw [flat_right]; exact {together}
{END}"""


def modules(counted: Counted) -> dict[str, str]:
    """The text of each file with a certificate."""
    flips, tree, starts, values = counted.flips, counted.tree, counted.starts, counted.values
    sizes, before, found, a, e = counted.sizes, counted.before, counted.found, counted.a, counted.e

    def level(errors: int) -> str:
        return "levels" if errors == 1 else f"levels{errors}"

    def bounds(errors: int) -> str:
        return hex(sum(tree.ends[errors, n] << 1024 * n for n in range(CHECKS + 1)))

    def rows(low: int, high: int) -> str:
        if high > low + 1:
            middle = (low + high) // 2
            return f"(.at {middle}\n  {rows(low, middle)}\n  {rows(middle, high)})"
        text = ".done"
        for q in reversed(tree.row[low]):
            r1, r2 = (1 << LOGICAL + v for v in range(CHECKS) if q in tree.row[v] and v != low)
            text = f"(.more {hex(1 << q)} {hex(flips[q])} {hex(tree.numbers[q])} {hex(r1)} {hex(r2)} {text})"
        return f"(.row {text})"

    levels = f"def {level(tree.last)} : Levels := .last {bounds(tree.last)}\n"
    for s in range(tree.last - 1, 0, -1):
        levels += f"def {level(s)} : Levels := .more {tree.stops[s - 1]} {bounds(s)} {hex(tree.done[s])} {level(s + 1)}\n"
    rel = relations(tree.row)
    table = [[ways(k, n) for n in range(3 * k + 1)] for k in range(MOST + 1)]
    top = max(max(x) for x in table)
    classes = ", ".join(f"({w}, {str(flag).lower()})" for w, flag in CLASSES)
    files = {}
    files["Graph"] = f"""import LogicalQ.PieceCount
/-!
# One round of the bicycle code [[72,12,6]]: the graph, and where the search stops

Written by `verified/prob/bicycle_six.py`.  The numbers are proposals, and each theorem here is a check of them by the kernel of Lean.  `relations` says that a set of errors
lights no check, or at least three.
-/
{HEAD}/-- What each of the {QUBITS} errors of one round flips: {LOGICAL} logical operators, and then {CHECKS} checks. -/
def cols : List ℕ := [{", ".join(map(hex, flips))}]
def col (q : ℕ) : ℕ := cols.getD q 0
/-- Numbers for the choice of the next check.  Nothing has to be proved about them. -/
def incs : List ℕ := [{", ".join(map(hex, tree.numbers))}]
def inc (q : ℕ) : ℕ := incs.getD q 0
/-- In which of 6 relations each check is. -/
def rels : List ℕ := {numbers_(rel)}
def rel (i : ℕ) : ℕ := rels.getD i 0
/-- In how many ways k more errors put out so many lit checks: row k. -/
def ways : List (List ℕ) := [{("," + chr(10) + "  ").join(map(numbers_, table))}]
def rows : Rows := {rows(0, CHECKS)}
{levels}/-- How many errors, and whether a logical operator has to change. -/
def classes : List (ℕ × Bool) := [{classes}]
/-- What the tree finds, for each class. -/
def found : List ℕ := {numbers_(found)}
/-- The sets with a logical operator, and all that are not made of two, by their size. -/
def a : List ℕ := {numbers_(a)}
def e : List ℕ := {numbers_(e)}
theorem graph : sparse {QUBITS} {LOGICAL} {CHECKS} {DEGREE} col = true := by decide +kernel
theorem relations : related {QUBITS} {LOGICAL} {CHECKS} 6 col rel = true := by decide +kernel
theorem ways_fit : goodTable {DEGREE} {MOST} ways = true := by decide +kernel
theorem ways_most : ∀ k ≤ {MOST}, ∀ l ≤ {CHECKS}, look ways k l ≤ {top} := by decide +kernel
theorem rows_fit : rows.fits {QUBITS} {LOGICAL} {CHECKS} col 0 {CHECKS} = true := by decide +kernel
theorem levels_fit : levels.check (2 ^ 96) {CHECKS} classes (look ways) 1 = true := by decide +kernel
theorem setting : Setting {QUBITS} {LOGICAL} {CHECKS} {DEGREE} {MOST} {top} col (look ways) :=
  ⟨goodTable_right ways_fit, (sparse_right graph).1, (sparse_right graph).2, ways_most, by decide⟩
theorem small : ∀ c ∈ classes, c.1 ≤ {MOST} := by decide
{END}"""

    cuts, now = [0], 0
    for q in range(QUBITS):
        if now and now + sizes[q] > CUT:
            cuts.append(q)
            now = 0
        now += sizes[q]
    cuts.append(QUBITS)
    portion = f"Portion {QUBITS} {LOGICAL} {CHECKS} col {MOST} (2 ^ 96) classes ({DEGREE} ^ levels.depth * {top})"
    lines: list[str] = []
    names = 0

    def look(node: Node, value: int) -> str:
        """The theorem about one node: the kernel looks at all of it, or it is cut."""
        nonlocal names
        errors, *rest = node
        says = f"tree rows {LOGICAL} {level(errors)} {hex(rest[0])} {rest[1]} {hex(rest[2])} {hex(rest[3])} = {hex(value)}"
        kids = [look(*kid) for kid in tree.big.get(node, [])]
        names += 1
        name = f"node{names}"
        if not kids:
            lines.append(f"theorem {name} : {says} := Nat.eq_of_beq_eq_true (by decide +kernel)\n")
        else:
            following = ", ".join(
                f"({hex(y)}, {n}, {hex(c)}, {hex(g)})" for (_, y, n, c, g), _ in tree.big[node]
            )
            lines.append(f"""theorem {name} : {says} :=
  (tree_cut (next := [{following}])
    (by decide +kernel) (by simp only [List.map_cons, List.map_nil, {", ".join(kids)}]; rfl)).trans (by decide +kernel)
""")
        return name

    def close(number: int) -> None:
        files[f"Tree{number}"] = f"""import BicycleSix.Graph
/-!
# The search in one round, part {number} of {FILES}

Written by `verified/prob/bicycle_six.py`.  The kernel of Lean goes through the tree, and `Portion … lo hi v` says that the digits of `v` bound the numbers of the sets whose first
error is one of `lo`, …, `hi - 1`.
-/
{HEAD}{"".join(lines)}{END}"""
        lines.clear()

    file, past = 1, 0
    for low, high in pairwise(cuts):
        here = sum(sizes[low:high])
        if lines and file < FILES and past + here / 2 > file * tree.nodes / FILES:
            close(file)
            file += 1
        past += here
        given = f"(inc := inc) setting small rows_fit (Levels.check_right levels_fit) {hex(before[low])} (by decide) (by decide +kernel)"
        how = (
            f".look_one {given} {look(starts[low], values[low])}"
            if starts[low] in tree.big
            else f".look {given}"
        )
        lines.append(
            f"theorem part{low} : {portion} {low} {high} {hex(sum(values[low:high]))} :=\n  {how}\n"
        )
    close(file)
    joined = "part0"
    for low in cuts[1:-1]:
        joined = f"(.join {joined} part{low} (by decide))"
    files[
        "Rounds"
    ] = f"""{"".join(f"import BicycleSix.Tree{k + 1}{chr(10)}" for k in range(FILES))}/-!
# One round of the bicycle code [[72,12,6]]: all sets that no check sees

Written by `verified/prob/bicycle_six.py`.  `counts` puts the parts of the search together.
-/
{HEAD}theorem all : {portion} 0 {QUBITS} (pack (2 ^ 96) found) :=
  .is {joined} (by decide +kernel)
/-- What the checks see, and which logical operators change. -/
abbrev d := act (lights {LOGICAL} {CHECKS} col : Fin {QUBITS} → Bits {CHECKS})
abbrev l := act (changes {LOGICAL} col : Fin {QUBITS} → Bits {LOGICAL})
open Classical in
/-- **One round**: so many sets of each class at most are not made of two. -/
theorem counts : ∀ p ∈ classes.zip found, (univ.filter fun z : Bits {QUBITS} => Piece d z ∧ InClass {LOGICAL} col p.1 z).card ≤ p.2 :=
  all.counts (by decide +kernel) rfl (by decide +kernel) small
{END}"""
    files["Groups"] = families_file(flips, "BicycleSix.Graph", "bicycle_six.py")
    return files


if __name__ == "__main__":
    sys.setrecursionlimit(10_000)
    FOLDER.mkdir(exist_ok=True)
    COUNTED = Counted()
    COUNTED.show()
    for name, content in modules(COUNTED).items():
        (FOLDER / f"{name}.lean").write_text(content, encoding="utf-8", newline="\n")
    content = lean(derivation(theorem(text()), COUNTED))
    FOLDER.with_suffix(".lean").write_text(content, encoding="utf-8", newline="\n")
