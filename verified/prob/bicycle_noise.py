"""Writes BicycleSixZ.lean and BicycleSixX.lean: both ends for six rounds of the bicycle code [[72,12,6]], if on each qubit X, Y or Z happens,
each with the probability p/3, and each result of a check is flipped with the probability p.

    python verified/prob/bicycle_noise.py        then `lake build BicycleSixZ BicycleSixX` in verified/prob

No state has Z̄ = 1 and X̄ = 1 for the same logical qubit, so there are two theorems: one for the input Z̄[j](q) = 1, and one for X̄[j](q) = 1,
each with all 12 logical qubits. For the first one the graph of a round is that of `bicycle_six.py`. For the second one it is the same graph with
other names of the qubits and checks: the kernel of Lean checks the names (`renamed` in LogicalQ/PieceSame.lean), and does not search again.
"""

import sys
from pathlib import Path

import bicycle72
from bicycle_six import (
    CHECKS,
    DEGREE,
    END,
    FOLDER,
    HEAD,
    LOGICAL,
    MOST,
    QUBITS,
    ROUNDS,
    Counted,
    derivation,
    families_file,
    numbers_,
    relations,
)

from scalerqec import decoders
from scalerqec.claims.derived import lean
from scalerqec.claims.rates import Experiment
from scalerqec.claims.theorems import theorem

FILE = "bicycle_noise.py"
BOTH = "3968/3·p³ − 21760·p⁴ − 170000·p⁵ ≤ ℙ[ E ] ≤ 3968/3·p³ + 44608·p⁴ + 35000000·p⁵ + 10¹⁹·p⁹"
"""Both ends, the same for Z̄ and for X̄."""
SHARES, PARTS, SCALE = (2, 3), 3, 12
"""Two of X, Y and Z flip a check, so an error on a qubit has the probability 2·p/3, and a flipped result 3·p/3. And p/3 ≤ 1/12."""


def text(basis: str, ends: str = BOTH) -> str:
    """The theorem for the input Z̄[j](q) = 1 or X̄[j](q) = 1. ``E`` stands for the event, as in `bicycle_six.text`."""
    bar, of = {"Z": ("Z̄", f"{CHECKS} + i"), "X": ("X̄", "i")}[basis]
    known = ", ".join(f"{bar}[{j}](q) = 1" for j in range(LOGICAL))
    event = " ∨ ".join(f"{bar}[{j}](q) ≠ (−1)^c[{j}]" for j in range(LOGICAL))
    ends = ends.replace("ℙ[ E ]", f"ℙ[ {event} ]")
    each, all_, last = f"i ∈ {{0..{CHECKS - 1}}}", f"i ∈ {{0..{2 * CHECKS - 1}}}", ROUNDS - 1
    keeps = f"{bar}[j](q) ↦ {bar}[j](q) | j ∈ {{0..{LOGICAL - 1}}}"
    return f"""\
{bicycle72.CODE}
-- One round measures all checks: S[0], …, S[{CHECKS - 1}] are products of X, and the others products of Z
def Wait (q : Bicycle) : (q : Bicycle, a : 𝔹^{2 * CHECKS}) ⊨ {keeps}, 1 ↦ (−1)^a[i] | {all_} ≔
  for {all_} {{ a[i] ← M(S[i](q)) }} ;
  return q, a

-- What has changed since the round before in the {basis} checks, and these checks once more
def Checks (q : Bicycle[?]) (a : 𝔹^({ROUNDS} × {2 * CHECKS})) : (q : Bicycle[?], d : 𝔹^({ROUNDS + 1} × {CHECKS})) ⊨ {keeps} ≔
  for {each} {{ b[i] ← M(S[{of}](q)) }} ;
  for {each} {{ d[0, i] ← a[0, {of}] }} ;
  for t ∈ {{1..{last}}}, {each} {{ d[t, i] ← a[t − 1, {of}] ⊕ a[t, {of}] }} ;
  for {each} {{ d[{ROUNDS}, i] ← a[{last}, {of}] ⊕ b[i] }} ;
  return q, d

noise Phenomenological (p : ℝ) ⊨ p ≤ 1/2, independent, local, Pauli, at round = p ≔
  at round ↦ {{X : p/3, Y : p/3, Z : p/3}} ; joint ↦ flip_result(p)

{decoders.fewest(MOST // 2, 8)}

theorem BicycleSix{basis} (p : ℝ)
  ⊨ 0 ≤ p ≤ 1/4, {{ q : Bicycle, {known} }} ↦ {{ {ends} }}
  ≔ for t ∈ {{0..{last}}} {{ (q, a[t] ← Wait(q)) ∥ Phenomenological(p) }} ;
    (q, d ← Checks(q, a)) ∥ nothing ;
    c ← Fewest(d)
"""


def round_of(e: Experiment) -> list[int]:
    """What each error of one round flips: the logical operators, and then the checks."""
    detectors = e.places.detectors
    return [v >> detectors | (v % (1 << CHECKS)) << LOGICAL for (v,) in e.places.flips[:QUBITS]]


class Names:
    """The names that turn the graph of the Z checks, `old`, into the graph of the X checks, `new`.

    The code has the checks [a | b] and [bᵀ | aᵀ]. So the qubit k of the first half becomes −k of the second half and the other way round, and
    the check i becomes −i, with the numbers k and i as elements of ℤ₆ × ℤ₆.

    Attributes:
        qubits, checks: The new name of each.
        values: For each bit that an error flips in the old graph, which logical operators of the new one follow from it.
    """

    def __init__(self, old: list[int], new: list[int]) -> None:
        half, n = QUBITS // 2, 6
        self.checks = [-(k // n) % n * n + -(k % n) % n for k in range(half)]
        self.qubits = [half + k for k in self.checks] + self.checks
        bits = LOGICAL + CHECKS
        rows = [
            sum((old[at] >> i & 1) << q for q, at in enumerate(self.qubits)) for i in range(bits)
        ]
        known: dict[int, tuple[int, int]] = {}

        def less(row: int, who: int) -> tuple[int, int]:
            while row and row.bit_length() in known:
                x, other = known[row.bit_length()]
                row, who = row ^ x, who ^ other
            return row, who

        for i, row in enumerate(rows):
            row, who = less(row, 1 << i)
            if row:
                known[row.bit_length()] = row, who
        self.values = [0] * bits
        for j in range(LOGICAL):
            row, who = less(sum((v >> j & 1) << q for q, v in enumerate(new)), 0)
            assert not row, "the logical operators do not follow"
            for i in range(bits):
                self.values[i] |= (who >> i & 1) << j


def modules(old: list[int], new: list[int]) -> dict[str, str]:
    """The certificates for the X checks."""
    names = Names(old, new)
    row = [[q for q, v in enumerate(new) if v >> LOGICAL + i & 1] for i in range(CHECKS)]
    space = ("Layers.Bicycle\n", "Layers.BicycleX\n")
    graph = f"""import BicycleSix.Rounds
import LogicalQ.PieceSame
/-!
# One round of the bicycle code [[72,12,6]]: the checks that are products of X

Written by `verified/prob/{FILE}`.  This is the graph of `BicycleSix/Graph.lean` with other names (`same`), so the numbers of its search are also those of this graph (`counts`).
-/
{HEAD}/-- What each of the {QUBITS} errors of one round flips: {LOGICAL} logical operators, and then {CHECKS} checks. -/
def cols : List ℕ := [{", ".join(map(hex, new))}]
def col (q : ℕ) : ℕ := cols.getD q 0
/-- The names of the qubits and of the checks in the other graph, and which logical operators follow from each bit there. -/
def qubits : List ℕ := {numbers_(names.qubits)}
def checks : List ℕ := {numbers_(names.checks)}
def follow : List ℕ := {numbers_(names.values)}
theorem same : renamed {QUBITS} {LOGICAL} {CHECKS} Bicycle.col col (qubits.getD · 0) (checks.getD · 0) (follow.getD · 0) = true := by decide +kernel
/-- In which of 6 relations each check is. -/
def rels : List ℕ := {numbers_(relations(row))}
def rel (i : ℕ) : ℕ := rels.getD i 0
theorem graph : sparse {QUBITS} {LOGICAL} {CHECKS} {DEGREE} col = true := by decide +kernel
theorem relations : related {QUBITS} {LOGICAL} {CHECKS} 6 col rel = true := by decide +kernel
abbrev classes := Bicycle.classes
abbrev found := Bicycle.found
abbrev a := Bicycle.a
abbrev e := Bicycle.e
open Classical in
/-- **One round**: so many sets of each class at most are not made of two. -/
theorem counts : ∀ p ∈ classes.zip found, (univ.filter fun z : Bits {QUBITS} => Piece (act (lights {LOGICAL} {CHECKS} col)) z ∧ InClass {LOGICAL} col p.1 z).card ≤ p.2 :=
  fun p h => (counts_renamed same p.1).trans (Bicycle.counts p h)
{END}"""
    files = {"GraphX": graph, "GroupsX": families_file(new, "BicycleSix.GraphX", FILE)}
    return {name: of.replace(*space) for name, of in files.items()}


if __name__ == "__main__":
    sys.setrecursionlimit(10_000)
    COUNTED = Counted()
    THEOREMS = {basis: theorem(text(basis)) for basis in "ZX"}
    Z, X = (round_of(of.experiment) for of in THEOREMS.values())
    assert Z == COUNTED.flips
    for name, content in modules(Z, X).items():
        (FOLDER / f"{name}.lean").write_text(content, encoding="utf-8", newline="\n")
    for basis, of in THEOREMS.items():
        d = derivation(of, COUNTED, SHARES, PARTS, SCALE, X if basis == "X" else None)
        file = Path(__file__).with_name(f"BicycleSix{basis}.lean")
        file.write_text(lean(d), encoding="utf-8", newline="\n")
