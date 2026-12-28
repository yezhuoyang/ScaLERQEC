"""Writes LogicalQ/library/Bicycle72.lean: the bicycle code [[72,12,6]] with bit flips and perfect checks.

    python verified/prob/bicycle72.py verified/prob/LogicalQ/library/Bicycle72.lean

It searches the sets of at most eight errors that flip no check, and writes down how many there are for each first error.
This is only a proposal: the kernel of Lean counts them again, and the bound follows from the theorems in LogicalQ/Fewest.lean.
"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np

from scalerqec.logicalq import library

CODE = library.bicycle("[[72,12,6]]")
CHECKS = CODE.check_matrices().hz
"""The checks that see bit flips."""
D, N = CHECKS.shape
ENDS = [[int(d) for d in np.flatnonzero(CHECKS[:, q])] for q in range(N)]
NEAR = [[int(q) for q in np.flatnonzero(CHECKS[d])] for d in range(D)]
LOGICAL = [[k for k, z in enumerate(CODE.sheet.Z) if z.z >> q & 1] for q in range(N)]
DETS = [sum(1 << d for d in ends) for ends in ENDS]
OUTS = [dets + (sum(1 << k for k in o) << D) for dets, o in zip(DETS, LOGICAL, strict=True)]
MARKS = [(1 << q) + (dets << N) for q, dets in enumerate(DETS)]
MOST = 8
"""The largest set."""
NODES = 7000
"""One line of the proof is about so many nodes of the search, for the memory of the kernel."""


def search(first: int) -> tuple[int, int, int]:
    """The sets whose first error is this one: how many with 6 and with 8 errors flip a logical qubit and no check, and the
    nodes of the search."""
    found: Counter[tuple[int, bool]] = Counter()
    nodes = 0

    def go(left: int, state: int, seen: int) -> None:
        nonlocal nodes
        nodes += 1
        if state >> N == 0:
            flips = 0
            for q in range(N):
                flips ^= OUTS[q] if state >> q & 1 else 0
            found[state.bit_count(), flips != 0] += 1
            return
        for q in NEAR[state.bit_length() - 1 - N]:
            if seen >> q & 1:
                continue
            seen |= 1 << q
            after = state ^ MARKS[q]
            if (after >> N).bit_count() <= 3 * (left - 1):
                go(left - 1, after, seen)

    go(MOST - 1, MARKS[first], (2 << first) - 1)
    return found[6, True], found[8, True], nodes


def portions() -> list[tuple[int, int, int, int]]:
    """Groups of first errors with not too many nodes: from, to, and the two numbers of sets."""
    rows = [search(first) for first in range(N)]
    groups, lo = [], 0
    while lo < N:
        hi, nodes = lo + 1, rows[lo][2]
        while hi < N and nodes + rows[hi][2] <= NODES:
            nodes += rows[hi][2]
            hi += 1
        groups.append((lo, hi, sum(r[0] for r in rows[lo:hi]), sum(r[1] for r in rows[lo:hi])))
        lo = hi
    return groups


def lines(items: list[str], width: int = 150) -> str:
    """A list in lines that are not too long."""
    done, now = [], ""
    for x in items:
        if now and len(now) + len(x) + 4 > width:
            done.append(now)
            now = ""
        now += (", " if now else "") + x
    return ",\n  ".join([*done, now])


def row(d: int, qubits: list[int]) -> str:
    """The qubits of the check ``d`` for the search."""
    if not qubits:
        return ".done"
    q = qubits[0]
    others = [1 << N + j for j in ENDS[q] if j != d]
    return f".more {1 << q} {MARKS[q]} {len(others) + 1} {others} ({row(d, qubits[1:])})"


def tree(lo: int, hi: int) -> str:
    """To find the last check that is lit, one of ``lo``, …, ``hi``."""
    if lo == hi:
        return f".row r{lo}"
    middle = (lo + hi + 1) // 2
    return f".at {2 ** (N + middle)} ({tree(lo, middle - 1)}) ({tree(middle, hi)})"


def text() -> str:
    """The file."""
    groups = portions()
    six, eight = (sum(g[i] for g in groups) for i in (2, 3))
    graph = lines([f"⟨1, {e}, {o}⟩" for e, o in zip(ENDS, LOGICAL, strict=True)])
    rows = "\n".join(f"def r{d} : Row := {row(d, NEAR[d])}" for d in range(D))
    parts = "\n".join(
        f"theorem p{lo} : Portion near graph {N} {MOST - 1} kinds {lo} {hi} ({a} + 2 ^ 100 * {b}) :="
        " .look fits light_near dets (by decide) (by decide +kernel)"
        for lo, hi, a, b in groups
    )
    joined = f"p{groups[0][0]}"
    for lo, *_ in groups[1:]:
        joined = f"({joined}.join p{lo} (by decide))"
    return f"""import LogicalQ.Fewest
/-!
# The bicycle code ⟦72, 12, 6⟧ with bit flips

The code of Bravyi and others, `bicycle("[[72,12,6]]")` in Python.  Each of its 72 qubits is flipped with the probability `p`, and then all checks are measured
without errors.  There are 36 checks that see bit flips, and 12 logical qubits.  The event: the decoder has no answer, or one of the 12 logical qubits has the other
sign of `Z̄`.  {six} sets of 6 errors and {eight} sets of 8 errors flip a logical qubit and no check, and for less than 9 errors there are no others (`sets`).

`upper`: for a decoder that finds the fewest errors, and has an answer for up to 4 errors, `ℙ[event] ≤ 840·p³ + 34650·p⁴ + 13991544·p⁵`.

`python verified/prob/bicycle72.py` writes this file.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise.Bicycle72

/-- For each qubit the checks that see a bit flip there, and the logical qubits whose `Z̄` has another sign after it. -/
def graph : DecoderProof.Graph := [
  {graph}]

/-- The same as numbers: the checks are the first {D} bits. -/
def outs : List ℕ := [
  {lines([str(x) for x in OUTS])}]

theorem outs_eq : outs = outputs graph {D} := by decide +kernel
theorem dets : ∀ e ∈ graph, e.dets < 2 ^ {D} := by decide +kernel

/-! ## The search for small sets -/

/-! For each check its six qubits: the qubit as a bit, as a state of the search, the number of its checks, and its two other checks. -/
{rows}

def tree : Turns := {tree(0, D - 1)}
def near : List (List ℕ) := [{", ".join(f"r{d}" for d in range(D))}].map Row.marks

theorem table : Near near graph graph.length {D} = true := by decide +kernel
theorem fits : tree.fits near {N} {D} 0 {D} = true := by decide +kernel
theorem light_near : light near {N} {D} 3 6 = true := by decide +kernel

/-- Sets of 6 errors are of the kind 1, and sets of 8 errors of the kind 2. -/
def kinds (y : ℕ) : ℕ := digit (2 ^ 100) (kindOf outs {D} 5 3 4 y)

/-! The kernel of Lean looks at the graph, not at the decoder.  Each line is about the sets whose first error is at one of these qubits. -/
{parts}

/-- **{six} sets of 6 errors and {eight} sets of 8 errors** flip an observable and no detector. -/
theorem sets : Tally (kindOf outs {D} 5 3 4) (closedSets near graph graph.length {MOST - 1}) {six} {eight} :=
  .of_sum (Eq.trans {joined} (by decide +kernel)) light_near (by decide) (by decide +kernel) (by decide +kernel) (by decide +kernel)

open DecoderProof.IR in
/-- **The upper end**, for every decoder with these two promises. -/
theorem upper {{X : Type}} {{C : Decoder X}} {{words : X}} {{P : DecoderProof.Choice → Prop}} (least : C.Fewest graph {D}) (answers : C.Answered graph P)
    (enough : ∀ x, graph.count x ≤ 4 → P x) {{p : ℝ}} (hp : 0 ≤ p) (le : p ≤ 1) :
    Derives (same p (single outs)) {D} C words (fun r => r.out ≠ some (r.errors.logical {D})) .le (840 * p ^ 3 + 34650 * p ^ 4 + 13991544 * p ^ 5) := by
  refine .upper (by simp) (fun _ => id) (.counted least answers enough outs_eq dets table (by decide) (by decide) sets hp le) (le_of_eq ?_)
  have c1 : graph.length.choose (4 + 1) = 13991544 := by decide +kernel
  have c2 : (2 * 3 - 1).choose 3 = 10 := by decide
  have c3 : (2 * 4 - 1).choose 4 = 35 := by decide
  rw [c1, c2, c3]; push_cast; ring

end LogicalQ.Noise.Bicycle72
"""


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(text(), encoding="utf-8", newline="\n")
