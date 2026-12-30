"""Writes Bicycle72.lean: both ends of a logical error rate for the bicycle code [[72,12,6]], and prints the derivation.

    python verified/prob/bicycle72.py        then `lake build Bicycle72` in verified/prob: about two minutes, 2.5 GB

Bit flips with the probability p, checks without errors, and the decoder `fewest()`. `SIMPLE` is another upper end, with a shorter
derivation: `python verified/prob/bicycle72.py simple` prints it.

`SWEEP` has the same first term for `one_turn_sweep()`, BP+OSD with one turn of belief propagation and order 1. It does not find the
fewest errors for every syndrome, but for three errors it does, **because they come first: more of their checks fire**. This is an
argument about its program and the graph. `python verified/prob/bicycle72.py sweep` prints it and writes BicycleSweep.lean, a file that is
not kept: Lean has checked it, and its answer is a record in the package.

Python searches the sets of at most eight errors that flip no check. This is only a proposal: the kernel of Lean counts them again,
and each line of the derivation is a theorem.
"""

import sys
from collections.abc import Callable
from pathlib import Path

from scalerqec import decoders
from scalerqec.claims.theorems import theorem
from scalerqec.decoder_language import WrittenDecoder

FILE = Path(__file__).with_name("Bicycle72.lean")
CODE = """\
code Bicycle ⊨ ⟦72, 12, 6⟧, weight ≤ 6, degree ≤ 6, CSS ≔
  ⟨X: [a | b], Z: [bᵀ | aᵀ]⟩
  where x, y ∈ ℤ₆ × ℤ₆,
        a = x³ + y + y²,
        b = y³ + x + x²
"""
SMALL = """\
code Bicycle ⊨ ⟦18, 4, 4⟧, weight ≤ 6, degree ≤ 6, CSS ≔
  ⟨X: [a | b], Z: [bᵀ | aᵀ]⟩
  where x, y ∈ ℤ₃ × ℤ₃,
        a = 1 + x + y,
        b = 1 + x² + y²
"""
"""A smaller code, for tests: all sets of its 18 errors can be looked at."""
SMALL_BOTH = "90·p²·(1 − p)¹⁶ ≤ ℙ[ E ] ≤ 90·p²·(1 − p)¹⁶ + 4920·p³ + 3060·p⁴"
BOTH = "744·p³·(1 − p)⁶⁹ ≤ ℙ[ E ] ≤ 744·p³·(1 − p)⁶⁹ + 91350·p⁴ + 13991544·p⁵"
SIMPLE = "ℙ[ E ] ≤ 840·p³ + 34650·p⁴ + 13991544·p⁵"
SWEEP = "744·p³·(1 − p)⁶⁹ ≤ ℙ[ E ] ≤ 744·p³·(1 − p)⁶⁹ + 1028790·p⁴"


def text(
    ends: str = BOTH,
    code: str = CODE,
    k: int = 12,
    checks: int = 36,
    decoder: Callable[[], WrittenDecoder] = decoders.fewest,
) -> str:
    """The theorem with all of its parts. ``E`` stands for the event: one of the `k` logical qubits has another sign than the decoder says."""
    each = f"i ∈ {{0..{k - 1}}}"
    ends = ends.replace("ℙ[ E ]", f"ℙ[ ∃ {each}, Z̄[i](q) ≠ (−1)^c[i] ]")
    return f"""\
{code}
def Wait (q : Bicycle) : (q : Bicycle, d : 𝔹^{checks})
     ⊨ Z̄[j](q) ↦ Z̄[j](q) | j ∈ {{0..{k - 1}}}, 1 ↦ (−1)^d[i] | i ∈ {{0..{checks - 1}}} ≔
  for i ∈ {{0..{checks - 1}}} {{ d[i] ← M(S[{checks} + i](q)) }} ;
  return q, d

noise Flip (p : ℝ) ⊨ p ≤ 1/2, independent, local, Pauli, at round = p ≔
  at round ↦ {{X : p}} ; joint ↦ nothing

{decoder()}

theorem BicycleMemory (p : ℝ)
  ⊨ 0 ≤ p ≤ 1/2, {{ q : Bicycle, ∀ {each}, Z̄[i](q) = 1 }} ↦ {{ {ends} }}
  ≔ q, d ← Wait(q) ∥ Flip(p) ∥ c ← {decoder().name}(d)
"""


def small(ends: str = SMALL_BOTH) -> str:
    """The same theorem for the smaller code."""
    return text(ends, SMALL, 4, 9)


def sweep() -> str:
    """The theorem about BP+OSD with one turn and order 1."""
    return text(SWEEP, decoder=decoders.one_turn_sweep)


if __name__ == "__main__":
    first = "sweep" in sys.argv
    of = theorem(sweep() if first else text(SIMPLE if "simple" in sys.argv else BOTH))
    print(of.proof)
    if "simple" not in sys.argv:
        (FILE.with_name("BicycleSweep.lean") if first else FILE).write_text(
            str.__str__(of.proof.lean), encoding="utf-8", newline="\n"
        )
