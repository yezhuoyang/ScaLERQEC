"""Writes Bicycle72.lean: both ends of a logical error rate for the bicycle code [[72,12,6]], and prints the derivation.

    python verified/prob/bicycle72.py        then `lake build Bicycle72` in verified/prob: about two minutes, 2.5 GB

Bit flips with the probability p, checks without errors, and the decoder `fewest()`. `SIMPLE` is another upper end, with a shorter
derivation: `python verified/prob/bicycle72.py simple` prints it.

Python searches the sets of at most eight errors that flip no check. This is only a proposal: the kernel of Lean counts them again,
and each line of the derivation is a theorem.
"""

import sys
from pathlib import Path

from scalerqec import decoders
from scalerqec.claims.theorems import theorem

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


def text(ends: str = BOTH, code: str = CODE, k: int = 12, checks: int = 36) -> str:
    """The theorem with all of its parts. ``E`` stands for the event: one of the `k` logical qubits has another sign than the decoder says."""
    known = ", ".join(f"Z̄[{j}](q) = 1" for j in range(k))
    event = " ∨ ".join(f"Z̄[{j}](q) ≠ (−1)^c[{j}]" for j in range(k))
    ends = ends.replace("ℙ[ E ]", f"ℙ[ {event} ]")
    return f"""\
{code}
def Wait (q : Bicycle) : (q : Bicycle, d : 𝔹^{checks})
     ⊨ Z̄[j](q) ↦ Z̄[j](q) | j ∈ {{0..{k - 1}}}, 1 ↦ (−1)^d[i] | i ∈ {{0..{checks - 1}}} ≔
  for i ∈ {{0..{checks - 1}}} {{ d[i] ← M(S[{checks} + i](q)) }} ;
  return q, d

noise Flip (p : ℝ) ⊨ p ≤ 1/2, independent, local, Pauli, at round = p ≔
  at round ↦ {{X : p}} ; joint ↦ nothing

{decoders.fewest()}

theorem BicycleMemory (p : ℝ)
  ⊨ 0 ≤ p ≤ 1/2, {{ q : Bicycle, {known} }} ↦ {{ {ends} }}
  ≔ q, d ← Wait(q) ∥ Flip(p) ∥ c ← Fewest(d)
"""


def small(ends: str = SMALL_BOTH) -> str:
    """The same theorem for the smaller code."""
    return text(ends, SMALL, 4, 9)


if __name__ == "__main__":
    of = theorem(text(SIMPLE if "simple" in sys.argv else BOTH))
    print(of.proof)
    if "simple" not in sys.argv:
        FILE.write_text(str.__str__(of.proof.lean), encoding="utf-8", newline="\n")
