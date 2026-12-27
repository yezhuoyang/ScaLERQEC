"""Rounds that measure all checks of a code, as programs with a specification.

The specification is the same for all of them. The round changes no logical qubit, and every result ``s[i]`` is the value
that check i had before: ``S[i](q) ↦ (−1)^s[i]``. The numbers of the checks are those of the code. Every size has a proof
of its own.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..QEC.ldpc import BICYCLE_STEPS, _proven, _x_then_z
from ._code import Code
from ._matrices import Beside, Generators, Plus, Where, value
from ._program import Program, program
from .library import LIBRARY, bicycle

TEXT = """
-- An ancilla for each check: x[r, c] for the X checks, z[r, c] for the Z checks. The gates take four time steps, with a tick between them. An error
-- on an ancilla can spread to the last two qubits of its check. They lie across the logical operator of the same type, so
-- one error counts once.

def SurfaceRound (d : ℕ) (q : Surface(d)) : (q : Surface(d), s : 𝔹^(d² − 1))
  ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {0..d² − 2} ≔
  for r ∈ {1..d − 1}, c ∈ {0..d} with (r + c) % 2 = 1 { x[r, c] ← |+⟩ } ;
  for r ∈ {0..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { z[r, c] ← |0⟩ } ;
  tick ;
  for r ∈ {1..d − 1}, c ∈ {0..d − 1} with (r + c) % 2 = 1 { CX(x[r, c], q[d·r + c]) } ;
  for r ∈ {0..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CX(q[d·r + c], z[r, c]) } ;
  tick ;
  for r ∈ {1..d − 1}, c ∈ {0..d − 1} with (r + c) % 2 = 1 { CX(x[r, c], q[d·(r − 1) + c]) } ;
  for r ∈ {0..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CX(q[d·r + c − 1], z[r, c]) } ;
  tick ;
  for r ∈ {1..d − 1}, c ∈ {1..d} with (r + c) % 2 = 1 { CX(x[r, c], q[d·r + c − 1]) } ;
  for r ∈ {1..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CX(q[d·(r − 1) + c], z[r, c]) } ;
  tick ;
  for r ∈ {1..d − 1}, c ∈ {1..d} with (r + c) % 2 = 1 { CX(x[r, c], q[d·(r − 1) + c − 1]) } ;
  for r ∈ {1..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CX(q[d·(r − 1) + c − 1], z[r, c]) } ;
  tick ;
  s ← ⟨M(X(x[r, c])) | r ∈ {1..d − 1}, c ∈ {0..d} with (r + c) % 2 = 1,
       M(Z(z[r, c])) | r ∈ {0..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0⟩ ;
  return q, s

-- The same round for a machine that has CZ and H, as in arXiv:2312.04522. X = H Z H, and two H one after the other are left out, so there
-- are four layers of H.

def SurfaceRoundCZ (d : ℕ) (q : Surface(d)) : (q : Surface(d), s : 𝔹^(d² − 1))
  ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {0..d² − 2} ≔
  for r ∈ {1..d − 1}, c ∈ {0..d} with (r + c) % 2 = 1 { x[r, c] ← |0⟩ } ;
  for r ∈ {0..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { z[r, c] ← |0⟩ } ;
  tick ;
  for r ∈ {1..d − 1}, c ∈ {0..d} with (r + c) % 2 = 1 { H(x[r, c]) } ;
  for r ∈ {0..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { H(z[r, c]) } ;
  for r ∈ {0..d − 1}, c ∈ {0..d − 1} with (r + c) % 2 = 1 { H(q[d·r + c]) } ;
  tick ;
  for r ∈ {1..d − 1}, c ∈ {0..d − 1} with (r + c) % 2 = 1 { CZ(x[r, c], q[d·r + c]) } ;
  for r ∈ {0..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CZ(z[r, c], q[d·r + c]) } ;
  tick ;
  H(q) ;
  tick ;
  for r ∈ {1..d − 1}, c ∈ {0..d − 1} with (r + c) % 2 = 1 { CZ(x[r, c], q[d·(r − 1) + c]) } ;
  for r ∈ {0..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CZ(z[r, c], q[d·r + c − 1]) } ;
  tick ;
  for r ∈ {1..d − 1}, c ∈ {1..d} with (r + c) % 2 = 1 { CZ(x[r, c], q[d·r + c − 1]) } ;
  for r ∈ {1..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CZ(z[r, c], q[d·(r − 1) + c]) } ;
  tick ;
  H(q) ;
  tick ;
  for r ∈ {1..d − 1}, c ∈ {1..d} with (r + c) % 2 = 1 { CZ(x[r, c], q[d·(r − 1) + c − 1]) } ;
  for r ∈ {1..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CZ(z[r, c], q[d·(r − 1) + c − 1]) } ;
  tick ;
  for r ∈ {1..d − 1}, c ∈ {0..d} with (r + c) % 2 = 1 { H(x[r, c]) } ;
  for r ∈ {0..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { H(z[r, c]) } ;
  for r ∈ {0..d − 1}, c ∈ {0..d − 1} with (r + c) % 2 = 1 { H(q[d·r + c]) } ;
  tick ;
  s ← ⟨M(Z(x[r, c])) | r ∈ {1..d − 1}, c ∈ {0..d} with (r + c) % 2 = 1,
       M(Z(z[r, c])) | r ∈ {0..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0⟩ ;
  return q, s

def SurfaceRectangleRound (a b : ℕ) (q : SurfaceRectangle(a, b)) : (q : SurfaceRectangle(a, b), s : 𝔹^(a·b − 1))
  ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {0..a·b − 2} ≔
  for r ∈ {1..a − 1}, c ∈ {0..b} with (r + c) % 2 = 1 { x[r, c] ← |+⟩ } ;
  for r ∈ {0..a}, c ∈ {1..b − 1} with (r + c) % 2 = 0 { z[r, c] ← |0⟩ } ;
  tick ;
  for r ∈ {1..a − 1}, c ∈ {0..b − 1} with (r + c) % 2 = 1 { CX(x[r, c], q[b·r + c]) } ;
  for r ∈ {0..a − 1}, c ∈ {1..b − 1} with (r + c) % 2 = 0 { CX(q[b·r + c], z[r, c]) } ;
  tick ;
  for r ∈ {1..a − 1}, c ∈ {0..b − 1} with (r + c) % 2 = 1 { CX(x[r, c], q[b·(r − 1) + c]) } ;
  for r ∈ {0..a − 1}, c ∈ {1..b − 1} with (r + c) % 2 = 0 { CX(q[b·r + c − 1], z[r, c]) } ;
  tick ;
  for r ∈ {1..a − 1}, c ∈ {1..b} with (r + c) % 2 = 1 { CX(x[r, c], q[b·r + c − 1]) } ;
  for r ∈ {1..a}, c ∈ {1..b − 1} with (r + c) % 2 = 0 { CX(q[b·(r − 1) + c], z[r, c]) } ;
  tick ;
  for r ∈ {1..a − 1}, c ∈ {1..b} with (r + c) % 2 = 1 { CX(x[r, c], q[b·(r − 1) + c − 1]) } ;
  for r ∈ {1..a}, c ∈ {1..b − 1} with (r + c) % 2 = 0 { CX(q[b·(r − 1) + c − 1], z[r, c]) } ;
  tick ;
  s ← ⟨M(X(x[r, c])) | r ∈ {1..a − 1}, c ∈ {0..b} with (r + c) % 2 = 1,
       M(Z(z[r, c])) | r ∈ {0..a}, c ∈ {1..b − 1} with (r + c) % 2 = 0⟩ ;
  return q, s

def StabilityPatchRound (a b : ℕ) (q : StabilityPatch(a, b)) : (q : StabilityPatch(a, b), s : 𝔹^(a·b + 1))
  ⊨ S[i](q) ↦ (−1)^s[i] | i ∈ {0..a·b} ≔
  for r ∈ {1..a − 1}, c ∈ {1..b − 1} with (r + c) % 2 = 0 { x[r, c] ← |+⟩ } ;
  for r ∈ {0..a}, c ∈ {0..b} with (r + c) % 2 = 1 { z[r, c] ← |0⟩ } ;
  tick ;
  for r ∈ {1..a − 1}, c ∈ {1..b − 1} with (r + c) % 2 = 0 { CX(x[r, c], q[b·r + c]) } ;
  for r ∈ {0..a − 1}, c ∈ {0..b − 1} with (r + c) % 2 = 1 { CX(q[b·r + c], z[r, c]) } ;
  tick ;
  for r ∈ {1..a − 1}, c ∈ {1..b − 1} with (r + c) % 2 = 0 { CX(x[r, c], q[b·(r − 1) + c]) } ;
  for r ∈ {0..a − 1}, c ∈ {1..b} with (r + c) % 2 = 1 { CX(q[b·r + c − 1], z[r, c]) } ;
  tick ;
  for r ∈ {1..a − 1}, c ∈ {1..b − 1} with (r + c) % 2 = 0 { CX(x[r, c], q[b·r + c − 1]) } ;
  for r ∈ {1..a}, c ∈ {0..b − 1} with (r + c) % 2 = 1 { CX(q[b·(r − 1) + c], z[r, c]) } ;
  tick ;
  for r ∈ {1..a − 1}, c ∈ {1..b − 1} with (r + c) % 2 = 0 { CX(x[r, c], q[b·(r − 1) + c − 1]) } ;
  for r ∈ {1..a}, c ∈ {1..b} with (r + c) % 2 = 1 { CX(q[b·(r − 1) + c − 1], z[r, c]) } ;
  tick ;
  s ← ⟨M(X(x[r, c])) | r ∈ {1..a − 1}, c ∈ {1..b − 1} with (r + c) % 2 = 0,
       M(Z(z[r, c])) | r ∈ {0..a}, c ∈ {0..b} with (r + c) % 2 = 1⟩ ;
  return q, s

def ToricRound (d : ℕ) (q : Toric(d)) : (q : Toric(d), s : 𝔹^(2·d²))
  ⊨ X̄[k](q) ↦ X̄[k](q) | k ∈ {0..1}, Z̄[k](q) ↦ Z̄[k](q) | k ∈ {0..1}, S[i](q) ↦ (−1)^s[i] | i ∈ {0..2·d² − 1} ≔
  for i ∈ {0..d − 1}, j ∈ {0..d − 1} { x[i, j] ← |+⟩ } ;
  for i ∈ {0..d − 1}, j ∈ {0..d − 1} { z[i, j] ← |0⟩ } ;
  tick ;
  for i ∈ {0..d − 1}, j ∈ {0..d − 1} { CX(x[i, j], q[d² + d·i + (j + d − 1) % d]) ; CX(q[d·i + j], z[i, j]) } ;
  tick ;
  for i ∈ {0..d − 1}, j ∈ {0..d − 1} { CX(x[i, j], q[d·((i + 1) % d) + j]) ; CX(q[d² + d·((i + d − 1) % d) + j], z[i, j]) } ;
  tick ;
  for i ∈ {0..d − 1}, j ∈ {0..d − 1} { CX(x[i, j], q[d·i + j]) ; CX(q[d² + d·i + j], z[i, j]) } ;
  tick ;
  for i ∈ {0..d − 1}, j ∈ {0..d − 1} { CX(x[i, j], q[d² + d·i + j]) ; CX(q[d·i + (j + 1) % d], z[i, j]) } ;
  tick ;
  s ← ⟨M(X(x[i, j])) | i ∈ {0..d − 1}, j ∈ {0..d − 1}, M(Z(z[i, j])) | i ∈ {0..d − 1}, j ∈ {0..d − 1}⟩ ;
  return q, s

def ToricRectangleRound (a b : ℕ) (q : ToricRectangle(a, b)) : (q : ToricRectangle(a, b), s : 𝔹^(2·a·b))
  ⊨ X̄[k](q) ↦ X̄[k](q) | k ∈ {0..1}, Z̄[k](q) ↦ Z̄[k](q) | k ∈ {0..1}, S[i](q) ↦ (−1)^s[i] | i ∈ {0..2·a·b − 1} ≔
  for i ∈ {0..a − 1}, j ∈ {0..b − 1} { x[i, j] ← |+⟩ } ;
  for i ∈ {0..a − 1}, j ∈ {0..b − 1} { z[i, j] ← |0⟩ } ;
  tick ;
  for i ∈ {0..a − 1}, j ∈ {0..b − 1} { CX(x[i, j], q[a·b + b·i + (j + b − 1) % b]) ; CX(q[b·i + j], z[i, j]) } ;
  tick ;
  for i ∈ {0..a − 1}, j ∈ {0..b − 1} { CX(x[i, j], q[b·((i + 1) % a) + j]) ; CX(q[a·b + b·((i + a − 1) % a) + j], z[i, j]) } ;
  tick ;
  for i ∈ {0..a − 1}, j ∈ {0..b − 1} { CX(x[i, j], q[b·i + j]) ; CX(q[a·b + b·i + j], z[i, j]) } ;
  tick ;
  for i ∈ {0..a − 1}, j ∈ {0..b − 1} { CX(x[i, j], q[a·b + b·i + j]) ; CX(q[b·i + (j + 1) % b], z[i, j]) } ;
  tick ;
  s ← ⟨M(X(x[i, j])) | i ∈ {0..a − 1}, j ∈ {0..b − 1}, M(Z(z[i, j])) | i ∈ {0..a − 1}, j ∈ {0..b − 1}⟩ ;
  return q, s

def PlanarRound (d : ℕ) (q : Planar(d)) : (q : Planar(d), s : 𝔹^(2·d·(d − 1)))
  ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {0..2·d·(d − 1) − 1} ≔
  for i ∈ {0..d − 2}, j ∈ {0..d − 1} { x[i, j] ← |+⟩ } ;
  for i ∈ {0..d − 1}, j ∈ {0..d − 2} { z[i, j] ← |0⟩ } ;
  tick ;
  for i ∈ {0..d − 2}, j ∈ {0..d − 2} { CX(x[i, j], q[d² + (d − 1)·i + j]) } ;
  for i ∈ {0..d − 1}, j ∈ {0..d − 2} { CX(q[d·i + j + 1], z[i, j]) } ;
  tick ;
  for i ∈ {0..d − 2}, j ∈ {0..d − 1} { CX(x[i, j], q[d·i + j]) } ;
  for i ∈ {0..d − 2}, j ∈ {0..d − 2} { CX(q[d² + (d − 1)·i + j], z[i, j]) } ;
  tick ;
  for i ∈ {0..d − 2}, j ∈ {0..d − 1} { CX(x[i, j], q[d·i + j + d]) } ;
  for i ∈ {1..d − 1}, j ∈ {0..d − 2} { CX(q[d² + (d − 1)·(i − 1) + j], z[i, j]) } ;
  tick ;
  for i ∈ {0..d − 2}, j ∈ {1..d − 1} { CX(x[i, j], q[d² + (d − 1)·i + j − 1]) } ;
  for i ∈ {0..d − 1}, j ∈ {0..d − 2} { CX(q[d·i + j], z[i, j]) } ;
  tick ;
  s ← ⟨M(X(x[i, j])) | i ∈ {0..d − 2}, j ∈ {0..d − 1}, M(Z(z[i, j])) | i ∈ {0..d − 1}, j ∈ {0..d − 2}⟩ ;
  return q, s

def PlanarRectangleRound (a b : ℕ) (q : PlanarRectangle(a, b)) : (q : PlanarRectangle(a, b), s : 𝔹^((a − 1)·b + a·(b − 1)))
  ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {0..(a − 1)·b + a·(b − 1) − 1} ≔
  for i ∈ {0..a − 2}, j ∈ {0..b − 1} { x[i, j] ← |+⟩ } ;
  for i ∈ {0..a − 1}, j ∈ {0..b − 2} { z[i, j] ← |0⟩ } ;
  tick ;
  for i ∈ {0..a − 2}, j ∈ {0..b − 2} { CX(x[i, j], q[a·b + (b − 1)·i + j]) } ;
  for i ∈ {0..a − 1}, j ∈ {0..b − 2} { CX(q[b·i + j + 1], z[i, j]) } ;
  tick ;
  for i ∈ {0..a − 2}, j ∈ {0..b − 1} { CX(x[i, j], q[b·i + j]) } ;
  for i ∈ {0..a − 2}, j ∈ {0..b − 2} { CX(q[a·b + (b − 1)·i + j], z[i, j]) } ;
  tick ;
  for i ∈ {0..a − 2}, j ∈ {0..b − 1} { CX(x[i, j], q[b·i + j + b]) } ;
  for i ∈ {1..a − 1}, j ∈ {0..b − 2} { CX(q[a·b + (b − 1)·(i − 1) + j], z[i, j]) } ;
  tick ;
  for i ∈ {0..a − 2}, j ∈ {1..b − 1} { CX(x[i, j], q[a·b + (b − 1)·i + j − 1]) } ;
  for i ∈ {0..a − 1}, j ∈ {0..b − 2} { CX(q[b·i + j], z[i, j]) } ;
  tick ;
  s ← ⟨M(X(x[i, j])) | i ∈ {0..a − 2}, j ∈ {0..b − 1}, M(Z(z[i, j])) | i ∈ {0..a − 1}, j ∈ {0..b − 2}⟩ ;
  return q, s
"""

_ROUNDS = {p.title: p for p in (program(f"def {t}") for t in TEXT.split("\ndef ")[1:])}
LIBRARY.update(_ROUNDS)

SurfaceRound, SurfaceRectangleRound = _ROUNDS["SurfaceRound"], _ROUNDS["SurfaceRectangleRound"]
SurfaceRoundCZ = _ROUNDS["SurfaceRoundCZ"]
StabilityPatchRound = _ROUNDS["StabilityPatchRound"]
ToricRound, ToricRectangleRound = _ROUNDS["ToricRound"], _ROUNDS["ToricRectangleRound"]
PlanarRound, PlanarRectangleRound = _ROUNDS["PlanarRound"], _ROUNDS["PlanarRectangleRound"]


def _promises(code: Code) -> str:
    """The specification of a round: X̄ and Z̄ stay as they are, and the results are the checks."""
    sheet = code.sheet
    kept = [
        f"{bar}[i](q) ↦ {bar}[i](q) | i ∈ {{0..{sheet.k - 1}}}"
        if sheet.k > 1
        else f"{bar}(q) ↦ {bar}(q)"
        for bar in ("X̄", "Z̄")
        if sheet.k
    ]
    return ", ".join([*kept, f"S[i](q) ↦ (−1)^s[i] | i ∈ {{0..{len(sheet.checks) - 1}}}"])


def _written(name: str, code: Code, start: str, steps: Sequence[str], results: str) -> Program:
    """The program with these parts. The specification is the same for all."""
    inside = " ;\n  tick ;\n  ".join([start, *steps])
    return program(
        f"def {name} (q : {code.type}) : (q : {code.type}, s : 𝔹^{len(code.sheet.checks)})\n"
        f"  ⊨ {_promises(code)} ≔\n  {inside} ;\n"
        f"  tick ;\n  s ← ⟨{results}⟩ ;\n  return q, s",
        **{code.title: code._with({})},
    )


# Qubits that are in the state |0⟩ between two rounds.
ZEROS = "code Zeros (m : ℕ) ⊨ ⟦m, 0⟧, weight ≤ 1, CSS ≔ ⟨Z[i] | i ∈ {0..m − 1}⟩"


def bicycle_round(code: Code | str, name: str = "", *, steps: int = 9) -> Program:
    """A round of all checks of a bicycle code, with seven steps of gates, as in table 5 of arXiv:2308.07915.

    .. code-block:: python

        gross = bicycle("[[144,12,12]]", name="Gross")
        bicycle_round(gross).compile()

    Args:
        code: What `bicycle` gives, or the name of a code of the paper. Both polynomials need three terms.
        name: The name of the program. Without it, it is the name of the code with ``Round`` behind it.
        steps: The number of time steps. With 9, all ancillas are prepared in the first step and measured in the last one.
            With 8, it is the cycle of the paper: the ancillas of the X checks have no gate in the first step of gates, and are
            prepared there. Those of the Z checks have none in the last one, and are measured there. Then they are prepared for
            the next round. So they belong to what the program gets and gives back: ``z : Zeros(l·m)``.

    Raises:
        ValueError: If the code is not written with two polynomials, or if one has another number of terms.
    """
    if steps not in (8, 9):
        raise ValueError(f"steps={steps!r}: there are rounds with 8 and with 9 time steps")
    if isinstance(code, str):
        code = bicycle(code)
    x = next((r.of for r in code.rows if r.letter == "X"), None)
    known: dict[str, Any] = {}
    for w in getattr(code.definition, "where", ()):
        known |= {w.name: w.of} if isinstance(w, Where) else {"": w}
    sums = [known.get(str(p)) for p in x.parts] if isinstance(x, Beside) else []
    group = known.get("")
    if len(sums) != 2 or not isinstance(group, Generators) or len(group.sizes) != 2:
        raise ValueError(f"{code.name} is not written as a bicycle code, see `bicycle`")
    terms = [e.parts for e in sums if isinstance(e, Plus) and len(e.parts) == 3]
    if len(terms) != 2:
        raise ValueError("this schedule is for two polynomials with three terms each")
    l, m = map(code.number, group.sizes)
    gates: list[list[str]] = [[] for _ in range(7)]
    for side, (parts, times) in enumerate(zip(terms, BICYCLE_STEPS)):
        for term, both in zip(parts, times):
            down, right = divmod(value(term, code.tables, code.number).rows[0].bit_length() - 1, m)
            for kind, step in zip("xz", both):
                # an X check uses the term itself, and a Z check its inverse, on the other half
                i, j = (down, right) if kind == "x" else (-down % l, -right % m)
                row = f"(i + {i}) % {l}" if i else "i"
                column = f"(j + {j}) % {m}" if j else "j"
                first = "" if side == (kind == "z") else f"{l * m} + "
                qubit = f"q[{first}{m}·{f'({row})' if i else row} + {column}]"
                gate = f"CX(x[i, j], {qubit})" if kind == "x" else f"CX({qubit}, z[i, j])"
                gates[step - 1].append(gate)
    every = f"i ∈ {{0..{l - 1}}}, j ∈ {{0..{m - 1}}}"
    layers = [f"for {every} {{ {' ; '.join(sorted(some, reverse=True))} }}" for some in gates]
    name = name or f"{code.title}Round"
    if steps == 8:
        half, checks = l * m, len(code.sheet.checks)
        layers[0] = layers[0].replace("{ CX", "{ x[i, j] ← |+⟩ ; CX", 1)
        layers[-1] += f" ;\n  t ← ⟨M(Z(z[{m}·i + j])) | {every}⟩"
        body = " ;\n  tick ;\n  ".join(layers).replace("z[i, j]", f"z[{m}·i + j]")
        return program(
            f"{ZEROS}\n\ndef {name} (q : {code.type}, z : Zeros({half})) : (q : {code.type}, z : Zeros({half}), s : 𝔹^{checks})\n"
            f"  ⊨ {_promises(code)} ≔\n  {body} ;\n  tick ;\n"
            f"  s ← ⟨M(X(x[i, j])) | {every}, t[k] | k ∈ {{0..{half - 1}}}⟩ ;\n  for k ∈ {{0..{half - 1}}} {{ z[k] ← |0⟩ }} ;\n"
            "  return q, z, s",
            **{code.title: code._with({})},
        )
    return _written(
        name,
        code,
        f"for {every} {{ x[i, j] ← |+⟩ }} ;\n  for {every} {{ z[i, j] ← |0⟩ }}",
        layers,
        f"M(X(x[i, j])) | {every}, M(Z(z[i, j])) | {every}",
    )


def checks_round(code: Code, schedule: Any, name: str = "") -> Program:
    """A round of all checks of a code whose checks have only X or only Z, gate by gate.

    .. code-block:: python

        color = codes.color_code(5)
        checks_round(code, color.schedule)

    Args:
        code: The code, for given numbers.
        schedule: Two matrices with the time step of each gate, as for ``scalerqec.codes.css_memory``: one for the X checks and
            one for the Z checks, with a row for each check and a column for each qubit. None measures all X checks first, and then all
            Z checks.
        name: The name of the program. Without it, it is the name of the code with ``Round`` behind it.

    Raises:
        ValueError: If a check has X and Z, or if the schedule does not fit.
    """
    words, n = code.sheet.checks, code.sheet.n
    if any(w.x and w.z for w in words):
        raise ValueError(f"a check of {code.name} has X and Z: write its round as a text")
    rows = [[w.x for w in words if w.x], [w.z for w in words if w.z]]
    hx, hz = (
        np.array([[r >> q & 1 for q in range(n)] for r in h], bool).reshape(-1, n) for h in rows
    )
    times = _x_then_z(hx, hz) if schedule is None else _proven(hx, hz, schedule)
    steps: list[list[str]] = [[] for _ in range(times.max(initial=0))]
    for row, q in np.argwhere(times).tolist():
        i = row - len(hx)
        steps[times[row, q] - 1].append(f"CX(x[{row}], q[{q}])" if i < 0 else f"CX(q[{q}], z[{i}])")
    ancillas = [
        f"for i ∈ {{0..{len(h) - 1}}} {{ {k}[i] ← {state} }}"
        for k, h, state in (("x", hx, "|+⟩"), ("z", hz, "|0⟩"))
        if len(h)
    ]
    reads, count = list[str](), {"X": 0, "Z": 0}
    for w in words:
        kind = "X" if w.x else "Z"
        reads.append(f"M({kind}({kind.lower()}[{count[kind]}]))")
        count[kind] += 1
    return _written(
        name or f"{code.title}Round",
        code,
        " ;\n  ".join(ancillas),
        [" ; ".join(gates) for gates in steps],
        ", ".join(reads),
    )


__all__ = [
    "PlanarRectangleRound",
    "PlanarRound",
    "StabilityPatchRound",
    "SurfaceRectangleRound",
    "SurfaceRound",
    "SurfaceRoundCZ",
    "ToricRectangleRound",
    "ToricRound",
    "bicycle_round",
    "checks_round",
]
