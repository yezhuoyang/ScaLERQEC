"""Rounds that measure all checks of a code, as programs with a specification.

The specification is the same for all of them. The round changes no logical qubit, and every result ``s[i]`` is the value
that check i had before: ``S[i](q) ↦ (−1)^s[i]``. The numbers of the checks are those of the code. Every size has a proof
of its own.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import groupby
from typing import Any

import numpy as np

from ..language.expressions import Type, Typed
from ..language.shown import listed
from ..QEC.ldpc import BICYCLE_STEPS, _proven, _x_then_z
from ._code import Code
from ._matrices import Beside, Generators, Plus, Where, value
from ._meaning import whole
from ._memory import Memory, Parts
from ._program import Program, program
from ._syntax import Def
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

-- The same round for a machine that prepares and measures only Z, with H at the ancillas of the X checks. stim.Circuit.generated has this round.

def SurfaceRoundH (d : ℕ) (q : Surface(d)) : (q : Surface(d), s : 𝔹^(d² − 1))
  ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {0..d² − 2} ≔
  for r ∈ {1..d − 1}, c ∈ {0..d} with (r + c) % 2 = 1 { x[r, c] ← |0⟩ } ;
  for r ∈ {0..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { z[r, c] ← |0⟩ } ;
  tick ;
  for r ∈ {1..d − 1}, c ∈ {0..d} with (r + c) % 2 = 1 { H(x[r, c]) } ;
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
  for r ∈ {1..d − 1}, c ∈ {0..d} with (r + c) % 2 = 1 { H(x[r, c]) } ;
  tick ;
  s ← ⟨M(Z(x[r, c])) | r ∈ {1..d − 1}, c ∈ {0..d} with (r + c) % 2 = 1,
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

def SurfaceRectangleRoundCZ (a b : ℕ) (q : SurfaceRectangle(a, b)) : (q : SurfaceRectangle(a, b), s : 𝔹^(a·b − 1))
  ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {0..a·b − 2} ≔
  for r ∈ {1..a − 1}, c ∈ {0..b} with (r + c) % 2 = 1 { x[r, c] ← |0⟩ } ;
  for r ∈ {0..a}, c ∈ {1..b − 1} with (r + c) % 2 = 0 { z[r, c] ← |0⟩ } ;
  tick ;
  for r ∈ {1..a − 1}, c ∈ {0..b} with (r + c) % 2 = 1 { H(x[r, c]) } ;
  for r ∈ {0..a}, c ∈ {1..b − 1} with (r + c) % 2 = 0 { H(z[r, c]) } ;
  for r ∈ {0..a − 1}, c ∈ {0..b − 1} with (r + c) % 2 = 1 { H(q[b·r + c]) } ;
  tick ;
  for r ∈ {1..a − 1}, c ∈ {0..b − 1} with (r + c) % 2 = 1 { CZ(x[r, c], q[b·r + c]) } ;
  for r ∈ {0..a − 1}, c ∈ {1..b − 1} with (r + c) % 2 = 0 { CZ(z[r, c], q[b·r + c]) } ;
  tick ;
  H(q) ;
  tick ;
  for r ∈ {1..a − 1}, c ∈ {0..b − 1} with (r + c) % 2 = 1 { CZ(x[r, c], q[b·(r − 1) + c]) } ;
  for r ∈ {0..a − 1}, c ∈ {1..b − 1} with (r + c) % 2 = 0 { CZ(z[r, c], q[b·r + c − 1]) } ;
  tick ;
  for r ∈ {1..a − 1}, c ∈ {1..b} with (r + c) % 2 = 1 { CZ(x[r, c], q[b·r + c − 1]) } ;
  for r ∈ {1..a}, c ∈ {1..b − 1} with (r + c) % 2 = 0 { CZ(z[r, c], q[b·(r − 1) + c]) } ;
  tick ;
  H(q) ;
  tick ;
  for r ∈ {1..a − 1}, c ∈ {1..b} with (r + c) % 2 = 1 { CZ(x[r, c], q[b·(r − 1) + c − 1]) } ;
  for r ∈ {1..a}, c ∈ {1..b − 1} with (r + c) % 2 = 0 { CZ(z[r, c], q[b·(r − 1) + c − 1]) } ;
  tick ;
  for r ∈ {1..a − 1}, c ∈ {0..b} with (r + c) % 2 = 1 { H(x[r, c]) } ;
  for r ∈ {0..a}, c ∈ {1..b − 1} with (r + c) % 2 = 0 { H(z[r, c]) } ;
  for r ∈ {0..a − 1}, c ∈ {0..b − 1} with (r + c) % 2 = 1 { H(q[b·r + c]) } ;
  tick ;
  s ← ⟨M(Z(x[r, c])) | r ∈ {1..a − 1}, c ∈ {0..b} with (r + c) % 2 = 1,
       M(Z(z[r, c])) | r ∈ {0..a}, c ∈ {1..b − 1} with (r + c) % 2 = 0⟩ ;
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

-- Two ancillas for each hexagon c of the row r: x[r, c] and z[r, c]. The gates of each check take six time steps, and those of the X checks are one step
-- later: left, above on the left, above on the right, below on the left, below on the right, right. It is the best of all such orders in arXiv:2404.07482.

def ColorRound (d : ℕ) (q : Color(d)) : (q : Color(d), s : 𝔹^(3·(d² − 1)/4))
  ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {0..3·(d² − 1)/4 − 1} ≔
  for b ∈ {0..2}, a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a} { x[3·a + b, c] ← |+⟩ ; z[3·a + b, c] ← |0⟩ } ;
  tick ;
  for a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a} {
    CX(q[3·a·(d − a) + 2·c + 1], z[3·a, c]) ;
    CX(q[3·a·(d − a) + 2·d − 4·a + 2·c − 1], z[3·a + 2, c])
  } ;
  for a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a} with c ≥ 1 {
    CX(q[3·a·(d − a) + d − 2·a + 2·c − 1], z[3·a + 1, c])
  } ;
  tick ;
  for a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a} {
    CX(x[3·a, c], q[3·a·(d − a) + 2·c + 1]) ;
    CX(x[3·a + 2, c], q[3·a·(d − a) + 2·d − 4·a + 2·c − 1]) ;
    CX(q[3·a·(d − a) + d − 2·a + 2·c], z[3·a, c]) ;
    CX(q[3·a·(d − a) + 3·d − 6·a + 2·c − 3], z[3·a + 2, c])
  } ;
  for a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a} with c ≥ 1 {
    CX(x[3·a + 1, c], q[3·a·(d − a) + d − 2·a + 2·c − 1]) ;
    CX(q[3·a·(d − a) + 2·d − 4·a + 2·c − 2], z[3·a + 1, c])
  } ;
  tick ;
  for a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a} {
    CX(x[3·a, c], q[3·a·(d − a) + d − 2·a + 2·c]) ;
    CX(x[3·a + 2, c], q[3·a·(d − a) + 3·d − 6·a + 2·c − 3]) ;
    CX(q[3·a·(d − a) + d − 2·a + 2·c + 1], z[3·a, c]) ;
    CX(q[3·a·(d − a) + 2·d − 4·a + 2·c − 1], z[3·a + 1, c])
  } ;
  for a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a} with c ≥ 1 {
    CX(x[3·a + 1, c], q[3·a·(d − a) + 2·d − 4·a + 2·c − 2])
  } ;
  for a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a} with 2·c + 5 ≤ d − 2·a {
    CX(q[3·a·(d − a) + 3·d − 6·a + 2·c − 2], z[3·a + 2, c])
  } ;
  tick ;
  for a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a} {
    CX(x[3·a, c], q[3·a·(d − a) + d − 2·a + 2·c + 1]) ;
    CX(x[3·a + 1, c], q[3·a·(d − a) + 2·d − 4·a + 2·c − 1]) ;
    CX(q[3·a·(d − a) + 2·c], z[3·a + 1, c]) ;
    CX(q[3·a·(d − a) + d − 2·a + 2·c], z[3·a + 2, c])
  } ;
  for a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a} with 2·c + 5 ≤ d − 2·a {
    CX(x[3·a + 2, c], q[3·a·(d − a) + 3·d − 6·a + 2·c − 2])
  } ;
  for a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a} with a ≥ 1 {
    CX(q[3·a·(d − a) − d + 2·a + 2·c + 1], z[3·a, c])
  } ;
  tick ;
  for a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a} with a ≥ 1 {
    CX(x[3·a, c], q[3·a·(d − a) − d + 2·a + 2·c + 1]) ;
    CX(q[3·a·(d − a) − d + 2·a + 2·c + 2], z[3·a, c])
  } ;
  for a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a} {
    CX(x[3·a + 1, c], q[3·a·(d − a) + 2·c]) ;
    CX(x[3·a + 2, c], q[3·a·(d − a) + d − 2·a + 2·c]) ;
    CX(q[3·a·(d − a) + 2·c + 1], z[3·a + 1, c]) ;
    CX(q[3·a·(d − a) + d − 2·a + 2·c + 1], z[3·a + 2, c])
  } ;
  tick ;
  for a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a} with a ≥ 1 {
    CX(x[3·a, c], q[3·a·(d − a) − d + 2·a + 2·c + 2])
  } ;
  for a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a} {
    CX(x[3·a + 1, c], q[3·a·(d − a) + 2·c + 1]) ;
    CX(x[3·a + 2, c], q[3·a·(d − a) + d − 2·a + 2·c + 1]) ;
    CX(q[3·a·(d − a) + 2·c + 2], z[3·a, c]) ;
    CX(q[3·a·(d − a) + d − 2·a + 2·c], z[3·a + 1, c])
  } ;
  for a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a} with 2·c + 5 ≤ d − 2·a {
    CX(q[3·a·(d − a) + 2·d − 4·a + 2·c], z[3·a + 2, c])
  } ;
  tick ;
  for a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a} {
    CX(x[3·a, c], q[3·a·(d − a) + 2·c + 2]) ;
    CX(x[3·a + 1, c], q[3·a·(d − a) + d − 2·a + 2·c])
  } ;
  for a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a} with 2·c + 5 ≤ d − 2·a {
    CX(x[3·a + 2, c], q[3·a·(d − a) + 2·d − 4·a + 2·c])
  } ;
  tick ;
  s ← ⟨M(X(x[3·a + b, c])) | b ∈ {0..2}, a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a},
       M(Z(z[3·a + b, c])) | b ∈ {0..2}, a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a}⟩ ;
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
SurfaceRoundH, SurfaceRoundCZ = _ROUNDS["SurfaceRoundH"], _ROUNDS["SurfaceRoundCZ"]
SurfaceRectangleRoundCZ = _ROUNDS["SurfaceRectangleRoundCZ"]
StabilityPatchRound = _ROUNDS["StabilityPatchRound"]
ColorRound = _ROUNDS["ColorRound"]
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


def _for_every_size(code: Code) -> Code:
    """The code without its numbers. If it has none, it is the same one, whose operators may be known already."""
    return code._with({}) if code.numbers else code


def _written(name: str, code: Code, start: str, steps: Sequence[str], results: str) -> Program:
    """The program with these parts. The specification is the same for all."""
    inside = " ;\n  tick ;\n  ".join([start, *steps])
    return program(
        f"def {name} (q : {code.type}) : (q : {code.type}, s : 𝔹^{len(code.sheet.checks)})\n"
        f"  ⊨ {_promises(code)} ≔\n  {inside} ;\n"
        f"  tick ;\n  s ← ⟨{results}⟩ ;\n  return q, s",
        **{code.title: _for_every_size(code)},
    )


# Qubits that are in the state |0⟩ between two rounds.
ZEROS = "code Zeros (m : ℕ) ⊨ ⟦m, 0⟧, weight ≤ 1, CSS ≔ ⟨Z[i] | i ∈ {0..m − 1}⟩"


def bicycle_round(
    code: Code | str, name: str = "", *, steps: int = 9, gates: str = "CX"
) -> Program:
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
        gates: "CX", or "CZ" for a machine that has CZ and Hadamard gates, and prepares and measures only Z. The seven steps of gates
            are the same, and there are four more with Hadamard gates: before the first one, after the second one, after the fifth one,
            and after the last one.

    Raises:
        ValueError: If the code is not written with two polynomials, or if one has another number of terms.
    """
    if steps not in (8, 9):
        raise ValueError(f"steps={steps!r}: there are rounds with 8 and with 9 time steps")
    if gates not in ("CX", "CZ"):
        raise ValueError(f"gates={gates!r}: it is 'CX' or 'CZ'")
    if gates == "CZ" and steps == 8:
        raise ValueError("the round with 8 time steps has CX gates")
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
    moments: list[list[str]] = [[] for _ in range(7)]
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
                gate = f"(x[i, j], {qubit})" if kind == "x" else f"({qubit}, z[i, j])"
                moments[step - 1].append(gates + gate)
    every = f"i ∈ {{0..{l - 1}}}, j ∈ {{0..{m - 1}}}"
    layers = [f"for {every} {{ {' ; '.join(sorted(some, reverse=True))} }}" for some in moments]
    name = name or f"{code.title}Round"
    if steps == 8:
        half, checks = l * m, len(code.sheet.checks)
        layers[0] = f"for {every} {{ x[i, j] ← |+⟩ }} ;\n  {layers[0]}"
        layers[-1] += f" ;\n  t ← ⟨M(Z(z[{m}·i + j])) | {every}⟩"
        body = " ;\n  tick ;\n  ".join(layers).replace("z[i, j]", f"z[{m}·i + j]")
        return program(
            f"{ZEROS}\n\ndef {name} (q : {code.type}, z : Zeros({half})) : (q : {code.type}, z : Zeros({half}), s : 𝔹^{checks})\n"
            f"  ⊨ {_promises(code)} ≔\n  {body} ;\n  tick ;\n"
            f"  s ← ⟨M(X(x[i, j])) | {every}, t[k] | k ∈ {{0..{half - 1}}}⟩ ;\n  for k ∈ {{0..{half - 1}}} {{ z[k] ← |0⟩ }} ;\n"
            "  return q, z, s",
            **{code.title: _for_every_size(code)},
        )
    begin, end = "x[i, j] ← |+⟩", "X(x[i, j])"
    if gates == "CZ":
        # a CX gate is a CZ gate with H on its target before and after it. The X checks have their gates with the left half in
        # the steps 2, 6 and 7, and with the right half in the steps 3 to 5. For the Z checks it is the other way round.
        begin, end = "x[i, j] ← |0⟩", "Z(x[i, j])"
        outside = (
            f"for {every} {{ H(x[i, j]) ; H(z[i, j]) }} ;\n  "
            f"for k ∈ {{0..{l * m - 1}}} {{ H(q[k]) }}"
        )
        inside = f"for k ∈ {{0..{2 * l * m - 1}}} {{ H(q[k]) }}"
        layers = [outside, *layers[:2], inside, *layers[2:5], inside, *layers[5:], outside]
    return _written(
        name,
        code,
        f"for {every} {{ {begin} }} ;\n  for {every} {{ z[i, j] ← |0⟩ }}",
        layers,
        f"M({end}) | {every}, M(Z(z[i, j])) | {every}",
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


# the number of all checks, for every size: that of the results of the round
_NUMBER = {
    p.definition.parameters[-1].type.name: str(p.definition.outputs[1].type.size)
    for p in _ROUNDS.values()
}


def direct_round(code: Code, name: str = "") -> Program:
    """All checks, each measured as one product, without ancillas and gates.

    .. code-block:: python

        direct_round(Toric).memory(5, "Z")   # five times, for every size of the toric code
        direct_round(bicycle("[[72,12,6]]")).trial(observables="Z")  # once

    This is the round for noise on the qubits of the code alone ("code capacity"), and for such noise and wrong results
    ("phenomenological noise").

    Args:
        code: The code, for one size or for every size. For every size, the number of its checks has to be known. It is for the codes
            that have a round here.
        name: The name of the program. Without it, it is the name of the code with ``Checks`` behind it.

    Raises:
        ValueError: If the number of checks is not known.
    """
    sizes = code.missing
    if sizes and code.title not in _NUMBER:
        raise ValueError(
            f"it is not known how many checks {code.title} has for every size: give it one"
        )
    k = str(code.claimed.size.k) if sizes else str(code.sheet.k)
    number = _NUMBER[code.title] if sizes else str(len(code.sheet.checks))
    head = f" ({' '.join(sizes)} : ℕ)" if sizes else ""
    block = f"{code.title}({', '.join(sizes)})" if sizes else str(code.type)
    kept = [
        f"{bar}(q) ↦ {bar}(q)" if k == "1" else f"{bar}[k](q) ↦ {bar}[k](q) | k ∈ {{0..{_less(k)}}}"
        for bar in ("X̄", "Z̄")
        if k != "0"
    ]
    every = f"i ∈ {{0..{_less(number)}}}"
    return program(
        f"def {name or code.title + 'Checks'}{head} (q : {block}) : (q : {block}, s : 𝔹^({number}))\n"
        f"  ⊨ {', '.join([*kept, f'S[i](q) ↦ (−1)^s[i] | {every}'])} ≔\n"
        f"  for {every} {{ s[i] ← M(S[i](q)) }} ;\n  return q, s",
        **({} if sizes else {code.title: _for_every_size(code)}),
    )


CHECKS = {
    "Surface": ("(d² − 1)/2", "(d² − 1)/2"),
    "SurfaceRectangle": ("(a − 1)·(b + 1)/2", "(a + 1)·(b − 1)/2"),
    "Toric": ("d²", "d²"),
    "ToricRectangle": ("a·b", "a·b"),
    "Planar": ("d·(d − 1)", "d·(d − 1)"),
    "Color": ("3·(d² − 1)/8", "3·(d² − 1)/8"),
    "PlanarRectangle": ("(a − 1)·b", "a·(b − 1)"),
}
"""The number of X checks and of Z checks of these codes, for every size. The X checks come first. A surface code with an even
number of rows and of columns has one X check more than Z checks, and then these are no whole numbers.
"""
EVEN = {"Surface": ("d²/2", "d²/2 − 1")}
"""The same for even d."""


def memory_program(
    round: Program,
    basis: str = "Z",
    *,
    name: str = "Memory",
    tick: bool = True,
    even: bool = False,
    detectors: str = "XZ",
    apart: str = "",
    turned: str = "",
    begin: Program | None = None,
) -> Program:
    """A whole memory experiment as one program: all qubits are prepared, n rounds follow, and all qubits are measured.

    .. code-block:: python

        Memory = memory_program(SurfaceRound)
        print(Memory.text)                # Memory (d n : ℕ) (x : 𝔹)
        Memory(3, 9).trial()              # d = 3 and 9 rounds, for logical_error_rate and Test

    A bit x goes into the code, and a bit L comes out. The first line of the specification says that they are equal:
    ``(−1)^x ↦ (−1)^L``. With the basis Z, the qubits begin in |0⟩, X̄ is applied if x is 1, and L is the value of Z̄, from
    the results of all qubits in the basis Z. With the basis X, the qubits begin in |+⟩, Z̄ is applied if x is 1, and L is the
    value of X̄, from their results in the basis X. All other lines begin with ``1 ↦`` and are detectors. In the first
    round, only the checks of the same basis have one, because the others are random.

    The preparation and the last measurements are parts of the program. So they have noise, too, and the proof is about this
    size and this number of rounds, ends included. `Program.memory` is the other way: every number of rounds, ends perfect.

    Args:
        round: A round that measures all checks of one block, such as `SurfaceRound`, without a value for its size. It gives the
            block and then a bit for each check.
        basis: "Z" or "X".
        name: The name of the program.
        tick: Whether the ancillas are prepared for the next round in a time step of its own. If not, they are measured and
            prepared in one time step, as in the circuits that Stim makes.
        even: Whether the program is for even d, if the round is one of the rotated surface code. One program cannot be for
            both, because this code has d²/2 X checks for even d and (d² − 1)/2 for odd d.
        detectors: Which checks have lines, and so detectors: "XZ", or only those of the basis. The other checks are measured, too.
        apart: "start" if the qubits of the code are prepared in a time step before the ancillas, and not together with them. "end" if they
            are measured in a step after the ancillas. "start end" for both.
        turned: For a machine that prepares and measures only in Z. "start" if the qubits of the code are prepared apart from the ancillas,
            with a time step for H gates in between. "end" if they are measured apart, with such a step before. "start end" for both.
            For the basis Z, all qubits wait in these steps.
        begin: A program that takes one qubit, in any state, and prepares the block around it: the injection of a state. The qubit begins in
            |0⟩, or in |+⟩ for the basis X. The lines ``1 ↦ S[i](q)`` of this program say which checks are known in the first round, and its
            line ``Z(a) ↦ …`` (or X) which results L is the sum of. Its block can be of another code than that of the round if the checks are
            the same, so that Z̄ and X̄ can be where the qubit is. With the line ``Z(a) ↦ Z̄(q)``, there is one proof for every number of rounds.

    Raises:
        ValueError: If the round takes or gives more than this, if a check has X and Z, if the size is open and nothing says
            which checks have X for every size, or if `begin` has no line about its qubit.
    """
    if basis not in ("X", "Z"):
        raise ValueError(f"basis={basis!r}: it is 'X' or 'Z'")
    if detectors not in ("XZ", basis):
        raise ValueError(
            f"detectors={detectors!r}: it is 'XZ', or {basis!r} for the checks of the basis"
        )
    of = round.definition
    sizes = [n for t in of.parameters if t.type.name == "ℕ" for n in t.names]
    blocks = [t for t in of.parameters if t.type.name != "ℕ"]
    gives = [t.type for t in of.outputs]
    checks = [f for f in of.flows if str(f).startswith("S[") and f.over]
    if (
        [len(t.names) for t in blocks] != [1]
        or [gives[0], len(gives)] != [blocks[0].type, 2]
        or gives[1].name != "𝔹"
        or not checks
    ):
        raise ValueError(
            f"{round.title} is no round for this: it has to take one block, and to give the block and a bit for each check"
        )
    if round.numbers:
        raise ValueError(f"give {round.title} without a size: the program that you get takes it")
    if both := {"n", "x"} & {*sizes}:
        raise ValueError(f"{listed(sorted(both))} is a name of the memory, and not of a size")
    block = blocks[0].type
    code: Code = round.library[block.name]
    library = {n: v for n, v in round.library.items() if n not in LIBRARY}
    if begin is not None:
        library |= {**begin.library, begin.definition.name: begin}
        of, block = _on(of, block, begin, sizes)
        blocks = [t for t in of.parameters if t.type.name != "ℕ"]
    if sizes:
        n, k = str(code.claimed.size.n), str(code.claimed.size.k)
    else:  # a code for one size, such as Surface(4)
        code = code(*(whole(e, {}) for e in block.arguments))
        n, k = str(code.sheet.n), str(code.sheet.k)
    last = str(checks[0].over[0].last)
    runs = _runs(code, basis, last, bool(sizes), even)

    given = "".join(f"{s}, " for s in sizes)
    head = f" ({' '.join(sizes)} : ℕ)" if sizes else ""
    flip, bar, ket = ("X̄", "Z̄", "|0⟩") if basis == "Z" else ("Z̄", "X̄", "|+⟩")
    one = k == "1"
    a, several = ("", "") if one else ("[k]", f" | k ∈ {{0..{_less(k)}}}")
    bits_ = "𝔹" if one else f"𝔹^{k}"
    each = "{}" if one else f"for k ∈ {{{{0..{_less(k)}}}}} {{{{ {{}} }}}}"
    number = gives[1].size
    open_ = replace(
        of,
        name="Round",
        parameters=tuple(
            replace(t, type=replace(t.type, signs="?")) if t in blocks else t for t in of.parameters
        ),
        results=_with_signs(of.results, block, of.outputs[1].names[0]),
    )
    first = [f"S[i](q) | i ∈ {{{r.first}..{r.last}}}" for r in runs]
    known = [f"1 ↦ (−1)^s[0, i] | i ∈ {{{r.first}..{r.last}}}" for r in runs]
    last_bit = each.format(f"L{a} ← {block}.{bar}{a}(m)")
    made_ = first
    if begin is not None:
        made_, sum_ = _begun(begin, basis)
        known = [re.sub(r"^S\[(.+)\]\(\w+\)", r"1 ↦ (−1)^s[0, \1]", line) for line in made_]
        last_bit = sum_ or last_bit
    lines = [
        f"(−1)^x{a} ↦ (−1)^L{a}{several}",
        *known,
        *(
            f"1 ↦ (−1)^(s[r − 1, i] ⊕ s[r, i]) | r ∈ {{1..n − 1}}, i ∈ {{{some}}}"
            for some in (
                [f"0..{last}"] if detectors == "XZ" else [f"{r.first}..{r.last}" for r in runs]
            )
        ),
        *(f"1 ↦ (−1)^e[i] | i ∈ {{{r.begin}..{r.end}}}" for r in runs),
    ]
    ends = [
        f"for i ∈ {{{r.begin}..{r.end}}} {{ e[i] ← s[n − 1, i{r.shift}] ⊕ {block}.S[i{r.shift}](m) }} ;"
        for r in runs
    ]
    for option, sides in ("apart", apart), ("turned", turned):
        if {*sides.split()} - {"start", "end"}:
            raise ValueError(f"{option}={sides!r}: it is 'start', 'end' or 'start end'")
    between = "tick ; " if tick else ""
    alone = ["tick ;\n  " if side in apart.split() else "" for side in ("start", "end")]
    start, first_step = "Zero" if basis == "Z" else "Plus", f"q[j] ← {ket}"
    every, letter, turn = f"j ∈ {{0..{_less(n)}}}", basis, ""
    if "start" in turned:
        alone[0] = "tick ;\n  " if basis == "X" else "tick ;\n  tick ;\n  "
        if basis == "X":
            first_step, turn = "q[j] ← |0⟩", f" ; tick ; for {every} {{ H(q[j]) }}"
    if "end" in turned:
        alone[1] = "tick ;\n  tick ;\n  "
        if basis == "X":
            alone[1], letter = f"tick ;\n  for {every} {{ H(q[j]) }} ;\n  tick ;\n  ", "Z"
    prepared = f"q ← {start}" + (f"({', '.join(sizes)})" if sizes else "")
    alone_ = f"""
def {start}{head} : (q : {replace(block, signs="?")})
  ⊨ 1 ↦ {bar}{a}(q){several}, {", ".join(f"1 ↦ {s}" for s in first)} ≔
  for {every} {{ {first_step} }}{turn} ; return q
"""
    if begin is not None:
        prepared, alone_ = f"a ← {ket} ;\n  q ← {begin.definition.name}({given}a)", ""
    pieces = f"""{alone_}
def {name}Start{head} (x : {bits_}) : (q : {replace(block, signs="?")})
  ⊨ (−1)^x{a} ↦ {bar}{a}(q){several}, {", ".join(f"1 ↦ {s}" for s in made_)} ≔
  {prepared} ;
  {each.format(f"{flip}{a}(q)^x{a}")} ;
  {alone[0]}return q

def {name}End{head} (q : {replace(block, signs="?")}) : (L : {bits_}, c : 𝔹^({runs[-1].total}))
  ⊨ {bar}{a}(q) ↦ (−1)^L{a}{several}, {", ".join(f"S[i{r.shift}](q) ↦ (−1)^c[i] | i ∈ {{{r.begin}..{r.end}}}" for r in runs)} ≔
  {alone[1]}m ← ⟨M({letter}(q[j])) | {every}⟩ ;
  {(chr(10) + "  ").join(f"for i ∈ {{{r.begin}..{r.end}}} {{ c[i] ← {block}.S[i{r.shift}](m) }} ;" for r in runs)}
  {last_bit} ;
  return L, c
"""
    if of_sum := begin is not None and bool(
        sum_
    ):  # L is not that of a logical operator, so there is no invariant about it
        pieces = ""
    text = f"""
{open_}
{pieces}
def {name}{f" ({' '.join([*sizes, 'n'])} : ℕ)"} (x : {bits_}) : (L : {bits_}, s : 𝔹^(n × ({number})), e : 𝔹^({runs[-1].total}))
  ⊨ {("," + chr(10) + "    ").join(lines)} ≔
  {prepared} ;
  {each.format(f"{flip}{a}(q)^x{a}")} ;
  {alone[0]}q, s[0] ← Round({given}q) ;
  for r ∈ {{1..n − 1}} {{ {between}q, s[r] ← Round({given}q) }} ;
  {alone[1]}m ← ⟨M({letter}(q[j])) | {every}⟩ ;
  {(chr(10) + "  ").join(ends)}
  {last_bit} ;
  return L, s, e
"""
    made = program(text, **library)
    if of_sum:
        return made
    start_, round_, finish = (made.library[n] for n in (f"{name}Start", "Round", f"{name}End"))
    parts = Parts(start_, round_, finish, X=basis == "X", every=detectors == "XZ", between=tick)
    return Memory(made.definition, made.library, parts=parts)


def _on(of: Def, block: Type, begin: Program, sizes: list[str]) -> tuple[Def, Type]:
    """The round for the block that `begin` gives. Its code has the same checks, but maybe other logical operators."""
    (gives,) = begin.definition.outputs
    own = replace(gives.type, signs="")
    if own == block:
        return of, block
    some = dict.fromkeys(sizes, 3)
    one, two = (
        library[t.name](*(whole(e, some) for e in t.arguments)).sheet.checks
        for t, library in ((own, begin.library), (block, {**LIBRARY, **begin.library}))
    )
    if one != two:
        raise ValueError(f"{own} has other checks than {block}, for which the round is")
    return replace(
        of,
        parameters=tuple(replace(t, type=own) if t.type == block else t for t in of.parameters),
        results=tuple(replace(t, type=own) if t.type == block else t for t in of.results),
    ), own


def _begun(begin: Program, basis: str) -> tuple[list[str], str]:
    """What `begin` says about the checks, and how L is found from the results m of all qubits, or "" if it is the first logical qubit."""
    known, last_bit = list[str](), None
    for line in map(str, begin.definition.flows):
        if re.fullmatch(r"1 ↦ S\[(.+)\]\(\w+\)( \| .+)?", line):
            known.append(line.removeprefix("1 ↦ "))
        elif re.fullmatch(rf"{basis}\(\w+\) ↦ {basis}̄\(\w+\)", line):
            last_bit = ""
        elif found := re.fullmatch(
            rf"{basis}\(\w+\) ↦ ∏ (\w+) ∈ {{0..(.+)}}, {basis}\(\w+\[(.+)\]\)", line
        ):
            j, end, place = found.groups()
            last_bit = f"u[0] ← 0 ; for {j} ∈ {{0..{end}}} {{ u[{j} + 1] ← u[{j}] ⊕ m[{place}] }} ; L ← u[{end} + 1]"
    if last_bit is None:
        raise ValueError(
            f"{begin.title} needs the line {basis}(a) ↦ {basis}̄(q), or {basis}(a) ↦ ∏ j ∈ {{0..d − 1}}, {basis}(q[…])"
        )
    return known, last_bit


@dataclass(frozen=True)
class _Run:
    """Checks of one kind that follow each other: those from `first` to `last`, which are `begin` to `end` among all of
    their kind.
    """

    first: str
    last: str
    begin: str
    end: str
    shift: str  # from the second number to the first one
    total: str  # how many of this kind there are up to here


def _less(number: str) -> str:
    """One less than a number that is a text."""
    if number.isdigit():
        return str(int(number) - 1)
    return f"{number.removesuffix(' − 1')} − {1 + number.endswith(' − 1')}"


def _runs(code: Code, basis: str, last: str, open_: bool, even: bool) -> list[_Run]:
    """The checks that have only the letter `basis`."""
    if even and not (open_ and code.title in EVEN):
        raise ValueError(
            f"even=True is for the rounds of the rotated surface code, and not for {code.title}"
        )
    if open_:
        if code.title not in CHECKS:
            raise ValueError(
                f"it is not known for every size which checks of {code.title} have X: use a round for one size"
            )
        x, z = (EVEN if even else CHECKS)[code.title]
        if basis == "X":
            return [_Run("0", _less(x), "0", _less(x), "", x)]
        return [_Run(x, last, "0", _less(z), f" + {x}", z)]
    words = code.sheet.checks
    if any(w.x and w.z for w in words):
        raise ValueError(f"a check of {code.name} has X and Z: write its memory as a text")
    own = [i for i, w in enumerate(words) if (w.x if basis == "X" else w.z)]
    found, done = list[_Run](), 0
    for _, some in groupby(enumerate(own), lambda pair: pair[1] - pair[0]):
        run = [i for _, i in some]
        shift, end = run[0] - done, done + len(run)
        found.append(
            _Run(
                first=str(run[0]),
                last=str(run[-1]),
                begin=str(done),
                end=str(end - 1),
                shift=f" + {shift}" if shift else "",
                total=str(end),
            )
        )
        done = end
    if not found:
        raise ValueError(f"{code.name} has no check with {basis}")
    return found


def _with_signs(results: tuple[Typed, ...], block: Type, signs: str) -> tuple[Typed, ...]:
    """The results of a round, where the type of the block says what its checks are."""
    return tuple(
        replace(t, type=replace(block, signs=signs)) if t.type == block else t for t in results
    )


__all__ = [
    "ColorRound",
    "PlanarRectangleRound",
    "PlanarRound",
    "StabilityPatchRound",
    "SurfaceRectangleRound",
    "SurfaceRectangleRoundCZ",
    "SurfaceRound",
    "SurfaceRoundCZ",
    "SurfaceRoundH",
    "ToricRectangleRound",
    "ToricRound",
    "bicycle_round",
    "checks_round",
    "direct_round",
    "memory_program",
]
