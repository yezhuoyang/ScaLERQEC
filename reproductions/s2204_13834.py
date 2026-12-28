"""The memory experiments with which "Stability experiments" are compared (Gidney 2022), also with
different noise for measurements and gates.

They are the usual ones on the rotated surface code, with CZ and H gates. Reset, the four gates of a
check, the layers of H gates between them, and measurement have time steps of their own. The
experiment of the title is on a patch with Z checks on all four sides: the product of all Z checks is
+1, so the sum of their first results is known.

Each experiment is one program in LogicalQ, with the preparation of the data qubits and their
measurement at the end. The noise acts on these steps, too. The error models agree with those of the
published circuits, mechanism by mechanism.

Measurements and resets fail with probability pm. All gates, and all qubits that wait during a time
step, are depolarized with probability pd. In most figures both are p.
"""

from functools import lru_cache

from compare import Item, Study
from noises import noise_of

from scalerqec.logicalq import Trial, program
from scalerqec.logicalq.rounds import memory_program

PAPER = "2204.13834"

ROUND = program("""
    -- X = H Z H, and two H one after the other are left out. A check inside has its H before the first gate and after the last
    -- one. The checks on two qubits begin or end in the middle.

    def Round (d : ℕ) (q : Surface(d)) : (q : Surface(d), s : 𝔹^(d² − 1))
      ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {0..d² − 2} ≔
      for r ∈ {1..d − 1}, c ∈ {0..d} with (r + c) % 2 = 1 { x[r, c] ← |0⟩ } ;
      for r ∈ {0..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { z[r, c] ← |0⟩ } ;
      tick ;
      for r ∈ {1..d − 1}, c ∈ {0..d − 1} with (r + c) % 2 = 1 { H(x[r, c]) } ;
      for r ∈ {0..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { H(z[r, c]) } ;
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
      for r ∈ {1..d − 1}, c ∈ {0..d} with (r + c) % 2 = 1 ∧ c % d = 0 { H(x[r, c]) } ;
      for r ∈ {0..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0 ∧ r % d = 0 { H(z[r, c]) } ;
      tick ;
      for r ∈ {1..d − 1}, c ∈ {1..d} with (r + c) % 2 = 1 { CZ(x[r, c], q[d·r + c − 1]) } ;
      for r ∈ {1..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CZ(z[r, c], q[d·(r − 1) + c]) } ;
      tick ;
      H(q) ;
      tick ;
      for r ∈ {1..d − 1}, c ∈ {1..d} with (r + c) % 2 = 1 { CZ(x[r, c], q[d·(r − 1) + c − 1]) } ;
      for r ∈ {1..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CZ(z[r, c], q[d·(r − 1) + c − 1]) } ;
      tick ;
      for r ∈ {1..d − 1}, c ∈ {1..d} with (r + c) % 2 = 1 { H(x[r, c]) } ;
      for r ∈ {1..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { H(z[r, c]) } ;
      for r ∈ {0..d − 1}, c ∈ {0..d − 1} with (r + c) % 2 = 1 { H(q[d·r + c]) } ;
      tick ;
      s ← ⟨M(Z(x[r, c])) | r ∈ {1..d − 1}, c ∈ {0..d} with (r + c) % 2 = 1,
           M(Z(z[r, c])) | r ∈ {0..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0⟩ ;
      return q, s
""")

MEMORY = memory_program(ROUND, "X")

STABILITY = program("""
    -- The checks of the patch, with the same steps. d is even. There are ((d − 1)² + 1)/2 X checks, and then the Z checks.

    def Round (d : ℕ) (q : StabilityPatch(d, d)[?]) : (q : StabilityPatch(d, d)[s], s : 𝔹^(d² + 1))
      ⊨ S[i](q) ↦ (−1)^s[i] | i ∈ {0..d²} ≔
      for r ∈ {1..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { x[r, c] ← |0⟩ } ;
      for r ∈ {0..d}, c ∈ {0..d} with (r + c) % 2 = 1 { z[r, c] ← |0⟩ } ;
      tick ;
      for r ∈ {1..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { H(x[r, c]) } ;
      for r ∈ {0..d − 1}, c ∈ {0..d − 1} with (r + c) % 2 = 1 { H(z[r, c]) } ;
      for r ∈ {0..d − 1}, c ∈ {0..d − 1} with (r + c) % 2 = 0 { H(q[d·r + c]) } ;
      tick ;
      for r ∈ {1..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CZ(x[r, c], q[d·r + c]) } ;
      for r ∈ {0..d − 1}, c ∈ {0..d − 1} with (r + c) % 2 = 1 { CZ(z[r, c], q[d·r + c]) } ;
      tick ;
      H(q) ; for r ∈ {0..d − 1} with r % 2 = 1 { H(z[r, d]) } ;
      tick ;
      for r ∈ {1..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CZ(x[r, c], q[d·(r − 1) + c]) } ;
      for r ∈ {0..d − 1}, c ∈ {1..d} with (r + c) % 2 = 1 { CZ(z[r, c], q[d·r + c − 1]) } ;
      tick ;
      for c ∈ {0..d} with c % 2 = 1 { H(z[0, c]) ; H(z[d, c]) } ;
      tick ;
      for r ∈ {1..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CZ(x[r, c], q[d·r + c − 1]) } ;
      for r ∈ {1..d}, c ∈ {0..d − 1} with (r + c) % 2 = 1 { CZ(z[r, c], q[d·(r − 1) + c]) } ;
      tick ;
      H(q) ; for r ∈ {1..d} with r % 2 = 1 { H(z[r, 0]) } ;
      tick ;
      for r ∈ {1..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CZ(x[r, c], q[d·(r − 1) + c − 1]) } ;
      for r ∈ {1..d}, c ∈ {1..d} with (r + c) % 2 = 1 { CZ(z[r, c], q[d·(r − 1) + c − 1]) } ;
      tick ;
      for r ∈ {1..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { H(x[r, c]) } ;
      for r ∈ {1..d}, c ∈ {1..d} with (r + c) % 2 = 1 { H(z[r, c]) } ;
      for r ∈ {0..d − 1}, c ∈ {0..d − 1} with (r + c) % 2 = 0 { H(q[d·r + c]) } ;
      tick ;
      s ← ⟨M(Z(x[r, c])) | r ∈ {1..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0,
           M(Z(z[r, c])) | r ∈ {0..d}, c ∈ {0..d} with (r + c) % 2 = 1⟩ ;
      return q, s

    def Plus (d : ℕ) : (q : StabilityPatch(d, d)[?]) ⊨ 1 ↦ S[i](q) | i ∈ {0..((d − 1)² + 1)/2 − 1} ≔
      for j ∈ {0..d² − 1} { q[j] ← |+⟩ } ; return q

    -- The first Z checks are random. Only their sum L is known: it is 0.

    def Stability (d n : ℕ) : (L : 𝔹, s : 𝔹^(n × (d² + 1)), e : 𝔹^(((d − 1)² + 1)/2))
      ⊨ 1 ↦ (−1)^L,
        1 ↦ (−1)^s[0, i] | i ∈ {0..((d − 1)² + 1)/2 − 1},
        1 ↦ (−1)^(s[r − 1, i] ⊕ s[r, i]) | r ∈ {1..n − 1}, i ∈ {0..d²},
        1 ↦ (−1)^e[i] | i ∈ {0..((d − 1)² + 1)/2 − 1} ≔
      q ← Plus(d) ;
      q, s[0] ← Round(d, q) ;
      for r ∈ {1..n − 1} { tick ; q, s[r] ← Round(d, q) } ;
      m ← ⟨M(X(q[j])) | j ∈ {0..d² − 1}⟩ ;
      for i ∈ {0..((d − 1)² + 1)/2 − 1} { e[i] ← s[n − 1, i] ⊕ StabilityPatch(d, d).S[i](m) } ;
      sum[((d − 1)² + 1)/2] ← 0 ;
      for i ∈ {((d − 1)² + 1)/2..d²} { sum[i + 1] ← sum[i] ⊕ s[0, i] } ;
      L ← sum[d² + 1] ;
      return L, s, e
""")


@lru_cache(maxsize=16)
def program_of(experiment, d, rounds):
    return (STABILITY if experiment == "stability" else MEMORY)(d, rounds)


def build(experiment, d, rounds) -> Trial:
    tested = ["L"] if experiment == "stability" else None
    return program_of(experiment, d, rounds).trial(observables=tested, unproved=True)


def noise(pm, pd):
    return noise_of(PAPER)(u=pd, m=pm)


def memory(d, rounds) -> Trial:
    return build("memory", d, rounds)


INTERNAL = (
    "The paper used an internal decoder of Google, matching with correlations. The matching with "
    "correlations in PyMatching is another "
    "implementation of this idea."
)
study = Study(
    paper=PAPER,
    title="Stability experiments: the overlooked dual of memory experiments",
    authors="C. Gidney",
    journal="Quantum 6, 786 (2022)",
    others=1,
    items=[
        Item(
            "Memory experiment",
            build=memory,
            noise=lambda p: noise(p, p),
            decoder="correlated",
            tolerance=0.2,
            why=INTERNAL,
        ),
        Item(
            "Different noise for measurements and gates",
            build=build,
            noise=noise,
            decoder="correlated",
            tolerance=0.2,
            why=INTERNAL,
        ),
    ],
)
