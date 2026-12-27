"""Matching for the surface code with circuit noise (Higgott et al. 2023).

There are d noisy rounds between two rounds without noise. A measurement and the next reset take one
step together. The article does not say exactly which qubits wait with noise. The published rates
come out if these are the data qubits without a gate, and all data qubits in the d - 1 steps between
two noisy rounds. If ancillas without a gate have this noise as well, there are 2.5 % more failures
for d = 5.

All rounds together are one program in LogicalQ. The logical X operator is tested, between perfect
measurements.
"""

from functools import lru_cache

from compare import Item, Study
from noises import noise_of

from scalerqec.logicalq import Trial, program

PAPER = "2203.04948"
ROUNDS = program("""
    -- The first gates stand in the time step in which the ancillas are prepared, and the last ones in the step in which they are
    -- measured: the data qubits have no noise there. Between two rounds is one step without a gate.

    def Round (d : ℕ) (q : Surface(d)) : (q : Surface(d), s : 𝔹^(d² − 1))
      ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {0..d² − 2} ≔
      for r ∈ {1..d − 1}, c ∈ {0..d} with (r + c) % 2 = 1 { x[r, c] ← |+⟩ } ;
      for r ∈ {0..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { z[r, c] ← |0⟩ } ;
      for r ∈ {1..d − 1}, c ∈ {1..d} with (r + c) % 2 = 1 { CX(x[r, c], q[d·r + c − 1]) } ;
      for r ∈ {0..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CX(q[d·r + c − 1], z[r, c]) } ;
      tick ;
      for r ∈ {1..d − 1}, c ∈ {1..d} with (r + c) % 2 = 1 { CX(x[r, c], q[d·(r − 1) + c − 1]) } ;
      for r ∈ {0..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CX(q[d·r + c], z[r, c]) } ;
      tick ;
      for r ∈ {1..d − 1}, c ∈ {0..d − 1} with (r + c) % 2 = 1 { CX(x[r, c], q[d·r + c]) } ;
      for r ∈ {1..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CX(q[d·(r − 1) + c − 1], z[r, c]) } ;
      tick ;
      for r ∈ {1..d − 1}, c ∈ {0..d − 1} with (r + c) % 2 = 1 { CX(x[r, c], q[d·(r − 1) + c]) } ;
      for r ∈ {1..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CX(q[d·(r − 1) + c], z[r, c]) } ;
      s ← ⟨M(X(x[r, c])) | r ∈ {1..d − 1}, c ∈ {0..d} with (r + c) % 2 = 1,
           M(Z(z[r, c])) | r ∈ {0..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0⟩ ;
      return q, s

    def Rounds (d n : ℕ) (q : Surface(d)) : (q : Surface(d), s : 𝔹^(n × (d² − 1)))
      ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[0, i] | i ∈ {0..d² − 2},
        1 ↦ (−1)^(s[r − 1, i] ⊕ s[r, i]) | r ∈ {1..n − 1}, i ∈ {0..d² − 2} ≔
      q, s[0] ← Round(d, q) ;
      for r ∈ {1..n − 1} { tick ; tick ; q, s[r] ← Round(d, q) } ;
      return q, s
""")


rounds = lru_cache(maxsize=8)(ROUNDS)


def memory(d) -> Trial:
    """The logical X operator is kept for d rounds."""
    return rounds(d, d).trial(observables="X", unproved=True)


def noise(d, p):
    return noise_of(PAPER)(p=p, data=range(d * d))


study = Study(
    paper=PAPER,
    title="Improved decoding of circuit noise and fragile boundaries of tailored surface codes",
    authors="O. Higgott, T. C. Bohdanowicz, A. Kubica, S. T. Flammia, E. T. Campbell",
    journal="Phys. Rev. X 13, 031007 (2023)",
    others=3,
    notes="Chosen after a look at the numbers: which qubits wait with noise. Here they are the data "
    "qubits without a gate, and all data qubits between two rounds. The article does not say it "
    "exactly. If ancillas without a gate have this noise, too, 2.5 % more shots fail for d = 5.",
    items=[
        Item(
            "Surface code, matching",
            build=memory,
            noise=noise,
            decoder="pymatching",
            quick={"d": 5},
        )
    ],
)
