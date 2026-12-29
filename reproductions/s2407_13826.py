"""Every check of the surface code is read out by two ancillas (Derks et al. 2025), next to the
usual circuit with one.

A CX gate between the two ancillas copies the value of the check, and both are measured. So a wrong
readout is noticed in the same round, and it takes twice as many of them to hide a data error. This
costs qubits and a time step, and pays off if the readout is much noisier than the gates. The paper
compares memory experiments with d rounds, and stability experiments on a d x d patch with d rounds.

Each experiment is one program in LogicalQ, from the preparation of the data qubits to their
measurement. Two details are not in the paper, but in the published circuits, whose error models
are those of these programs. After the first round the ancillas are reset twice, so the data qubits
wait for two more time steps. And at the end the data are compared with the last readout of the
first ancilla in a memory experiment, but of the second one in a stability experiment.

Measured again: the stability experiments with noisy measurements, and both experiments with SI1000
noise.
"""

from functools import lru_cache

from compare import Item, Study
from noises import noise_of

from scalerqec.logicalq import Trial, program

PAPER = "2407.13826"
MEMORY = program("""
    -- x and z are the first ancilla of each check, and u and v the second one. The results are s and t.

    def One (d : ℕ) (q : Surface(d)[?]) : (q : Surface(d)[s], s : 𝔹^(d² − 1))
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

    def Two (d : ℕ) (q : Surface(d)[?]) : (q : Surface(d)[s], s t : 𝔹^(d² − 1))
      ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {0..d² − 2}, 1 ↦ (−1)^(s[i] ⊕ t[i]) | i ∈ {0..d² − 2} ≔
      for r ∈ {1..d − 1}, c ∈ {0..d} with (r + c) % 2 = 1 { x[r, c] ← |0⟩ ; u[r, c] ← |0⟩ } ;
      for r ∈ {0..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { z[r, c] ← |0⟩ ; v[r, c] ← |0⟩ } ;
      tick ;
      for r ∈ {1..d − 1}, c ∈ {0..d} with (r + c) % 2 = 1 { H(x[r, c]) ; H(u[r, c]) } ;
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
      for r ∈ {1..d − 1}, c ∈ {0..d} with (r + c) % 2 = 1 { CX(u[r, c], x[r, c]) } ;
      for r ∈ {0..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CX(z[r, c], v[r, c]) } ;
      tick ;
      for r ∈ {1..d − 1}, c ∈ {0..d} with (r + c) % 2 = 1 { H(x[r, c]) ; H(u[r, c]) } ;
      tick ;
      s ← ⟨M(Z(x[r, c])) | r ∈ {1..d − 1}, c ∈ {0..d} with (r + c) % 2 = 1,
           M(Z(z[r, c])) | r ∈ {0..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0⟩ ;
      t ← ⟨M(Z(u[r, c])) | r ∈ {1..d − 1}, c ∈ {0..d} with (r + c) % 2 = 1,
           M(Z(v[r, c])) | r ∈ {0..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0⟩ ;
      return q, s, t

    def Zero (d : ℕ) : (q : Surface(d)[?]) ⊨ 1 ↦ Z̄(q), 1 ↦ S[i](q) | i ∈ {(d² − 1)/2..d² − 2} ≔
      for j ∈ {0..d² − 1} { q[j] ← |0⟩ } ; return q

    def WithOne (d n : ℕ) (x : 𝔹) : (L : 𝔹, s : 𝔹^(n × (d² − 1)), e : 𝔹^((d² − 1)/2))
      ⊨ (−1)^x ↦ (−1)^L,
        1 ↦ (−1)^s[0, i] | i ∈ {(d² − 1)/2..d² − 2},
        1 ↦ (−1)^(s[r − 1, i] ⊕ s[r, i]) | r ∈ {1..n − 1}, i ∈ {0..d² − 2},
        1 ↦ (−1)^e[i] | i ∈ {0..(d² − 1)/2 − 1} ≔
      q ← Zero(d) ;
      X̄(q)^x ;
      q, s[0] ← One(d, q) ;
      tick ; tick ;
      for r ∈ {1..n − 1} { tick ; q, s[r] ← One(d, q) } ;
      m ← ⟨M(Z(q[j])) | j ∈ {0..d² − 1}⟩ ;
      for i ∈ {0..(d² − 1)/2 − 1} { e[i] ← s[n − 1, i + (d² − 1)/2] ⊕ Surface(d).S[i + (d² − 1)/2](m) } ;
      L ← Surface(d).Z̄(m) ;
      return L, s, e

    -- For the data qubits, the second reset of the ancillas is a time step in which other qubits are reset. One qubit w is enough.

    def WithTwo (d n : ℕ) (x : 𝔹) : (L : 𝔹, s t : 𝔹^(n × (d² − 1)), e : 𝔹^((d² − 1)/2))
      ⊨ (−1)^x ↦ (−1)^L,
        1 ↦ (−1)^s[0, i] | i ∈ {(d² − 1)/2..d² − 2},
        1 ↦ (−1)^(s[r, i] ⊕ t[r, i]) | r ∈ {0..n − 1}, i ∈ {0..d² − 2},
        1 ↦ (−1)^(t[r − 1, i] ⊕ s[r, i]) | r ∈ {1..n − 1}, i ∈ {0..d² − 2},
        1 ↦ (−1)^e[i] | i ∈ {0..(d² − 1)/2 − 1} ≔
      q ← Zero(d) ;
      X̄(q)^x ;
      q, s[0], t[0] ← Two(d, q) ;
      tick ; w ← |0⟩ ; tick ;
      for r ∈ {1..n − 1} { tick ; q, s[r], t[r] ← Two(d, q) } ;
      m ← ⟨M(Z(q[j])) | j ∈ {0..d² − 1}⟩ ;
      for i ∈ {0..(d² − 1)/2 − 1} { e[i] ← s[n − 1, i + (d² − 1)/2] ⊕ Surface(d).S[i + (d² − 1)/2](m) } ;
      L ← Surface(d).Z̄(m) ;
      return L, s, t, e
""")
STABILITY = program("""
    -- A patch with X checks on all four sides, for even d. The product of all of them is 1. The Z checks are inside.

    code Patch (d : ℕ) ⊨ ⟦d², 0⟧, weight ≤ 4, CSS ≔
      ⟨∏ i ∈ {r − 1..r} with 0 ≤ i ≤ d − 1, ∏ j ∈ {c − 1..c} with 0 ≤ j ≤ d − 1, X[d·i + j]
         | r ∈ {0..d}, c ∈ {0..d} with (r + c) % 2 = 1,
       ∏ i ∈ {r − 1..r}, ∏ j ∈ {c − 1..c}, Z[d·i + j]
         | r ∈ {1..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0⟩

    def One (d : ℕ) (q : Patch(d)[?]) : (q : Patch(d)[s], s : 𝔹^(d² + 1))
      ⊨ S[i](q) ↦ (−1)^s[i] | i ∈ {0..d²} ≔
      for r ∈ {0..d}, c ∈ {0..d} with (r + c) % 2 = 1 { x[r, c] ← |0⟩ } ;
      for r ∈ {1..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { z[r, c] ← |0⟩ } ;
      tick ;
      for r ∈ {0..d}, c ∈ {0..d} with (r + c) % 2 = 1 { H(x[r, c]) } ;
      tick ;
      for r ∈ {0..d − 1}, c ∈ {0..d − 1} with (r + c) % 2 = 1 { CX(x[r, c], q[d·r + c]) } ;
      for r ∈ {1..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CX(q[d·r + c], z[r, c]) } ;
      tick ;
      for r ∈ {0..d − 1}, c ∈ {1..d} with (r + c) % 2 = 1 { CX(x[r, c], q[d·r + c − 1]) } ;
      for r ∈ {1..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CX(q[d·(r − 1) + c], z[r, c]) } ;
      tick ;
      for r ∈ {1..d}, c ∈ {0..d − 1} with (r + c) % 2 = 1 { CX(x[r, c], q[d·(r − 1) + c]) } ;
      for r ∈ {1..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CX(q[d·r + c − 1], z[r, c]) } ;
      tick ;
      for r ∈ {1..d}, c ∈ {1..d} with (r + c) % 2 = 1 { CX(x[r, c], q[d·(r − 1) + c − 1]) } ;
      for r ∈ {1..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CX(q[d·(r − 1) + c − 1], z[r, c]) } ;
      tick ;
      for r ∈ {0..d}, c ∈ {0..d} with (r + c) % 2 = 1 { H(x[r, c]) } ;
      tick ;
      s ← ⟨M(Z(x[r, c])) | r ∈ {0..d}, c ∈ {0..d} with (r + c) % 2 = 1,
           M(Z(z[r, c])) | r ∈ {1..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0⟩ ;
      return q, s

    def Two (d : ℕ) (q : Patch(d)[?]) : (q : Patch(d)[s], s t : 𝔹^(d² + 1))
      ⊨ S[i](q) ↦ (−1)^s[i] | i ∈ {0..d²}, 1 ↦ (−1)^(s[i] ⊕ t[i]) | i ∈ {0..d²} ≔
      for r ∈ {0..d}, c ∈ {0..d} with (r + c) % 2 = 1 { x[r, c] ← |0⟩ ; u[r, c] ← |0⟩ } ;
      for r ∈ {1..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { z[r, c] ← |0⟩ ; v[r, c] ← |0⟩ } ;
      tick ;
      for r ∈ {0..d}, c ∈ {0..d} with (r + c) % 2 = 1 { H(x[r, c]) ; H(u[r, c]) } ;
      tick ;
      for r ∈ {0..d − 1}, c ∈ {0..d − 1} with (r + c) % 2 = 1 { CX(x[r, c], q[d·r + c]) } ;
      for r ∈ {1..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CX(q[d·r + c], z[r, c]) } ;
      tick ;
      for r ∈ {0..d − 1}, c ∈ {1..d} with (r + c) % 2 = 1 { CX(x[r, c], q[d·r + c − 1]) } ;
      for r ∈ {1..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CX(q[d·(r − 1) + c], z[r, c]) } ;
      tick ;
      for r ∈ {1..d}, c ∈ {0..d − 1} with (r + c) % 2 = 1 { CX(x[r, c], q[d·(r − 1) + c]) } ;
      for r ∈ {1..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CX(q[d·r + c − 1], z[r, c]) } ;
      tick ;
      for r ∈ {1..d}, c ∈ {1..d} with (r + c) % 2 = 1 { CX(x[r, c], q[d·(r − 1) + c − 1]) } ;
      for r ∈ {1..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CX(q[d·(r − 1) + c − 1], z[r, c]) } ;
      tick ;
      for r ∈ {0..d}, c ∈ {0..d} with (r + c) % 2 = 1 { CX(u[r, c], x[r, c]) } ;
      for r ∈ {1..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0 { CX(z[r, c], v[r, c]) } ;
      tick ;
      for r ∈ {0..d}, c ∈ {0..d} with (r + c) % 2 = 1 { H(x[r, c]) ; H(u[r, c]) } ;
      tick ;
      s ← ⟨M(Z(x[r, c])) | r ∈ {0..d}, c ∈ {0..d} with (r + c) % 2 = 1,
           M(Z(z[r, c])) | r ∈ {1..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0⟩ ;
      t ← ⟨M(Z(u[r, c])) | r ∈ {0..d}, c ∈ {0..d} with (r + c) % 2 = 1,
           M(Z(v[r, c])) | r ∈ {1..d − 1}, c ∈ {1..d − 1} with (r + c) % 2 = 0⟩ ;
      return q, s, t

    def Zero (d : ℕ) : (q : Patch(d)[?]) ⊨ 1 ↦ S[i](q) | i ∈ {d·(d + 2)/2..d²} ≔
      for j ∈ {0..d² − 1} { q[j] ← |0⟩ } ; return q

    -- L is the sum of the results of all X checks in the last round. Each of them is random, and L is 0.

    def WithOne (d n : ℕ) : (L : 𝔹, s : 𝔹^(n × (d² + 1)), e : 𝔹^(d²/2 − d + 1))
      ⊨ 1 ↦ (−1)^L,
        1 ↦ (−1)^s[0, i] | i ∈ {d·(d + 2)/2..d²},
        1 ↦ (−1)^(s[r − 1, i] ⊕ s[r, i]) | r ∈ {1..n − 1}, i ∈ {0..d²},
        1 ↦ (−1)^e[i] | i ∈ {0..d²/2 − d} ≔
      q ← Zero(d) ;
      q, s[0] ← One(d, q) ;
      tick ; tick ;
      for r ∈ {1..n − 1} { tick ; q, s[r] ← One(d, q) } ;
      m ← ⟨M(Z(q[j])) | j ∈ {0..d² − 1}⟩ ;
      for i ∈ {0..d²/2 − d} { e[i] ← s[n − 1, i + d·(d + 2)/2] ⊕ Patch(d).S[i + d·(d + 2)/2](m) } ;
      sum[0] ← 0 ;
      for i ∈ {0..d·(d + 2)/2 − 1} { sum[i + 1] ← sum[i] ⊕ s[n − 1, i] } ;
      L ← sum[d·(d + 2)/2] ;
      return L, s, e

    def WithTwo (d n : ℕ) : (L : 𝔹, s t : 𝔹^(n × (d² + 1)), e : 𝔹^(d²/2 − d + 1))
      ⊨ 1 ↦ (−1)^L,
        1 ↦ (−1)^s[0, i] | i ∈ {d·(d + 2)/2..d²},
        1 ↦ (−1)^(s[r, i] ⊕ t[r, i]) | r ∈ {0..n − 1}, i ∈ {0..d²},
        1 ↦ (−1)^(t[r − 1, i] ⊕ s[r, i]) | r ∈ {1..n − 1}, i ∈ {0..d²},
        1 ↦ (−1)^e[i] | i ∈ {0..d²/2 − d} ≔
      q ← Zero(d) ;
      q, s[0], t[0] ← Two(d, q) ;
      tick ; w ← |0⟩ ; tick ;
      for r ∈ {1..n − 1} { tick ; q, s[r], t[r] ← Two(d, q) } ;
      m ← ⟨M(Z(q[j])) | j ∈ {0..d² − 1}⟩ ;
      for i ∈ {0..d²/2 − d} { e[i] ← t[n − 1, i + d·(d + 2)/2] ⊕ Patch(d).S[i + d·(d + 2)/2](m) } ;
      sum[0] ← 0 ;
      for i ∈ {0..d·(d + 2)/2 − 1} { sum[i + 1] ← sum[i] ⊕ s[n − 1, i] } ;
      L ← sum[d·(d + 2)/2] ;
      return L, s, t, e
""")


@lru_cache(maxsize=16)
def program_of(experiment, ancillas, d):
    texts = MEMORY if experiment == "memory" else STABILITY
    return texts.library["WithOne" if ancillas == 1 else "WithTwo"](d, d)


def two_readouts(experiment, ancillas, d) -> Trial:
    """A memory experiment for logical Z, or a stability experiment for the product of all X checks."""
    tested = ["L"] if experiment == "stability" else None
    return program_of(experiment, ancillas, d).trial(observables=tested, unproved=True)


def biased(p, bias):
    """All operations fail with probability p, also waiting for a time step, but measurements are
    `bias` times as noisy.
    """
    return noise_of(PAPER, "SDMB")(p=p, η=bias)


def superconducting(p):
    return noise_of(PAPER, "SI")(p=p)


study = Study(
    paper=PAPER,
    title="Designing fault-tolerant circuits using detector error models",
    authors="P.-J. H. S. Derks, A. Townsend-Teague, A. G. Burchards, J. Eisert",
    journal="Quantum 9, 1905 (2025)",
    others=1,
    items=[
        Item(
            "Stability, noisy measurements",
            build=two_readouts,
            noise=biased,
            decoder="pymatching",
        ),
        Item("SI1000 noise", build=two_readouts, noise=superconducting, decoder="pymatching"),
    ],
)
