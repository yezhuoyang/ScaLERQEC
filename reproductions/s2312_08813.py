"""New circuits for the color code (Gidney and Jones 2023): the comparisons with codes that matching
can decode.

The paper decodes color codes with Chromobius, which is not part of ScaLERQEC. So here are its other
results: the rotated surface code at p = 0.001 with circuit noise, the surface code and the
repetition code with noisy checks, and the toric color code after the checks of one color are left
out, another color for X than for Z. Then an error flips no more than two checks of each type, and
matching is possible. The paper shows that this helps its decoder, too.

With circuit noise, everything fails with probability p, also waiting, and all ancillas are measured
in one time step and reset in the next. The other experiments last 4 d rounds between perfect
measurements. In each round the qubits are depolarized with probability p = 0.01 and the results of
the checks are wrong with probability p. There a shot fails if any logical operator is wrong, and
with circuit noise the paper has separate numbers for logical X and logical Z.

Every code and every round is a text in LogicalQ. The memory with circuit noise is one program, with
the preparation and the measurement of the data qubits.
"""

from functools import lru_cache

from compare import Item, Study
from noises import noise_of

from scalerqec.logicalq import Trial, code, program
from scalerqec.logicalq.library import Surface
from scalerqec.logicalq.rounds import SurfaceRound, direct_round, memory_program

PAPER = "2312.08813"
# The circuits of the paper are those of the library after a turn by 90°, with the names X and Z exchanged.
MEMORY = {
    basis: lru_cache(maxsize=4)(memory_program(SurfaceRound, other))
    for basis, other in ("XZ", "ZX")
}
REPETITION = code("""
    -- X errors have to flip d qubits to stay unseen. A single Z error is never seen, and the experiment does not ask for it.

    code Repetition (d : ℕ) ⊨ ⟦d, 1, 1⟧, X̄ = ∏ i ∈ {0..d − 1}, X[i], Z̄ = Z[0], weight ≤ 2, CSS ≔
      ⟨Z[i]·Z[i + 1] | i ∈ {0..d − 2}⟩
""")
THINNED = program("""
    -- Hexagons on a torus. d is a multiple of 6. There are 4·d/3 rows of d/2 qubits: the qubit i of the row y is q[y·(d/2) + i], and stands at
    -- x = 2·i or 2·i + 1, so that x + (y + 1)/2 is odd. The hexagon (s, j) has qubits in the rows from 2·s − 1 to 2·s + 2 around x = s % 2 + 2·j,
    -- and x % 3 is its color. The X checks of the color 0 and the Z checks of the color 2 stand at the end: the round leaves them out.

    code ToricColor (d : ℕ)
      ⊨ ⟦2·d²/3, 4, 2·d/3⟧,
        X̄ = ⟨∏ i ∈ {0..d/3 − 1}, X[(2·i + 1)·d]·X[(2·i + 1)·d + d/2],
             (∏ i ∈ {0..d/2 − 1} with i % 3 ≠ 0, X[d + d/2 + i])·(∏ i ∈ {0..d/2 − 1} with i % 3 ≠ 1, X[2·d + i]),
             ∏ i ∈ {0..d/3 − 1}, X[(2·i + 1)·d + 1]·X[(2·i + 1)·d + d/2 + 1],
             (∏ i ∈ {0..d/2 − 1} with i % 3 ≠ 1, X[d + d/2 + i])·(∏ i ∈ {0..d/2 − 1} with i % 3 ≠ 2, X[2·d + i])⟩,
        Z̄ = ⟨(∏ i ∈ {0..d/2 − 1} with i % 3 ≠ 2, Z[d/2 + i])·(∏ i ∈ {0..d/2 − 1} with i % 3 ≠ 1, Z[d + i]),
             ∏ i ∈ {0..d/3 − 1}, Z[(2·i + 1)·d + 1]·Z[(2·i + 1)·d + d/2 + 1],
             (∏ i ∈ {0..d/2 − 1} with i % 3 ≠ 1, Z[d/2 + i])·(∏ i ∈ {0..d/2 − 1} with i % 3 ≠ 0, Z[d + i]),
             ∏ i ∈ {0..d/3 − 1}, Z[(2·i + 1)·d]·Z[(2·i + 1)·d + d/2]⟩,
        weight ≤ 6, CSS ≔
      ⟨X[((s + 2·d/3 − 1) % (2·d/3))·d + d/2 + j]·X[((s + 1) % (2·d/3))·d + j]
         ·(∏ i ∈ {j + s % 2..j + s % 2 + 1}, X[s·d + (i + d/2 − 1) % (d/2)]·X[s·d + d/2 + (i + d/2 − 1) % (d/2)])
         | s ∈ {0..2·d/3 − 1}, j ∈ {0..d/2 − 1} with (s % 2 + 2·j) % 3 ≠ 0,
       Z[((s + 2·d/3 − 1) % (2·d/3))·d + d/2 + j]·Z[((s + 1) % (2·d/3))·d + j]
         ·(∏ i ∈ {j + s % 2..j + s % 2 + 1}, Z[s·d + (i + d/2 − 1) % (d/2)]·Z[s·d + d/2 + (i + d/2 − 1) % (d/2)])
         | s ∈ {0..2·d/3 − 1}, j ∈ {0..d/2 − 1} with (s % 2 + 2·j) % 3 ≠ 2,
       X[((s + 2·d/3 − 1) % (2·d/3))·d + d/2 + j]·X[((s + 1) % (2·d/3))·d + j]
         ·(∏ i ∈ {j + s % 2..j + s % 2 + 1}, X[s·d + (i + d/2 − 1) % (d/2)]·X[s·d + d/2 + (i + d/2 − 1) % (d/2)])
         | s ∈ {0..2·d/3 − 1}, j ∈ {0..d/2 − 1} with (s % 2 + 2·j) % 3 = 0,
       Z[((s + 2·d/3 − 1) % (2·d/3))·d + d/2 + j]·Z[((s + 1) % (2·d/3))·d + j]
         ·(∏ i ∈ {j + s % 2..j + s % 2 + 1}, Z[s·d + (i + d/2 − 1) % (d/2)]·Z[s·d + d/2 + (i + d/2 − 1) % (d/2)])
         | s ∈ {0..2·d/3 − 1}, j ∈ {0..d/2 − 1} with (s % 2 + 2·j) % 3 = 2⟩

    def Thinned (d : ℕ) (q : ToricColor(d)) : (q : ToricColor(d), s : 𝔹^(4·d²/9))
      ⊨ X̄[k](q) ↦ X̄[k](q) | k ∈ {0..3}, Z̄[k](q) ↦ Z̄[k](q) | k ∈ {0..3}, S[i](q) ↦ (−1)^s[i] | i ∈ {0..4·d²/9 − 1} ≔
      for i ∈ {0..4·d²/9 − 1} { s[i] ← M(S[i](q)) } ;
      return q, s
""")


def surface(d, basis) -> Trial:
    """The data qubits are prepared and measured with noise."""
    return MEMORY[basis](d, 4 * d).trial(unproved=True)


def circuit_noise():
    return noise_of(PAPER, "uniform")(p=0.001)


def noisy_checks(code, d) -> Trial:
    if code == "surface":
        return direct_round(Surface(d)).memory(4 * d, unproved=True)
    return direct_round(REPETITION(d)).memory(4 * d, "Z", detectors="Z", unproved=True)


def thinned_color_code(d) -> Trial:
    """The paper has the logical qubits 0 and 1."""
    return THINNED(d).trial(
        4 * d, observables=[0, 1, 4, 5], detectors=range(4 * d * d // 9), unproved=True
    )


def between_rounds():
    return noise_of(PAPER, "between rounds")(p=0.01, q=0.01)


EARLY = (
    "The paper used an early version of the matching with correlations that is now in PyMatching."
)
study = Study(
    paper="2312.08813",
    title="New circuits for an open source color code",
    authors="C. Gidney, C. Jones",
    journal="arXiv:2312.08813 (2023)",
    others=1,
    items=[
        Item(
            "Surface code with circuit noise, plain matching",
            build=surface,
            noise=circuit_noise,
            decoder="pymatching",
        ),
        Item(
            "Surface code with circuit noise, matching with correlations",
            build=surface,
            noise=circuit_noise,
            decoder="correlated",
            tolerance=0.1,
            why=EARLY
            + " At distance 3 and in the basis X, PyMatching 2.4 fails 18 % more often than published, also when it decodes the "
            "published circuit without ScaLERQEC.",
        ),
        Item(
            "Surface code and repetition code with noisy checks",
            build=noisy_checks,
            noise=between_rounds,
            decoder="pymatching",
            tolerance=0.2,
            why="The paper used Chromobius, which does the same as matching for these codes, but less accurately. For the surface code "
            "with circuit noise, the paper has both decoders, and Chromobius fails 7 to 16 % more "
            "often.",
        ),
        Item(
            "Toric color code with fewer checks, plain matching",
            build=thinned_color_code,
            noise=between_rounds,
            decoder="pymatching",
        ),
    ],
)
