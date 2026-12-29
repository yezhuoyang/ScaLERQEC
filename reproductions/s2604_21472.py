"""LightStim (Fang et al. 2026): a memory of the surface code that is not rotated, and injection of
a state into the rotated one.

The noise is that of Stim's surface codes: once per round every data qubit is depolarized, and
gates, resets and measurements have errors, but no qubit fails while it waits for others. The checks
of X are measured with Hadamard gates on the ancillas, which fail, too.

The memory and the injection are programs in LogicalQ.
"""

from functools import lru_cache

from compare import Choice, Item, Ours, Study
from noises import noise_of
from p2604_21472 import Corner, Middle

from scalerqec import logical_error_rate
from scalerqec.logicalq import Trial, program
from scalerqec.logicalq.rounds import SurfaceRound, memory_program

PAPER = "2604.21472"
ROUND = program("""
    -- An ancilla for each check, x[i, j] for the X checks and z[i, j] for the Z checks. The gates take six time steps: the Z checks have theirs
    -- in the first four, and the X checks in the last four.

    def LightStimRound (d : ℕ) (q : Planar(d)) : (q : Planar(d), s : 𝔹^(2·d·(d − 1)))
      ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {0..2·d·(d − 1) − 1} ≔
      for i ∈ {0..d − 2}, j ∈ {0..d − 1} { x[i, j] ← |+⟩ } ;
      for i ∈ {0..d − 1}, j ∈ {0..d − 2} { z[i, j] ← |0⟩ } ;
      tick ;
      for i ∈ {1..d − 1}, j ∈ {0..d − 2} { CX(q[d² + (d − 1)·(i − 1) + j], z[i, j]) } ;
      tick ;
      for i ∈ {0..d − 2}, j ∈ {0..d − 2} { CX(q[d² + (d − 1)·i + j], z[i, j]) } ;
      tick ;
      for i ∈ {0..d − 2}, j ∈ {0..d − 2} { CX(x[i, j], q[d² + (d − 1)·i + j]) } ;
      for i ∈ {0..d − 1}, j ∈ {0..d − 2} { CX(q[d·i + j + 1], z[i, j]) } ;
      tick ;
      for i ∈ {0..d − 2}, j ∈ {1..d − 1} { CX(x[i, j], q[d² + (d − 1)·i + j − 1]) } ;
      for i ∈ {0..d − 1}, j ∈ {0..d − 2} { CX(q[d·i + j], z[i, j]) } ;
      tick ;
      for i ∈ {0..d − 2}, j ∈ {0..d − 1} { CX(x[i, j], q[d·i + j]) } ;
      tick ;
      for i ∈ {0..d − 2}, j ∈ {0..d − 1} { CX(x[i, j], q[d·i + j + d]) } ;
      tick ;
      s ← ⟨M(X(x[i, j])) | i ∈ {0..d − 2}, j ∈ {0..d − 1}, M(Z(z[i, j])) | i ∈ {0..d − 1}, j ∈ {0..d − 2}⟩ ;
      return q, s
""")
MEMORY = {basis: memory_program(ROUND, basis) for basis in "XZ"}
INJECTION = {
    (place, state): memory_program(SurfaceRound, state, name=f"Inject{state}", begin=begin)
    for place, begin in (("corner", Corner), ("middle", Middle))
    for state in "XZ"
}


@lru_cache(maxsize=8)
def program_of(basis, d):
    return MEMORY[basis](d, d)


def memory(basis, d) -> Trial:
    return program_of(basis, d).trial(unproved=True)


def noise(d, p):
    return noise_of(PAPER)(p=p, data=range(d * d + (d - 1) ** 2))


@lru_cache(maxsize=24)
def injection_of(place, state, d):
    return INJECTION[place, state](d, 2)


def injection(place, state, d) -> Trial:
    """The block q is Surface(d), with one logical qubit, and two rounds.

    With state = Z, the injected qubit begins in |0⟩. So q begins with Z̄(q) = 1, and L is the value of Z̄(q), from the results of all qubits in
    the basis Z. With state = X, it begins in |+⟩, so X̄(q) = 1, and L is the value of X̄(q), from results in the basis X. E is L ≠ 0 after the
    correction, among the shots in which no detector of the two rounds has fired.
    """
    return injection_of(place, state, d).trial(unproved=True)


def noisy_injection(place, state, d, p):
    """The circuit, and the detectors of the two rounds. Each of them discards the shot."""
    circuit = injection(place, state, d).circuit(noise=noise_of(PAPER)(p=p, data=range(d * d)))
    return circuit, range(circuit.num_detectors - (d * d - 1) // 2)


def counted(place, state, d, p):
    return noisy_injection(place, state, d, p)[0]


def injected(place, state, d, p, rel_err=0.02, seconds=60, workers=1, seed=0):
    circuit, discard = noisy_injection(place, state, d, p)
    answer = logical_error_rate(
        circuit, postselect=[*discard], rel_err=rel_err, seconds=seconds, workers=workers, seed=seed
    )
    return Ours(answer.ler, answer.low, answer.high, answer.method)


def kept(place, state, d, p, seed=0, **_):
    circuit, discard = noisy_injection(place, state, d, p)
    shots = 2_000_000
    n = sum(
        int(
            (
                ~circuit.compile_detector_sampler(seed=seed + i)
                .sample(shots // 10)[:, discard]
                .any(axis=1)
            ).sum()
        )
        for i in range(10)
    )
    share = n / shots
    error = 1.96 * (share * (1 - share) / shots) ** 0.5
    return Ours(share, share - error, share + error, "monte_carlo")


study = Study(
    paper=PAPER,
    title="LightStim: A Framework for QEC Protocol Evaluation and Prototyping with Automated DEM Construction",
    authors="X. Fang, M. Wang, Y. Wu, S. Prabhu, D. Tullsen, N. R. Miniskar, F. Mueller, T. Humble, Y. Ding",
    journal="arXiv (2026)",
    others=2,
    choices=[
        Choice(
            "An injection is discarded if a detector of its two rounds fires, but not for those of the last measurement.",
            "If these count, too, the share of the shots that are kept is smaller than published.",
            looked=True,
            about=["numbers of the injection"],
        )
    ],
    items=[
        Item(
            "Memory of the surface code that is not rotated",
            build=memory,
            noise=noise,
            decoder="pymatching",
        ),
        Item(
            "Injection with post-selection",
            measure=injected,
            of=injection,
            counted=counted,
        ),
        Item(
            "Injection, share of the shots that are kept",
            measure=kept,
            of=injection,
            counted=counted,
        ),
    ],
)
