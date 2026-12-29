"""Forms of theorems about error rates: each one finds its own numbers, writes the file for Lean, and Lean checks all of it."""

FORMS = {
    "memory_rate": (
        "both ends of the error rate of a memory with your own round of checks and your own noise, for one p or every p",
        "{ L } L, s, e ← Memory(d, r)(L) ∥ noise(p) ∥ c ← D(d) { low ≤ ℙ[ c ≠ L ] ≤ high }",
        "memories with two rounds or more. The decoder D is Blossom, or any other one that stays close to a lightest set of edges",
        'from scalerqec.claims import memory_rate; memory_rate(Memory(3, 3), SD6, p="1/1000")',
    ),
    "kept_rate": (
        "the error rate of the shots that are kept, by post-selection, of your own circuit that prepares a state, with your own noise, for one p or every p",
        "{ any state } q, s ← Prepare() ∥ noise(p) { low ≤ ℙ[ Z̄(q) ≠ 1 | d = 0 ] ≤ high }, and both ends of ℙ[ d = 0 ]",
        "programs without a decoder that give back one logical qubit",
        'from scalerqec.claims import kept_rate; kept_rate(Prepare, SD6, up_to="1/100", at=["1/1000"])',
    ),
    "CertifiedProgram": (
        "both ends of the error rate of your own program with many detectors, such as a stability experiment, with your own noise, for one p",
        "{ any state } L, d ← Program() ∥ noise(p) ∥ c ← D(d) { low ≤ ℙ[ c ≠ L ] ≤ high }",
        "programs that give a bit L and the bits d for the decoder. The decoder D is Blossom, or any other one that stays close to a lightest set of edges",
        "from scalerqec.claims.schemes.certified import CertifiedProgram",
    ),
    "KeptExactly": (
        "the error rate of the shots that are kept, by post-selection, as a formula for every p",
        "ℙ[ Z̄(q) ≠ 1 | d = 0 ] = f(p) / g(p)",
        "programs without a decoder that measure their checks once",
        "from scalerqec.claims.schemes.kept_exactly import KeptExactly",
    ),
    "Share": (
        "how often a shot of a memory with an injected state is kept, for every p",
        "low(p) ≤ ℙ[ d[0] = 0, …, d[k] = 0 ] ≤ high(p)",
        "memories that begin with an injected state",
        "from scalerqec.claims.schemes.share import Share",
    ),
    "Prepared": (
        "how often a shot of a program that prepares a state is kept, for every p",
        "low(p) ≤ ℙ[ s = 0 ] ≤ high(p)",
        "programs with time steps that give a block and the results of its rounds",
        "from scalerqec.claims.schemes.share import Prepared",
    ),
    "Ties": (
        "both ends of an error rate with perfect checks, if a lightest correction is often not unique, for every way to break ties",
        "low ≤ ℙ[ Z̄(q) ≠ (−1)^c ] ≤ high",
        "any code with noise on its data qubits, such as a toric code",
        "from scalerqec.claims.schemes.ties import Ties",
    ),
    "Colored": (
        "both ends of the error rate of a triangular color code under bit flips, for its matching decoder",
        "low ≤ ℙ[ Z̄(q) ≠ (−1)^c ] ≤ high",
        "Color(d), one p",
        "from scalerqec.claims.schemes.colored import Colored",
    ),
}
"""For each form: what it is for, the shape of its statement, what it covers, and the Python that begins it."""
