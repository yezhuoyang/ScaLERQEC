"""LightStim (Fang et al. 2026): a memory of the surface code that is not rotated, and injection of
a state into the rotated one.

The noise is that of Stim's surface codes: once per round every data qubit is depolarized, and
gates, resets and measurements have errors, but no qubit fails while it waits for others. The checks
of X are measured with Hadamard gates on the ancillas, which fail, too.

The memory is one program in LogicalQ. The injection is written with the Python interface.
"""

from functools import lru_cache

import numpy as np
import stim
from compare import Choice, Item, Ours, Study
from noises import noise_of

from scalerqec import Program, codes, logical_error_rate
from scalerqec.logicalq import Trial, program
from scalerqec.logicalq.rounds import memory_program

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

# The data qubits at which a check looks in the steps 1 to 4, seen from its ancilla
ROTATED = {"X": [(1, 1), (-1, 1), (1, -1), (-1, -1)], "Z": [(1, 1), (1, -1), (-1, 1), (-1, -1)]}


def on_grid(data, checks, steps):
    """A code whose checks (kind, x, y) have gates with their neighbours in this order."""
    number = {place: i for i, place in enumerate(data)}
    matrices = {"X": [], "Z": []}
    for kind, x, y in checks:
        row = np.zeros(len(data), int)
        for step, corner in enumerate(steps[kind], 1):
            if corner and (x + corner[0], y + corner[1]) in number:
                row[number[x + corner[0], y + corner[1]]] = step
        matrices[kind].append(row)
    hx, hz = (np.array(matrices[kind]) for kind in "XZ")
    return codes.CheckMatrices(hx > 0, hz > 0, (hx, hz))


def rotated(d):
    """The rotated code, with X checks on two qubits at y = 0 and y = 2 d, and Z checks on two
    qubits at x = 0 and x = 2 d.
    """
    data = [(2 * i + 1, 2 * j + 1) for i in range(d) for j in range(d)]
    checks = []
    for x in range(0, 2 * d + 1, 2):
        for y in range(0, 2 * d + 1, 2):
            kind = "ZX"[(x + y) // 2 % 2]
            if (0 < x < 2 * d or kind == "Z") and (0 < y < 2 * d or kind == "X"):
                checks.append((kind, x, y))
    return data, on_grid(data, checks, ROTATED)


def circuit_level(circuit, data, p, perfect_end=False):
    """The noise.

    Everything but the data qubits is an ancilla. Its RX and MX stand for a reset or a measurement
    and a Hadamard gate.
    """
    circuit, data = circuit.flattened(), {int(q) for q in data}
    noisy, start = stim.Circuit(), False
    last = max(
        i
        for i, op in enumerate(circuit)
        if op.name[0] == "M" and op.targets_copy()[0].value not in data
    )
    for i, op in enumerate(circuit):
        name, targets = (
            op.name,
            [t.value for t in op.targets_copy()] if op.name in stim.gate_data() else [],
        )
        if name == "TICK" and start:  # the ancillas are ready: a round begins
            noisy.append("DEPOLARIZE1", sorted(data), p)
            start = False
        if (
            (perfect_end and i > last)
            or not targets
            or name in ("QUBIT_COORDS", "DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS")
        ):
            noisy.append(op)
        elif name[0] in "RM":
            for mine in ([q for q in targets if q in data], [q for q in targets if q not in data]):
                if mine:
                    turned, flip = (
                        name[-1] == "X" and mine[0] not in data,
                        "Z_ERROR"
                        if name[-1] == "X"
                        else "Y_ERROR"
                        if name[-1] == "Y"
                        else "X_ERROR",
                    )
                    flip = "X_ERROR" if name[-1] == "Y" else flip
                    if name[0] == "M":
                        if turned:
                            noisy.append("DEPOLARIZE1", mine, p)
                        noisy.append(flip, mine, p)
                    noisy.append(name, mine)
                    if "R" in name:
                        noisy.append(flip, mine, p)
                        if turned:
                            noisy.append("DEPOLARIZE1", mine, p)
                        start = start or mine[0] not in data
        else:
            noisy.append(op)
            noisy.append(
                "DEPOLARIZE2" if stim.gate_data(name).is_two_qubit_gate else "DEPOLARIZE1",
                targets,
                p,
            )
    return noisy


@lru_cache(maxsize=8)
def program_of(basis, d):
    return MEMORY[basis](d, d)


def memory(basis, d) -> Trial:
    return program_of(basis, d).trial(unproved=True)


def noise(d, p):
    return noise_of(PAPER)(p=p, data=range(d * d + (d - 1) ** 2))


def injection(place, state, d, p):
    """One physical qubit begins in the state, the others in 0 or + so that this is the logical
    state. Any detector of the two rounds discards the shot.
    """
    data, code = rotated(d)

    def letter(x, y):
        i, j = (x + 1) // 2, (y + 1) // 2
        if (i, j) == ((1, 1) if place == "corner" else ((d + 1) // 2, (d + 1) // 2)):
            return state
        if place == "corner":
            return "X" if j >= i else "Z"
        return "Z" if (i < j and i + j <= d + 1) or (i > j and i + j >= d + 1) else "X"

    program = Program(common_readout=True)
    a = program.block(code, "".join(letter(x, y) for x, y in data))
    program.idle(2)
    program.postselect("detectors")
    program.measure(a, state)
    return circuit_level(program.circuit(), a.qubits, p), program.postselected


def noisy_injection(place, state, d, p):
    return injection(place, state, d, p)[0]


def injected(place, state, d, p, rel_err=0.02, seconds=60, workers=1, seed=0):
    circuit, discard = injection(place, state, d, p)
    answer = logical_error_rate(
        circuit, postselect=discard, rel_err=rel_err, seconds=seconds, workers=workers, seed=seed
    )
    return Ours(answer.ler, answer.low, answer.high, answer.method)


def kept(place, state, d, p, seed=0, **_):
    circuit, discard = injection(place, state, d, p)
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
        Item("Injection with post-selection", measure=injected, counted=noisy_injection),
        Item(
            "Injection, share of the shots that are kept",
            measure=kept,
            counted=noisy_injection,
        ),
    ],
)
