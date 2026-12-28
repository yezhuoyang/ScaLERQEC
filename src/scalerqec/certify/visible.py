"""Circuits without the faults that change nothing.

In an experiment about bit flips, many faults flip no detector and no observable: phase flips of
data qubits, for example. Such a fault is *hidden*. The logical error rate does not depend on the
hidden faults, but the samples of :mod:`.strata` do, because they have many faults. If only visible
faults count, then runs with so many faults are less frequent, and each of the faults matters. On
average, this lowers the limit for the logical error rate with the same number of shots, most of all
if the decoder hardly ever fails.

:func:`visible_part` leaves out the hidden faults, and :func:`program_text` writes the result as a
Stim circuit. In Lean, the command ``stratified_certificate full ... from sample ... from run ...``
proves that both circuits have the same logical error rate, for every decoder
(``Circuit.ler_hidden``). It reads both files, so nothing in this module has to be trusted.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from . import lean
from .certificate import HEADER, NO_LIMIT, Claim, write
from .model import Fault, Program, Unsupported, _number, _two_qubit_faults, effects


def visible_part(program: Program) -> Program:
    """The circuit without the faults that flip no detector and no observable."""
    flips = effects(
        program, [1 << d for d in range(len(program.detectors) + len(program.observables))]
    )
    ops = []
    for op in reversed(program.ops):
        if op[0] == "noise":
            op = ("noise", [f for f in op[1] if next(flips)[1]])
        if op != ("noise", []):
            ops.append(op)
    return Program(ops[::-1], program.detectors, program.observables, program.results)


def _targets(fault: Fault) -> list[str]:
    """The Pauli operators of a fault. Those with a bit flip and those with a phase flip keep their
    order.
    """
    out = []
    x, z = list(fault.x), list(fault.z)
    while x or z:
        if x and z and x[0] == z[0]:
            out.append(f"Y{x.pop(0)}")
            z.pop(0)
        elif z and (not x or x[0] in z):
            out.append(f"Z{z.pop(0)}")
        else:
            out.append(f"X{x.pop(0)}")
    return out


def _all_faults(qubits: list[int]) -> list[Fault]:
    """The three Pauli errors on one qubit, or the fifteen on two, in the order of the arguments of
    ``PAULI_CHANNEL_1`` and ``PAULI_CHANNEL_2``.
    """
    none = Fraction(0)
    if len(qubits) == 1:
        return [
            Fault(none, (qubits[0],), ()),
            Fault(none, (qubits[0],), (qubits[0],)),
            Fault(none, (), (qubits[0],)),
        ]
    return _two_qubit_faults([none] * 15, *qubits)


def _channel(faults: list[Fault]) -> tuple[str, tuple[Fraction, ...], list]:
    """An instruction with these faults, which exclude each other: its name, its arguments and its
    targets.
    """
    paulis = [_targets(f) for f in faults]
    qubits = list(dict.fromkeys(int(t[1:]) for some in paulis for t in some))
    if len(faults) == 1 and not faults[0].m:
        name = "E" if len(paulis[0]) != 1 else f"{paulis[0][0][0]}_ERROR"
        return name, (faults[0].p,), paulis[0] if name == "E" else qubits
    if len(qubits) in (1, 2) and not any(f.m for f in faults):
        for targets in (qubits, qubits[::-1]):
            every = [f[1:] for f in _all_faults(targets)]
            places = [every.index(f[1:]) if f[1:] in every else -1 for f in faults]
            if places[0] < 0 or places != sorted(set(places)):
                continue
            if len(faults) == len(every) and len({f.p for f in faults}) == 1:
                return f"DEPOLARIZE{len(targets)}", (len(every) * faults[0].p,), targets
            chance = dict(zip(places, (f.p for f in faults)))
            return (
                f"PAULI_CHANNEL_{len(targets)}",
                tuple(chance.get(i, Fraction(0)) for i in range(len(every))),
                targets,
            )
    raise Unsupported("noise that a Stim circuit cannot describe")


def program_text(program: Program) -> str:
    """The circuit as a Stim file. :func:`.model.read_circuit` finds the same operations in it, in
    the same order.

    A probability such as one fifteenth is not a finite decimal number, so it is rounded like any
    floating-point number.
    """
    lines: list[tuple[str, tuple[Fraction, ...], list]] = []
    done = 0  # number of measurement results so far

    def add(name: str, args: tuple[Fraction, ...], targets: list) -> None:
        """Add an instruction, or add the targets to the last one."""
        if lines and lines[-1][:2] == (name, args) and name != "E":
            lines[-1][2].extend(targets)
        else:
            lines.append((name, args, list(targets)))

    def pad(results: int) -> None:
        """Results that no qubit has given are constants."""
        nonlocal done
        if done < results:
            add("MPAD", (), [0] * (results - done))
            done = results

    flipped = None  # the result that has just been inverted by the argument of its measurement
    for op, after in zip(program.ops, [*program.ops[1:], ("end",)]):
        if op[0] == "M":
            _, q, i = op
            pad(i)
            wrong = (
                after[1]
                if after[0] == "noise" and [f[1:] for f in after[1]] == [((), (), (i,))]
                else []
            )
            add("M", tuple(f.p for f in wrong), [q])
            done, flipped = i + 1, i if wrong else None
        elif (
            op[0] == "noise"
            and len(op[1]) == 1
            and len(op[1][0].m) == 1
            and not op[1][0].x
            and not op[1][0].z
        ):
            ((p, _, _, (i,)),) = op[1]
            if i != flipped:
                if i < done:
                    raise Unsupported(
                        "a measurement result that is inverted some time after the measurement"
                    )
                pad(i)
                add("MPAD", (p,), [0])
                done = i + 1
            flipped = None
        elif op[0] == "noise":
            add(*_channel(op[1]))
        else:
            add(op[0], (), list(op[1:]))
    pad(program.results)
    out = [
        f"{name}{_arguments(args)} {' '.join(map(str, targets))}".rstrip()
        for name, args, targets in lines
    ]
    for start, sets in [
        ("DETECTOR", program.detectors),
        ("OBSERVABLE_INCLUDE({})", program.observables),
    ]:
        out += [
            " ".join([start.format(k), *(f"rec[{i - program.results}]" for i in s)])
            for k, s in enumerate(sets)
        ]
    return "".join(line + "\n" for line in out)


def _arguments(args: tuple[Fraction, ...]) -> str:
    return f"({', '.join(_number(float(p)) for p in args)})" if args else ""


def write_proof(folder: Path, name: str, part: Program, numbers: str) -> None:
    """Write ``{name}visible.stim`` with this part of the circuit, and the file with the proof for
    samples from it. The whole circuit is in ``{name}.stim`` already, and ``numbers`` are those of
    the sample, as the command of Lean takes them.
    """
    write(folder, f"{name}visible.stim", program_text(part))
    commands = NO_LIMIT + (
        f'stratified_certificate full "{name}.stim" from sample "{name}visible.stim" '
        f'from run "circuit.stim" {numbers}\n'
        f'show_statement full "{name}statement.txt"\n'
        f'show_statement sample "{name}visiblestatement.txt"\n'
    )
    write(
        folder,
        f"{name}Proof.lean",
        "import Proof\nimport LerProof.LoadHidden\nimport LerProof.Show\n" + HEADER + commands,
    )


def state_same(folder: Path, name: str, program: Program, part: Program) -> tuple[Claim, str]:
    """The claim that ``program`` and its visible part have the same logical error rate, and the
    theorem. This checks that Lean and :func:`visible_part` agree about the visible part.
    """
    if wrong := lean.differences(folder / f"{name}visiblestatement.txt", part, None):
        raise lean.LeanError("the samples are from another circuit: " + "; ".join(wrong[:3]))
    before, after = (
        sum(len(op[1]) for op in some.ops if op[0] == "noise") for some in (program, part)
    )
    said = (
        f"{name}visible.stim lacks {before - after} of the {before} faults of {name}.stim: they flip no detector and no "
        "observable.  For every decoder, both circuits have the same logical error rate"
    )
    text = (
        f"\n/-- Here `full` is the circuit {name}.stim.  The samples were drawn from `sample`, which is {name}visible.stim:\n"
        "it lacks the faults that flip no detector and no observable.  For every decoder `D`, both circuits have the same\n"
        "logical error rate. -/\n"
        "theorem stratified_same (D : Nat → Nat) : full.circuit.ler D = sample.circuit.ler D := full.same D\n"
    )
    return Claim("stratified_same", said), text
