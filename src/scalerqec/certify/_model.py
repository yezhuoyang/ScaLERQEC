"""Noisy circuits and matching graphs in the form that the proofs talk about.

This module does not use the Lean side. :func:`scalerqec.certify._lean.differences` compares the two
readings of a circuit.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from typing import NamedTuple

import stim

from ..matching import TOP_WEIGHT, Edge, Unsupported, matching_graph, nearest  # noqa: F401


class TooStrong(Unsupported):
    """There is no useful bound for this noise, but there may be one for the same circuit if each
    fault is only ``factor`` times as likely.
    """

    def __init__(self, message: str, factor: Fraction = Fraction(1, 10)):
        super().__init__(message)
        self.factor = factor


class Fault(NamedTuple):
    """With probability ``p`` flip the bits ``x``, the phases ``z`` and the measurement results
    ``m``.
    """

    p: Fraction
    x: tuple[int, ...]
    z: tuple[int, ...]
    m: tuple[int, ...] = ()


@dataclass
class Program:
    """A circuit as elementary operations: ``("H", q)``, ``("S", q)``, ``("CX", a, b)``,
    ``("CZ", a, b)``, ``("R", q)``, ``("M", q, result)`` and ``("noise", faults)``, where at most
    one of the faults occurs.
    """

    ops: list[tuple] = field(default_factory=list)
    detectors: list[list[int]] = field(default_factory=list)
    observables: list[list[int]] = field(default_factory=list)
    results: int = 0


_SILENT = {"TICK", "QUBIT_COORDS", "SHIFT_COORDS", "I", "II", "I_ERROR", "II_ERROR", "X", "Y", "Z"}
_PLACES = {
    "DETECTOR",
    "OBSERVABLE_INCLUDE",
    "QUBIT_COORDS",
    "SHIFT_COORDS",
}  # arguments that are no probabilities
_TURNS = {"X": "H", "Y": "HSH", "Z": ""}  # exchanges the Pauli operator with Z
# Gates and resets, up to Pauli gates and signs, which do not matter for the spreading of faults.
_GATES = {
    **dict.fromkeys(["H", "H_NXZ", "SQRT_Y", "SQRT_Y_DAG"], "H"),
    **dict.fromkeys(["S", "S_DAG", "H_XY", "H_NXY"], "S"),
    **dict.fromkeys(["SQRT_X", "SQRT_X_DAG", "H_YZ", "H_NYZ"], "HSH"),
    **dict.fromkeys(["C_XYZ", "C_NXYZ", "C_XNYZ", "C_XYNZ"], "SH"),
    **dict.fromkeys(["C_ZYX", "C_NZYX", "C_ZNYX", "C_ZYNX"], "HS"),
    "R": "R",
    "RX": "RH",
    "RY": "RHSH",
}


def _turn(pauli: str, *qubits: int) -> list[tuple]:
    return [(gate, q) for q in qubits for gate in _TURNS[pauli]]


def _swap(a: int, b: int) -> list[tuple]:
    return [("CX", a, b), ("CX", b, a), ("CX", a, b)]


def _root(a: int, b: int) -> list[tuple]:
    return [("S", a), ("S", b), ("CZ", a, b)]


_PAIRS: dict[str, Callable[[int, int], list[tuple]]] = {
    "CX": lambda a, b: [("CX", a, b)],
    "CY": lambda a, b: [("S", b), ("CX", a, b), ("S", b)],
    "CZ": lambda a, b: [("CZ", a, b)],
    "XCX": lambda a, b: [("H", a), ("CX", a, b), ("H", a)],
    "XCY": lambda a, b: [("H", a), ("S", b), ("CX", a, b), ("S", b), ("H", a)],
    "XCZ": lambda a, b: [("CX", b, a)],
    "YCX": lambda a, b: _turn("Y", a) + [("CX", a, b)] + _turn("Y", a),
    "YCY": lambda a, b: _turn("Y", a) + [("S", b), ("CX", a, b), ("S", b)] + _turn("Y", a),
    "YCZ": lambda a, b: [("S", a), ("CX", b, a), ("S", a)],
    "SWAP": _swap,
    "CXSWAP": lambda a, b: [("CX", b, a), ("CX", a, b)],
    "SWAPCX": lambda a, b: [("CX", a, b), ("CX", b, a)],
    "CZSWAP": lambda a, b: [("CZ", a, b), *_swap(a, b)],
    "ISWAP": lambda a, b: _root(a, b) + _swap(a, b),
    "SQRT_ZZ": _root,
    "SQRT_XX": lambda a, b: _turn("X", a, b) + _root(a, b) + _turn("X", a, b),
    "SQRT_YY": lambda a, b: _turn("Y", a, b) + _root(a, b) + _turn("Y", a, b),
}
_PAIRS |= {f"{name}_DAG": _PAIRS[name] for name in ("SQRT_ZZ", "SQRT_XX", "SQRT_YY", "ISWAP")}
_MEASUREMENTS = {"M": "Z", "MX": "X", "MY": "Y", "MXX": "XX", "MYY": "YY", "MZZ": "ZZ"}
_RESETTING = {"MR": "Z", "MRX": "X", "MRY": "Y"}


def _number(x: float) -> str:
    """The shortest decimal number that is read as the same floating-point number."""
    return str(int(x)) if x == int(x) else repr(x)


def circuit_text(circuit: stim.Circuit) -> str:
    """The circuit as a Stim file with all digits of the probabilities. ``str(circuit)`` keeps only
    six. Tags are left out.
    """
    lines: list[str] = []

    def write(part: stim.Circuit, indent: str) -> None:
        for ins in part:
            if isinstance(ins, stim.CircuitRepeatBlock):
                lines.append(f"{indent}REPEAT {ins.repeat_count} {{")
                write(ins.body_copy(), indent + "    ")
                lines.append(indent + "}")
                continue
            args = ins.gate_args_copy()
            text = str(stim.CircuitInstruction(ins.name, ins.targets_copy(), args))
            if args:
                text = f"{ins.name}({', '.join(map(_number, args))}){text[text.index(')') + 1 :]}"
            lines.append(indent + text)

    write(circuit, "")
    return "".join(line + "\n" for line in lines)


def _places(number: str) -> int:
    body, _, exponent = number.strip().lower().partition("e")
    return max(0, len(body.partition(".")[2]) - int(exponent or 0))


def denominator(circuit: stim.Circuit) -> int:
    """The common denominator ``15 * 10**k`` that Lean's reader gives to all probabilities of the
    circuit.
    """
    k = 0
    for line in circuit_text(circuit).splitlines():
        found = re.match(r"\s*(\w+)\(([^)]*)\)", line)
        if found and found.group(1).upper() not in _PLACES:
            k = max([k, *(_places(a) for a in found.group(2).split(","))])
    return 15 * 10**k


def scaled(circuit: stim.Circuit, factor: Fraction) -> stim.Circuit:
    """The same circuit, where the probability of each fault is multiplied by ``factor``."""
    out = stim.Circuit()
    for ins in circuit:
        if isinstance(ins, stim.CircuitRepeatBlock):
            out.append(stim.CircuitRepeatBlock(ins.repeat_count, scaled(ins.body_copy(), factor)))
        elif (
            ins.name in _NOISE
            or ins.name in _MEASUREMENTS
            or ins.name in _RESETTING
            or ins.name in ("MPP", "MPAD")
        ):
            args = [float(a * factor) for a in _arguments(ins)]
            out.append(stim.CircuitInstruction(ins.name, ins.targets_copy(), args))
        else:
            out.append(ins)
    return out


def _arguments(instruction: stim.CircuitInstruction) -> list[Fraction]:
    """The arguments as exact decimals, as :func:`circuit_text` writes them."""
    return [Fraction(_number(a)) for a in instruction.gate_args_copy()]


def _two_qubit_faults(ps: list[Fraction], a: int, b: int) -> list[Fault]:
    # I, X, Y, Z as (bit flip, phase flip)
    paulis = [((), ()), ((1,), ()), ((1,), (1,)), ((), (1,))]
    out = []
    for i, p in enumerate(ps, 1):
        (xa, za), (xb, zb) = paulis[i // 4], paulis[i % 4]
        out.append(
            Fault(p, tuple([a] * len(xa) + [b] * len(xb)), tuple([a] * len(za) + [b] * len(zb)))
        )
    return out


def _on_product(out: Program, factors: list[tuple[str, int]], act: Callable[[int], None]) -> None:
    """Bring a product of Pauli operators to the operator Z of its last qubit, act there, and go
    back.
    """
    qubits = [q for _, q in factors]
    if len(set(qubits)) < len(qubits):
        raise Unsupported("a product with two factors on the same qubit")
    turns = [op for pauli, q in factors for op in _turn(pauli, q)]
    parity = [("CX", q, qubits[-1]) for q in qubits[:-1]]
    out.ops += turns + parity
    act(qubits[-1])
    out.ops += parity + turns


def _measure(out: Program, flip: list[Fraction], q: int | None) -> None:
    """The next result comes from ``q``, or it is a constant. With the probability ``flip`` it is
    inverted.
    """
    if q is not None:
        out.ops.append(("M", q, out.results))
    out.ops += [("noise", [Fault(p, (), (), (out.results,))]) for p in flip]
    out.results += 1


def read_circuit(circuit: stim.Circuit) -> Program:
    """Expand a Stim circuit. Raises :class:`Unsupported` for instructions that the proofs do not
    cover.
    """
    out = Program()
    for ins in circuit.flattened():
        _read(ins, out)
    # Faults that cannot happen are left out.
    ops = [("noise", [f for f in op[1] if f.p]) if op[0] == "noise" else op for op in out.ops]
    out.ops = [op for op in ops if op != ("noise", [])]
    return out


def _read(ins: stim.CircuitInstruction, out: Program) -> None:
    name, targets, p = ins.name, ins.targets_copy(), _arguments(ins)
    if name in _SILENT:
        return
    if name == "DETECTOR":
        out.detectors.append([out.results + t.value for t in targets])
        return
    if name == "OBSERVABLE_INCLUDE":
        k = int(p[0])
        out.observables += [[] for _ in range(k + 1 - len(out.observables))]
        if not all(t.is_measurement_record_target for t in targets):
            raise Unsupported("observables that contain Pauli targets")
        out.observables[k] += [out.results + t.value for t in targets]
        return
    if name not in _KNOWN:
        raise Unsupported(f"the instruction {name}")
    if sum(p) > 1:
        raise Unsupported(
            f"the probabilities of {name} add up to {float(sum(p))!r}, which is more than one"
        )
    if name in ("E", "CORRELATED_ERROR"):
        x = tuple(t.value for t in targets if t.is_x_target or t.is_y_target)
        z = tuple(t.value for t in targets if t.is_z_target or t.is_y_target)
        out.ops.append(("noise", [Fault(p[0], x, z)]))
        return
    if name in ("MPP", "SPP", "SPP_DAG"):
        for group in ins.target_groups():
            factors = [(t.pauli_type, t.value) for t in group]
            _on_product(
                out,
                factors,
                lambda q: _measure(out, p, q) if name == "MPP" else out.ops.append(("S", q)),
            )
        return
    if not all(t.is_qubit_target for t in targets):
        hint = (
            "; circuit.with_inlined_feedback() may help"
            if any(t.is_measurement_record_target for t in targets)
            else ""
        )
        raise Unsupported(f"targets of {name} that are not qubits{hint}")
    q = [t.value for t in targets]
    pairs = list(zip(q[::2], q[1::2]))
    if name in _GATES:
        out.ops += [(gate, i) for i in q for gate in _GATES[name]]
    elif name in _PAIRS:
        out.ops += [op for a, b in pairs for op in _PAIRS[name](a, b)]
    elif name in _MEASUREMENTS:
        paulis = _MEASUREMENTS[name]
        for i in range(0, len(q), len(paulis)):
            _on_product(out, list(zip(paulis, q[i:])), lambda last: _measure(out, p, last))
    elif name in _RESETTING:
        for i in q:
            turn = _turn(_RESETTING[name], i)
            out.ops += turn
            _measure(out, p, i)
            out.ops += [("R", i), *turn]
    elif name == "MPAD":
        for _ in q:
            _measure(out, p, None)
    elif name == "X_ERROR":
        out.ops += [("noise", [Fault(p[0], (i,), ())]) for i in q]
    elif name == "Z_ERROR":
        out.ops += [("noise", [Fault(p[0], (), (i,))]) for i in q]
    elif name == "Y_ERROR":
        out.ops += [("noise", [Fault(p[0], (i,), (i,))]) for i in q]
    elif name in ("DEPOLARIZE1", "PAULI_CHANNEL_1"):
        px, py, pz = [p[0] / 3] * 3 if name == "DEPOLARIZE1" else p
        out.ops += [
            ("noise", [Fault(px, (i,), ()), Fault(py, (i,), (i,)), Fault(pz, (), (i,))]) for i in q
        ]
    else:
        ps = [p[0] / 15] * 15 if name == "DEPOLARIZE2" else p
        out.ops += [("noise", _two_qubit_faults(ps, a, b)) for a, b in pairs]


_NOISE = {
    *("E", "CORRELATED_ERROR", "X_ERROR", "Y_ERROR", "Z_ERROR"),
    *("DEPOLARIZE1", "DEPOLARIZE2", "PAULI_CHANNEL_1", "PAULI_CHANNEL_2"),
}
_KNOWN = {
    *("MPP", "SPP", "SPP_DAG", "MPAD"),
    *_NOISE,
    *_GATES,
    *_PAIRS,
    *_MEASUREMENTS,
    *_RESETTING,
}


def effects(program: Program, name_of: dict[int, int] | list[int], mask: int | None = None):
    """Go backwards through the circuit. Yields ``(probability, effect)`` for each fault, where the
    effect is the XOR of the names of the sets (detectors, then observables) that the fault flips.
    Sets without a name are ignored.
    """
    names = list(name_of)
    record = [0] * program.results
    for d, members in enumerate(program.detectors + program.observables):
        for i in members:
            record[i] ^= names[d]
    x: dict[int, int] = {}
    z: dict[int, int] = {}
    for op in reversed(program.ops):
        kind = op[0]
        if kind == "noise":
            for f in op[1]:
                e = 0
                for q in f.x:
                    e ^= x.get(q, 0)
                for q in f.z:
                    e ^= z.get(q, 0)
                for i in f.m:
                    e ^= record[i]
                yield f.p, e
        elif kind == "H":
            x[op[1]], z[op[1]] = z.get(op[1], 0), x.get(op[1], 0)
        elif kind == "S":
            x[op[1]] = x.get(op[1], 0) ^ z.get(op[1], 0)
        elif kind == "CX":
            _, a, b = op
            x[a] = x.get(a, 0) ^ x.get(b, 0)
            z[b] = z.get(b, 0) ^ z.get(a, 0)
        elif kind == "CZ":
            _, a, b = op
            x[a] = x.get(a, 0) ^ z.get(b, 0)
            x[b] = x.get(b, 0) ^ z.get(a, 0)
        elif kind == "R":
            x[op[1]] = z[op[1]] = 0
        else:
            x[op[1]] = x.get(op[1], 0) ^ record[op[2]]


def _symptoms(model: stim.DetectorErrorModel) -> dict[tuple[frozenset[int], frozenset[int]], float]:
    """For each set of detectors and observables the probability that an odd number of faults flips
    exactly this set.
    """
    out: dict[tuple[frozenset[int], frozenset[int]], float] = {}
    for ins in model.flattened():
        if ins.type == "error":
            detectors: set[int] = set()
            observables: set[int] = set()
            for t in ins.targets_copy():
                if t.is_relative_detector_id():
                    detectors ^= {t.val}
                elif t.is_logical_observable_id():
                    observables ^= {t.val}
            key = frozenset(detectors), frozenset(observables)
            p, q = ins.args_copy()[0], out.get(key, 0.0)
            out[key] = p * (1 - q) + q * (1 - p)
    return out


def plain_model(circuit: stim.Circuit) -> stim.DetectorErrorModel:
    """The detector error model without decomposition. Raises :class:`Unsupported` if Stim cannot
    compute it, for instance because a detector is random even without noise.
    """
    try:
        return circuit.detector_error_model(approximate_disjoint_errors=True)
    except ValueError as e:
        raise Unsupported(str(e).strip().split("\n")[0]) from e


def error_model(circuit: stim.Circuit) -> tuple[stim.DetectorErrorModel, str]:
    """The detector error model that a decoder gets, and a remark if there is something unusual
    about it.

    This is the model with Stim's decomposition into errors with one or two detectors, as it is also
    used by ``sinter`` and by ``pymatching.Matching.from_stim_circuit``. In codes of distance two
    the decomposition can assign wrong observables to a fault. If there is no decomposition, the
    decoder gets the model without it.
    """
    plain = plain_model(circuit)
    try:
        split = circuit.detector_error_model(
            decompose_errors=True, approximate_disjoint_errors=True
        )
    except ValueError as e:
        why = str(e).strip().split("\n")[0]
        return (
            plain,
            f"the decoder got the error model without decomposition, because Stim cannot decompose it: {why}",
        )
    a, b = _symptoms(plain), _symptoms(split)
    if a.keys() != b.keys() or any(abs(a[k] - b[k]) > 1e-9 + 1e-6 * a[k] for k in a):
        return (
            split,
            "Stim's decomposition changes the observables of some errors, and the decoder got this model as usual",
        )
    return split, ""


def error_graph(model: stim.DetectorErrorModel) -> list[Edge]:
    """All symptoms of a model with integer weights, for decoders that look for a most likely error.

    There is one edge for each set of detectors and observables that some fault flips, and it may
    have more than two detectors. Its weight is ``log((1 - p) / p)`` for the total probability ``p``
    of these faults, in units that make the largest weight ``TOP_WEIGHT``. Weights are rounded to
    whole units. So a decoder that finds a most likely error with more accurate weights can miss the
    minimum by up to half a unit for each edge of the two corrections that it compares.
    """
    symptoms = {k: p for k, p in _symptoms(model).items() if p > 0 and (k[0] or k[1])}
    if not symptoms or max(symptoms.values()) >= 0.5:
        raise Unsupported("errors with probability one half or more, or no errors at all")
    weights = {k: math.log((1 - p) / p) for k, p in symptoms.items()}
    scale = TOP_WEIGHT / max(weights.values())
    edges = [
        Edge(nearest(w * scale), tuple(sorted(d)), tuple(sorted(o)))
        for (d, o), w in weights.items()
    ]
    return sorted(edges, key=lambda e: (e.detectors, e.observables))
