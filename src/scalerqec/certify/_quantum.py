"""The last step of a derivation: from the errors to the results of the circuit, by Born's rule.

The theorems about rates carry each fault through the gates as a Pauli frame (``LerProof/Circuit.lean``). For the circuit in the
file, with the matrix of each gate and the signs of its measurements (``LerProof/Source.lean``), the kernel decides with one pass each

- that the circuit in the theorems comes from it, instruction by instruction: ``run.reduces``,
- that all detectors and observables have fixed values without noise: ``run.fixed``,
- that these values are 0: ``run.zero``, for circuits of H, CX, and resets and measurements of a single X or Z without a sign.

Then a bound for an event about the errors ``T`` is one for the results, from the state vector of the circuit (``LerProof/DerivesQuantum.lean``)::

    ℙ[c ≠ ⊥ ∧ c ≠ L(T)] ≤ q    gives    ℙ[c ≠ ⊥ ∧ m[0] ⊕ m[3] ⊕ m[6] ⊕ c ≠ 0] ≤ q

:func:`last_step` writes this step for a circuit. Where the third pass does not apply, the observable is compared with a run without noise,
and has no names for its results.

Not proved: that the circuit in Lean is what the text of the file means. :func:`compare` compares it line by line with what Stim has read.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from itertools import zip_longest
from pathlib import Path

import stim

from . import _lean as lean
from ._model import (
    _MEASUREMENTS,
    _NOISE,
    _RESETTING,
    Program,
    Unsupported,
    _arguments,
    _read,
    read_circuit,
)

_PRODUCTS = {
    **{name: ("M", paulis) for name, paulis in _MEASUREMENTS.items()},
    **{name: ("MR", pauli) for name, pauli in _RESETTING.items()},
    **{name: ("R", pauli) for name, pauli in {"R": "Z", "RX": "X", "RY": "Y"}.items()},
    "MPP": ("M", ""),
    "SPP": ("SPP", ""),
    "SPP_DAG": ("SPP", ""),
}
"""The instructions about Pauli products: the name in ``show_source``, and the Pauli operators if the
targets do not name them."""
_ANNOTATIONS = {"TICK", "QUBIT_COORDS", "SHIFT_COORDS", "I_ERROR", "II_ERROR"}
LARGE = 100_000
"""If the number of detectors times the number of qubits is larger, the kernel takes 128 detectors at a time (``LerProof/LoadWindows.lean``).
With all of them, it has a number with so many bits after each operation, and 1.5 million bits need more than 6 gigabytes.
"""


def source_lines(circuit: stim.Circuit, den: int) -> list[str]:
    """The circuit with all its gates and signs, as ``show_source`` prints it. Probabilities are multiples of ``1 / den``.

    Raises:
        Unsupported: if the circuit has instructions that the theorems do not cover.
    """
    out: list[str] = []
    kept = Program()

    def units(p: Fraction) -> int:
        if (p * den).denominator != 1:
            raise lean.LeanError(f"the denominator {den} does not fit the probability {p}")
        return (p * den).numerator

    def join(v: Iterable[int]) -> str:
        return " ".join(map(str, v))

    for ins in circuit.flattened():
        name, args = ins.name, _arguments(ins)
        if name in _ANNOTATIONS:
            continue
        if name in _NOISE or name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            kept.ops = []
            _read(ins, kept)
            for _, faults in kept.ops:
                possible = [f for f in faults if f.p]
                texts = [
                    f"{units(f.p)} | {join(f.x)} | {join(f.z)} | {join(f.m)}" for f in possible
                ]
                out += ["noise " + " ; ".join(texts)] if texts else []
            continue
        for group in ins.target_groups():
            if any(t.is_measurement_record_target or t.is_sweep_bit_target for t in group):
                raise Unsupported(f"targets of {name} that are not qubits")
            if name in _PRODUCTS:
                word, paulis = _PRODUCTS[name]
                minus = (sum(t.is_inverted_result_target for t in group) + (name == "SPP_DAG")) % 2
                factors = zip(paulis or [t.pauli_type for t in group], group)
                text = f"{word} {'!' * minus}" + "*".join(f"{p}{t.value}" for p, t in factors)
            elif name == "MPAD" or stim.gate_data(name).is_unitary:
                text = f"{name} {join(t.value for t in group)}"
            else:
                raise Unsupported(f"the instruction {name}")
            if name.startswith("M"):
                text += f" {units(args[0]) if args else 0}"
                kept.results += 1
            out.append(text)
    out += [f"detector {join(d)}" for d in kept.detectors]
    return out + [f"observable {join(o)}" for o in kept.observables]


def _differences(printed: Path, circuit: stim.Circuit) -> list[str]:
    """Compare the source that Lean has read with the circuit that Stim has read."""
    first, *lines = printed.read_text(encoding="utf8").splitlines()
    expected = source_lines(circuit, int(first.removeprefix("den ")))
    pairs = zip_longest(
        (" ".join(x.split()) for x in lines), (" ".join(x.split()) for x in expected)
    )
    return [f"line {i}: {a!r} instead of {b!r}" for i, (a, b) in enumerate(pairs) if a != b]


_PLAIN = {"M": "Z", "MR": "Z", "MX": "X", "MRX": "X"}  # Stim gives each instruction one name
_CLEARS = {"R": "Z", "MR": "Z", "RX": "X", "MRX": "X"}


def _not_zero(circuit: stim.Circuit) -> str:
    """What the circuit has that the pass of ``LerProof/Values.lean`` does not accept, such as ``S``, or "". It goes from the end to the start and keeps, for each
    qubit, the detectors and observables whose operator contains X or Z there.
    """
    flat = circuit.flattened()
    program = read_circuit(circuit)
    sets: dict[int, int] = {}  # for each result
    for i, members in enumerate(program.detectors + program.observables):
        for r in members:
            sets[r] = sets.get(r, 0) ^ 1 << i
    count, x, z = program.results, dict[int, int](), dict[int, int]()
    for ins in reversed(flat):
        name = ins.name
        if name in _NOISE or name in _ANNOTATIONS or name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            continue
        for group in reversed(ins.target_groups()):
            if any(t.is_inverted_result_target for t in group):
                return f"{name} with an inverted target"
            q = group[0].value
            if name == "H":
                if x.get(q, 0) & z.get(q, 0):
                    return f"H on qubit {q}, where a detector or observable contains Y"
                x[q], z[q] = z.get(q, 0), x.get(q, 0)
            elif name == "CX" and all(t.is_qubit_target for t in group):
                b = group[1].value
                x[b] = x.get(b, 0) ^ x.get(q, 0)
                z[q] = z.get(q, 0) ^ z.get(b, 0)
            elif name in _PLAIN or name in _CLEARS:
                if name in _CLEARS:
                    (z if _CLEARS[name] == "Z" else x)[q] = 0
                if name in _PLAIN:
                    count -= 1
                    own = z if _PLAIN[name] == "Z" else x
                    own[q] = own.get(q, 0) ^ sets.get(count, 0)
            else:
                return name
    return ""


def _names(circuit: stim.Circuit) -> tuple[list[int], list[int] | None]:
    """The numbers of the results that make up the observable, and their qubits if each one is the last result of its qubit."""
    (chosen,) = read_circuit(circuit).observables
    qubits: list[int | None] = []
    for ins in circuit.flattened():
        if ins.name in _PLAIN:
            qubits += [t.value for t in ins.targets_copy()]
        else:
            qubits += [None] * stim.Circuit(str(ins)).num_measurements
    last = {q: k for k, q in enumerate(qubits)}
    found = [q for k in chosen if (q := qubits[k]) is not None and last[q] == k]
    return chosen, found if len(found) == len(chosen) else None


@dataclass(frozen=True)
class LastStep:
    """The last step of a derivation about a circuit: from the errors to the results, by Born's rule.

    Attributes:
        head: Lean text that must come before :meth:`theorem`. It reads ``circuit.stim``.
        flips: The observable as Lean text, with the results ``r``.
        compared: What the circuit has, if the observable is compared with a run without noise and is not written with results, or "".
        module: The module of ``LerProof`` with the command that reads the circuit.
    """

    head: str
    flips: str
    compared: str
    module: str = "LoadQuantum"

    def theorem(
        self,
        name: str,
        premise: str,
        binders: str,
        decoder: str,
        shows: str,
        bound: str,
        *,
        silent: bool = True,
    ) -> str:
        """The theorem ``name``, from the theorem ``premise`` with the same bound.

        Args:
            name: The name of the new theorem.
            premise: The theorem about the errors, with its arguments.
            binders: What both theorems are about.
            decoder: The answers of the decoder, as a function of the detectors.
            shows: The proof that the decoder sees these detectors.
            bound: ``.le q`` or ``.ge q``.
            silent: Whether no answer counts: then the event is that the decoder has another answer or
                none, and otherwise that it has another one.
        """
        rule = "none_or_other" if silent else "other"
        event = "∃ a, c = some a ∧" if rule == "other" else "∀ a, c = some a →"
        if self.compared:
            judgement, given, rule, more = "RateCompared", "x", f"compared_{rule}", ""
        else:
            judgement, given, rule, more = "Rate", "r", f"born_{rule}", " run.zero run.names"
        return (
            f"theorem {name}{binders and ' '}{binders} :\n"
            f"    run.source.{judgement} run.qubits {decoder}\n"
            f"      (fun {given} c => {event} {self.flips} ^^^ a ≠ 0) {bound} :=\n"
            f"  ({premise}).{rule} run.reduces run.fixed {shows}{more}\n"
        )


def last_step(circuit: stim.Circuit) -> LastStep:
    """The last step for this circuit, with names for the results if the observable is an XOR of last results of qubits."""
    large = circuit.num_detectors * circuit.num_qubits > LARGE
    module = "LoadWindows" if large else "LoadQuantum"
    head = (
        f'circuit_quantum{"_by_windows" * large} run "circuit.stim"\nshow_source run "source.txt"\n'
    )
    if why := _not_zero(circuit) or "several observables" * (circuit.num_observables > 1):
        return LastStep(head, "x", why, module)
    chosen, qubits = _names(circuit)
    if qubits:
        shown = sorted(qubits)
        flips = " ^^^ ".join(f"run.source.m r {q}" for q in shown)
        find = "last_results_to" if large else "last_results"
        proof = (
            f"Source.{find} {min(chosen)} {qubits} {shown} rfl (by decide +kernel) (by decide) r"
        )
        says = "the XOR of the last results of these qubits"
    else:
        flips = " ^^^ ".join(f"(r {k}).toNat" for k in chosen)
        proof = f"Source.numbered_results (S := run.source) {chosen} rfl r"
        says = "the XOR of the results with these numbers"
    head += (
        "\n-- Without noise, all detectors and the observable are 0: `run.zero`.\n"
        'circuit_zero_by_windows run "circuit.stim"\n\n'
        if large
        else "\n/-- Without noise, all detectors and the observable are 0. -/\n"
        "theorem run.zero : run.source.valuesOk = true := by decide +kernel\n\n"
    )
    head += (
        f"/-- The observable is {says}. -/\n"
        f"theorem run.names (r : Nat → Bool) : parities r run.source.observables =\n    {flips} :=\n  {proof}\n"
    )
    return LastStep(head, flips, "", module)


def compare(folder: Path, circuit: stim.Circuit) -> None:
    """Raise :class:`LeanError` if the last step of a derivation is about another circuit. ``show_source`` has written
    the circuit to ``source.txt`` in ``folder``.
    """
    if wrong := _differences(folder / "source.txt", circuit):
        raise lean.LeanError("the theorem is about another circuit: " + "; ".join(wrong[:3]))


__all__ = ["LastStep", "compare", "last_step", "source_lines"]
