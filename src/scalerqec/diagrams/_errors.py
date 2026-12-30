"""What each error of a circuit does: the detectors and logical values that it flips, by its place in the diagram.

So a click on a star shows its line in the graph, and the mouse on a detector shows all stars that flip it. The places are found by
``stim.Circuit.explain_detector_error_model_errors``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import combinations, islice
from time import monotonic
from typing import Any

import stim

from ._graph import Graph
from ._model import Item, Op, every

ERRORS, ANSWERS = 6000, 2048
"""More errors than this are not looked for, and a page has the answers of a decoder for so many sets of detectors."""
SECONDS = 4.0
"""A slow decoder is not asked any more after this time."""
Flips = tuple[tuple[int, ...], tuple[int, ...]]


def places(circuit: stim.Circuit) -> dict[str, list[str]]:
    """The detectors and logical values that a result belongs to, by the place of its measurement: ``{"3.2:0": ["D1", "L0"]}``."""
    of = list[str]()  # the place of each result
    out = dict[str, dict[str, None]]()
    detectors = 0

    def walk(some: stim.Circuit, path: str) -> None:
        nonlocal detectors
        for i, op in enumerate(some):
            if isinstance(op, stim.CircuitRepeatBlock):
                body = op.body_copy()
                for _ in range(op.repeat_count):
                    walk(body, f"{path}{i}.")
            elif op.num_measurements:
                at = 0
                for group in op.target_groups():
                    of.append(f"{path}{i}:{at}")
                    at += len(group) + (len(group) - 1) * (op.name == "MPP")
            elif op.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
                name = (
                    f"D{detectors}" if op.name == "DETECTOR" else f"L{int(op.gate_args_copy()[0])}"
                )
                detectors += op.name == "DETECTOR"
                for t in op.targets_copy():
                    if t.is_measurement_record_target:
                        out.setdefault(of[t.value], {})[name] = None

    if circuit.num_measurements <= 100_000:
        walk(circuit, "")
    return {k: [*v] for k, v in out.items()}


def happen(circuit: stim.Circuit) -> list[dict[str, Any]]:
    """Every error, with its place, or nothing if there are too many."""
    if circuit.without_noise() == circuit or _many(circuit) > ERRORS:
        return []
    out = dict[tuple[str, str], dict[str, Any]]()
    for found in circuit.explain_detector_error_model_errors(
        reduce_to_one_representative_error=False
    ):
        d = [
            t.dem_target.val
            for t in found.dem_error_terms
            if t.dem_target.is_relative_detector_id()
        ]
        v = [
            t.dem_target.val
            for t in found.dem_error_terms
            if t.dem_target.is_logical_observable_id()
        ]
        for x in found.circuit_error_locations:
            frames, of = x.stack_frames, x.instruction_targets
            place = f"{'.'.join(str(f.instruction_offset) for f in frames)}:{of.target_range_start}"
            turns = [f.iteration_index + 1 for f in frames[1:]]
            name = _name(x) + (f" in turn {', '.join(map(str, turns))}" if turns else "")
            out[place, name] = {"name": name, "on": place, "d": d, "v": v}
    return [*out.values()]


def _name(x: Any) -> str:
    """``XZ(0, 3)`` for a Pauli operator."""
    paulis = [t.gate_target for t in x.flipped_pauli_product]
    letters = "".join("X" if t.is_x_target else "Y" if t.is_y_target else "Z" for t in paulis)
    said = [f"{letters}({', '.join(str(t.value) for t in paulis)})"] if paulis else []
    if x.flipped_measurement:
        said.append(f"result {x.flipped_measurement.record_index} flipped")
    return " and ".join(said) or "an error"


def _many(circuit: stim.Circuit) -> int:
    """About how many errors there are."""
    size = {"DEPOLARIZE1": 3, "DEPOLARIZE2": 7.5, "PAULI_CHANNEL_1": 3, "PAULI_CHANNEL_2": 7.5}
    total = 0.0
    for op in circuit:
        if isinstance(op, stim.CircuitRepeatBlock):
            total += op.repeat_count * _many(op.body_copy())
        elif stim.gate_data(op.name).is_noisy_gate and op.gate_args_copy():
            total += size.get(op.name, 1) * len(op.targets_copy())
    return int(total)


def left(circuit: stim.Circuit, errors: Sequence[Mapping[str, Any]]) -> list[str]:
    """What is left of each error at the end of the circuit: ``XX(3, 7)`` for one on a qubit that measures a check and gives it to two others.

    All errors run at once, each in a shot of its own, and nothing else happens in it.
    """
    where = dict[tuple[tuple[int, ...], tuple[int, ...]], list[tuple[int, str]]]()
    for i, e in enumerate(errors):
        path = tuple(map(int, e["on"].partition(":")[0].split(".")))
        name, _, turns = e["name"].partition(" in turn ")
        where.setdefault((path, tuple(int(t) for t in turns.split(", ") if t)), []).append(
            (i, name)
        )
    sim = stim.FlipSimulator(
        batch_size=len(errors),
        num_qubits=circuit.num_qubits,
        disable_stabilizer_randomization=True,
    )

    def walk(some: stim.Circuit, path: tuple[int, ...], turns: tuple[int, ...]) -> None:
        for i, op in enumerate(some):
            if isinstance(op, stim.CircuitRepeatBlock):
                body = op.body_copy()
                for t in range(op.repeat_count):
                    walk(body, (*path, i), (*turns, t + 1))
                continue
            for shot, name in where.get(((*path, i), turns), ()):
                for letters, qubits in re.findall(r"([XYZ]+)\(([\d, ]+)\)", name):
                    for letter, q in zip(letters, qubits.split(", "), strict=True):
                        sim.set_pauli_flip(letter, qubit_index=int(q), instance_index=shot)
            one = stim.Circuit()
            one.append(op)
            sim.do(one.without_noise())

    walk(circuit, (), ())
    out = []
    for frame in sim.peek_pauli_flips():
        on = {q: "IXYZ"[frame[q]] for q in frame.pauli_indices()}
        out.append(f"{''.join(on.values())}({', '.join(map(str, on))})" if on else "")
    return out


def silent(items: tuple[Item, ...], known: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The errors on one qubit that flip nothing: a star that does nothing should say so."""
    there = {e["on"] for e in known}
    names = {(e["on"], e["name"].partition(" in turn")[0]) for e in known}
    out = []
    for x in every(items):
        if not (isinstance(x, Op) and x.kind == "noise" and x.name):
            continue
        marks = [m for m in x.marks if m.sign not in ("bit", "box", "leaked") and "L" not in m.sign]
        if len(marks) > 1 and x.name in there:
            continue
        for m in marks:
            for letter in m.sign:
                if (x.name, name := f"{letter}({m.wire})") not in names:
                    out.append({"name": name, "on": x.name, "d": [], "v": []})
    return out


def answers(model: Any, some: Sequence[Sequence[int]], decoder: Any = None) -> Mapping[str, Any]:
    """What a decoder says about these errors, and about each two of them. Without another one, it is PyMatching.

    Args:
        model: The errors in parts.
        some: The detectors that each error flips.
        decoder: A `scalerqec.Decoder`.
    """
    import numpy as np

    if model.num_observables > 30 or not model.num_observables:
        return {}
    ask = _asked(model, decoder)
    if ask is None:
        return {}
    sets: dict[tuple[int, ...], frozenset[int]] = {(): frozenset()}
    for d in some:
        sets.setdefault(tuple(sorted(d)), frozenset(d))
    for a, b in islice(combinations([*sets.values()], 2), 8 * ANSWERS):
        if len(sets) >= ANSWERS:
            break
        sets.setdefault(tuple(sorted(a ^ b)), a ^ b)
    asked = [*sets][:ANSWERS]
    shots = np.zeros((len(asked), model.num_detectors), np.uint8)
    for row, d in zip(shots, asked, strict=True):
        row[[*d]] = 1
    found, start = np.zeros((0, model.num_observables), np.uint8), monotonic()
    for i in range(0, len(shots), 64):
        try:
            found = np.vstack([found, ask(shots[i : i + 64])])
        except ValueError:  # a set of detectors that no errors have
            return {}
        if monotonic() - start > SECONDS:
            break
    weights = 1 << np.arange(found.shape[1])
    return {
        "decoder": decoder.name if decoder else "PyMatching",
        "answer": "L",
        "answers": {
            ",".join(map(str, d)): int(row @ weights) for d, row in zip(asked, found, strict=False)
        },
        "happens": None,
        "none": True,
        "event": "a logical error",
    }


def _asked(model: Any, decoder: Any) -> Callable[[Any], Any] | None:
    """A function from 0 or 1 for each detector to 0 or 1 for each observable."""
    import numpy as np

    if decoder is not None:

        def ask(shots: Any) -> Any:
            found = decoder(np.packbits(shots, axis=1, bitorder="little"))
            return np.unpackbits(found, axis=1, count=model.num_observables, bitorder="little")

        return ask
    import pymatching

    try:
        return pymatching.Matching.from_detector_error_model(model).decode_batch
    except ValueError:
        return None


def play(
    errors: Sequence[dict[str, Any]], graph: Graph, model: Any, decoder: Any = None
) -> dict[str, Any]:
    """What a page needs to show what a click on a star does. `model` has the errors in parts, as a decoder for graphs takes them."""
    parts = dict[Flips, list[list[list[int]]]]()
    for line in model.flattened():
        if line.type != "error":
            continue
        pieces: list[tuple[set[int], set[int]]] = [(set(), set())]
        for t in line.targets_copy():
            if t.is_separator():
                pieces.append((set(), set()))
            else:
                pieces[-1][t.is_logical_observable_id()].symmetric_difference_update({t.val})
        if len(pieces) > 1:
            whole = [set[int](), set[int]()]
            for piece in pieces:
                for total, new in zip(whole, piece, strict=True):
                    total ^= new
            key = tuple(sorted(whole[0])), tuple(sorted(whole[1]))
            parts.setdefault(key, [[sorted(d), sorted(v)] for d, v in pieces])
    every_ = [
        {**e, "parts": p} if (p := parts.get((tuple(sorted(e["d"])), tuple(sorted(e["v"]))))) else e
        for e in errors
    ]
    return {
        "detectors": [*graph.names],
        "values": [*graph.values],
        "errors": every_,
        "edges": [[[*e.detectors], [*e.values]] for e in graph.errors],
        "begin": [],
        **answers(model, [e["d"] for e in errors], decoder),
    }


__all__ = ["happen", "left", "places", "play", "silent"]
