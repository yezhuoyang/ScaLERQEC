"""Exact and fast sampling of noisy Clifford circuits.

    model = FaultModel("surface.stim")              # a file, circuit text, or a stim.Circuit
    det, obs = model.sample(1_000_000, seed=1)      # bit-packed, as from Stim with bit_packed=True

The circuit may contain any noise that Stim knows. It is compiled once into a *fault table*: every
independent fault becomes a set of flipped detectors and observables that is applied N times, where
N is a Poisson number. Only the parity of N matters, and a Poisson variable is odd with probability
(1 - exp(-2 * rate)) / 2, so rate = -log(1 - 2p) / 2 reproduces a fault of probability p exactly.
"""

from __future__ import annotations

import operator
import os
import re
import secrets
from collections.abc import Iterator
from typing import TypeAlias

import numpy as np
import stim

from . import _engine

CircuitLike: TypeAlias = stim.Circuit | str | os.PathLike[str]
# A stim.Circuit cannot have T gates, so it has S gates with the tag "T" in their place, as in other
# simulators. A tag can have more words.
TAGGED = re.compile(r"(?mi)^(\s*)(?:S|SQRT_Z)(_DAG)?\[T(?: ([^\]]*))?\]")
OPEN = re.compile(r"\s*\w+\[[^\]]*\Z")
PLAIN = re.compile(r"(?m)^(\s*)T(_DAG)?(?:\[([^\]]*)\])?(?=\s)")


def circuit_text(circuit: CircuitLike) -> str:
    """The text of a circuit given as a stim.Circuit, as text, or as the path of a file.

    ``S[T]`` in it becomes ``T``.
    """
    text = closed(_written(circuit))
    return (
        TAGGED.sub(lambda m: f"{m[1]}T{m[2] or ''}" + f"[{m[3]}]" * bool(m[3]), text)
        if "[T" in text or "[t" in text
        else text
    )


def closed(text: str) -> str:
    """The same text, unless it ends within a tag, as ``H[a`` does: Stim 1.15 never returns from it,
    and takes more memory all the time. With a line break behind it, Stim refuses it like this.
    """
    if OPEN.match(text, text.rfind("\n") + 1):
        raise ValueError("A tag wasn't closed with ']' before the end of the line.")
    return text


def for_stim(text: str) -> str:
    """The same text with ``S[T]`` in place of every ``T``, so that Stim can read it."""
    return PLAIN.sub(lambda m: f"{m[1]}S{m[2] or ''}[T" + f" {m[3]}" * bool(m[3]) + "]", text)


def clifford_circuit(
    circuit: CircuitLike, user: str, advice: str = "logical_error_rate can simulate it"
) -> stim.Circuit:
    """The circuit for a function that lets Stim calculate, and so needs a Clifford circuit.

    Stim reads ``S[T]``, which means a T gate here, as S. So every such function has to call this
    one first, with its own name as `user` for the message, which ends with the `advice`.

    Raises:
        ValueError: If the circuit has T gates or other rotations, or leakage, or if it is no
            circuit.
    """
    if isinstance(circuit, stim.Circuit):
        if not TAGGED.search(str(circuit)):
            return circuit
    else:
        text = circuit_text(circuit)
        try:
            return stim.Circuit(text)
        except ValueError:
            info = _engine.circuit_info(text)  # its own message says which line is wrong
            if info["clifford"] and not info["leakage"]:
                raise
    raise ValueError(
        f"{user} needs a Clifford circuit, and this one has T gates, other rotations or leakage. "
        f"{advice}"
    )


def _written(circuit: CircuitLike) -> str:
    if isinstance(circuit, stim.Circuit):
        return "\n".join(_lines(circuit))
    if not isinstance(circuit, (str, os.PathLike)):
        raise TypeError(
            "expected a stim.Circuit, the text of a circuit or a path, not "
            f"{type(circuit).__name__}"
        )
    if os.path.isdir(circuit):
        raise IsADirectoryError(f"cannot read {circuit}: this is a folder")
    if isinstance(circuit, str) and ("\n" in circuit or not os.path.isfile(circuit)):
        if "\n" not in circuit and not re.match(r"\s*(#|$|\w+([\s\[(]|$))", circuit):
            raise FileNotFoundError(f"no such file, and not a circuit either: {circuit!r}")
        return circuit
    with open(circuit, "rb") as file:
        # `stim gen ... > file` in the Windows PowerShell writes UTF-16
        wide = file.read(2) in (b"\xff\xfe", b"\xfe\xff")
    with open(circuit, encoding="utf-16" if wide else "utf-8-sig") as file:
        return file.read()


def _lines(circuit: stim.Circuit) -> Iterator[str]:
    # str(circuit) rounds noise arguments to six digits, so write them out in full.
    for instruction in circuit:
        if isinstance(instruction, stim.CircuitRepeatBlock):
            yield f"REPEAT {instruction.repeat_count} {{"
            yield from _lines(instruction.body_copy())
            yield "}"
            continue
        line, args = str(instruction), instruction.gate_args_copy()
        if args:  # targets contain no parentheses, so the last pair holds the arguments
            line = f"{line[: line.rindex('(')]}({', '.join(map(repr, args))}){line[line.rindex(')') + 1 :]}"
        yield line


def _checked(name: str, value: int, limit: int = 2**64) -> int:
    value = operator.index(value)  # raises a TypeError for 1.5
    if not 0 <= value < limit:
        raise ValueError(f"{name} is {value}, but it must be at least 0 and less than {limit}")
    return value


class FaultModel:
    """The faults of a noisy Clifford circuit, and samplers for them.

    Flips are relative to the noiseless circuit, as in Stim's detector samplers. Shots depend only
    on `seed` and their position, not on the number of threads (0: as many as pay off).
    """

    def __init__(self, circuit: CircuitLike):
        self.text = circuit_text(circuit)
        try:
            self.table = _engine.compile_circuit(self.text)
        except ValueError:
            clifford_circuit(self.text, "FaultModel")  # raises if this is the reason
            raise
        self.num_detectors: int = self.table.detectors
        self.num_observables: int = self.table.observables
        self.rates: np.ndarray = self.table.rate
        self.total_rate = float(self.rates.sum())
        self._sampler: _engine.Sampler | None = None

    def __reduce__(self):  # compiling the text again takes less time than sending the table
        return FaultModel, (self.text,)

    @property
    def sampler(self) -> _engine.Sampler:
        """The sampler of the engine for these faults, made when it is first needed."""
        if self._sampler is None:
            self._sampler = _engine.Sampler(self.table)
        return self._sampler

    def sample(
        self,
        shots: int,
        seed: int | None = None,
        first: int = 0,
        threads: int = 0,
        out: tuple[np.ndarray | None, np.ndarray | None] = (None, None),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Bit-packed detector and observable flips, one row of bytes per shot (lowest bit first).

        Shots first ... first + shots - 1 of the stream `seed`; `first` must be a multiple of
        `chunk_shots`. Without a seed, every call gives fresh shots. `out` are arrays to be filled
        and returned, for example those of the previous batch: to get new memory for a large batch
        can take longer than to sample it.
        """
        seed = secrets.randbits(64) if seed is None else _checked("seed", seed)
        return self.sampler.bytes(
            _checked("shots", shots),
            seed,
            _checked("first", first),
            _checked("threads", threads, 2**16),
            *out,
        )

    @property
    def chunk_shots(self) -> int:
        """The number of shots that are drawn together, see :meth:`sample`."""
        return self.sampler.chunk_shots

    def split(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The bit-packed detectors and observables of rows of 64-bit words from a sampler of this
        model.
        """
        layout = self.sampler.layout
        data = np.ascontiguousarray(rows).view(np.uint8).reshape(len(rows), 8 * layout.words)
        return data[:, : layout.det_bytes], data[
            :, layout.det_bytes : layout.det_bytes + layout.obs_bytes
        ]


class CompiledDetectorSampler:
    """Drop-in replacement for the object that stim.Circuit.compile_detector_sampler returns.

    `sample` has the options and output formats of Stim's method. The other methods of Stim's object
    are missing: write files with stim.write_shot_data_file.
    """

    def __init__(
        self, circuit: CircuitLike | FaultModel, *, seed: int | None = None, threads: int = 0
    ):
        self.model = circuit if isinstance(circuit, FaultModel) else FaultModel(circuit)
        self._seed = secrets.randbits(64) if seed is None else _checked("seed", seed)
        self._threads = threads
        self._next = 0

    def __reduce__(self):  # as in Stim
        raise TypeError(
            "a copy of a sampler would repeat the same shots; send the circuit or its FaultModel, "
            "and another seed"
        )

    def sample(
        self,
        shots: int,
        *,
        prepend_observables: bool = False,
        append_observables: bool = False,
        separate_observables: bool = False,
        bit_packed: bool = False,
        dets_out: np.ndarray | None = None,
        obs_out: np.ndarray | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Fresh shots at every call, in the formats of Stim's method of the same name.

        A row holds one shot: the detectors, preceded or followed by the observables if asked for.
        With bit_packed=True it is a row of bytes, lowest bit first. separate_observables=True
        returns the observables as a second array. dets_out and obs_out are arrays to be filled and
        returned.
        """
        if separate_observables and (prepend_observables or append_observables):
            raise ValueError(
                "separate_observables=True excludes prepend_observables=True and "
                "append_observables=True"
            )
        model = self.model
        layout, direct = (
            model.sampler.layout,
            bit_packed and not (prepend_observables or append_observables),
        )
        out = (
            _filled(direct, dets_out, (shots, layout.det_bytes)),
            _filled(direct, obs_out, (shots, layout.obs_bytes)),
        )
        det, obs = model.sample(shots, self._seed, self._next, self._threads, out)
        self._next += -(-len(det) // model.chunk_shots) * model.chunk_shots
        if prepend_observables or append_observables or not bit_packed:
            flips = [unpack(det, model.num_detectors)]
            others = unpack(obs, model.num_observables)
            bits = np.concatenate(
                [others] * bool(prepend_observables) + flips + [others] * bool(append_observables),
                axis=1,
            )
            det, obs = (
                (np.packbits(bits, axis=1, bitorder="little"), obs)
                if bit_packed
                else (bits, others)
            )
        det = _store("dets_out", dets_out, det)
        obs = _store("obs_out", obs_out, obs)
        return (det, obs) if separate_observables else det


def _filled(direct: bool, out: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray | None:
    """`out`, if the engine can write its bytes there.

    Otherwise the results are copied by _store, which also checks `out`.
    """
    fits = (
        direct
        and isinstance(out, np.ndarray)
        and out.dtype == np.uint8
        and out.shape == shape
        and out.flags.carray
    )
    return out if fits else None


def _store(name: str, out: np.ndarray | None, values: np.ndarray) -> np.ndarray:
    if out is None or out is values:
        return values
    if not isinstance(out, np.ndarray) or out.dtype != values.dtype or out.shape != values.shape:
        raise ValueError(
            f"{name} must be a numpy array of type {values.dtype} and shape {values.shape}"
        )
    out[...] = values
    return out


def unpack(packed: np.ndarray, bits: int) -> np.ndarray:
    """Bit-packed rows as booleans."""
    return np.unpackbits(packed, axis=1, count=bits, bitorder="little").view(np.bool_)
