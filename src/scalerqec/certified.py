"""Decoders that are proved programs, compiled to machine code.

The programs are written in DecoderIR, a small language that is defined in Lean, and a compiler that
is proved translates them to instructions for the processor RV32IM. The C++ engine executes these
instructions for every shot. So a theorem about the program is a theorem about what runs.

:class:`CertifiedMatching` matches, and a program checks each of its answers:

    decoder = CertifiedMatching(circuit.detector_error_model(decompose_errors=True))
    predicted = decoder.decode_batch(detectors)      # as with pymatching.Matching
    print(decoder.specified.review)

An answer of minimum weight can be proved with a few numbers, the *hills* of the blossom algorithm.
A program of 208 instructions checks them for every shot, and the decoder only gives answers that
this program accepts. Whatever is proposed to it, what it accepts has minimum weight: this is the
theorem. So a theorem about all minimum-weight decoders is a theorem about this decoder.

:class:`CertifiedCorrelated` does the same for correlated matching, which matches twice. For errors
that flip any number of detectors there is :class:`.searched.CertifiedHypergraph`, which works in the
same way with another program.

:class:`CompiledDecoder` runs a program that decodes without help. :class:`CompiledBpOsd` is BP+OSD.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import cache, cached_property, partial
from typing import TYPE_CHECKING, Any

import numpy as np
import stim
from pymatching import Matching

from . import _engine, decoder_ir, riscv
from .bp_osd import BpOsd
from .decoder_text import written
from .matching import Edge, Rule, Unsupported, correlated_graph, matching_graph

if TYPE_CHECKING:
    from .decoder_lean import CircuitProof
    from .specified import Specified

MOST = 32
"""Observables: their flips are one word of the program."""
_CELLS = 64  # words before the tables of BP+OSD: sizes, addresses and variables


class Refused(RuntimeError):
    """The proved program did not accept the proposal for a shot, so there is no answer.

    This would be an error in the search for corrections. It has never been seen. The message lists
    the detectors that fired. With them and the model of the decoder, it can be repeated.
    """


@cache
def machine_code(name: str) -> np.ndarray:
    """The RV32IM instructions of one of our programs, as 32-bit words, compiled from its text.

    :mod:`scalerqec.decoders` has the texts, and the proofs that the compiler in
    ``written/lean/DecoderProof/Compile.lean``, which is proved, makes the same instructions.

    Args:
        name: ``Matching``, ``TwoPass``, ``Search`` or ``BpOsd``.
    """
    code = decoder_ir.compile_program(written(name).program())
    code.setflags(write=False)  # all decoders with this program share it
    return code


def digest(code: np.ndarray) -> str:
    """The SHA-256 of machine code, as it is in the memory of a processor."""
    return hashlib.sha256(np.asarray(code, dtype="<u4").tobytes()).hexdigest()


class _OnProcessor(ABC):
    """What decoders with machine code have in common.

    Attributes:
        name: What to call it.
        code: The machine code, as 32-bit words.
        shots: How many shots have been decoded.
        steps: How many instructions the program has executed for them.
    """

    name: str
    num_detectors: int
    num_observables: int
    code: np.ndarray
    shots: int = 0
    steps: int = 0

    _ours = ""
    """Its function in :mod:`scalerqec.decoders`, if it has one."""

    @property
    def specified(self) -> Specified | None:
        """What it promises, with the whole program and the proof, if it is one of our decoders or
        comes from a text.
        """
        from . import decoders

        found: Specified | None = getattr(decoders, self._ours)() if self._ours else None
        return found

    @abstractmethod
    def _run(self, det: np.ndarray, threads: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run the program in the engine for packed syndromes: its answers, its verdicts (0 for an
        answer), and how many instructions it took.
        """

    @abstractmethod
    def _memory(self, det: np.ndarray) -> list[int]:
        """The memory at the start for one packed syndrome, without the engine."""

    @abstractmethod
    def _refused(self, det: np.ndarray, shot: int) -> Exception:
        """Why there is no answer for the packed syndrome of this shot."""

    def _packed(self, shots: np.ndarray, packed: bool) -> np.ndarray:
        shots = np.asarray(shots)
        width = (self.num_detectors + 7) // 8 if packed else self.num_detectors
        if shots.ndim != 2 or shots.shape[1] != width:
            raise ValueError(f"expected an array of shape (shots, {width}), not {shots.shape}")
        return shots if packed else np.packbits(shots, axis=1, bitorder="little")

    def decode_batch(
        self,
        shots: np.ndarray,
        *,
        bit_packed_shots: bool = False,
        bit_packed_predictions: bool = False,
        threads: int = 1,
    ) -> np.ndarray:
        """The predicted observables of each shot, for an array of detectors with one row for each
        shot; as in ``pymatching.Matching.decode_batch``. threads=0 chooses the number of threads.

        Raises:
            ValueError: if no errors of the model explain a shot.
            Refused: if the program gave no answer for a shot.
        """
        det = self._packed(shots, bit_packed_shots)
        predicted, verdict, steps = self._run(det, threads)
        if verdict.any():
            shot = int(np.flatnonzero(verdict)[0])
            raise self._refused(det[shot], shot)
        self.shots += len(det)
        self.steps += int(steps.sum())
        return (
            predicted
            if bit_packed_predictions
            else np.unpackbits(predicted, axis=1, count=self.num_observables, bitorder="little")
        )

    def replay(self, shots: np.ndarray, *, bit_packed_shots: bool = False) -> int:
        """Run the program once more for these shots, on the slow processor in
        :mod:`scalerqec.riscv`, and compare everything with the engine: the answers, the registers
        at the end, and the number of instructions. This tests the processor in the engine and the
        way in which the engine fills the memory.

        Returns:
            How many instructions both have executed.

        Raises:
            RuntimeError: if there is a difference.
        """
        det, total = self._packed(shots, bit_packed_shots), 0
        for row, answer, verdict, steps in zip(det, *self._run(det, 1), strict=True):
            registers, count = riscv.run(self.code, self._memory(row))
            predicted = int.from_bytes(answer.tobytes(), "little")
            expected = registers[24] if registers[1] else 0
            if (registers[1], expected, count) != (int(verdict == 0), predicted, steps):
                raise RuntimeError(
                    "the processor in the C++ engine and the one in scalerqec.riscv disagree about the "
                    f"syndrome {' '.join(map(str, _fired(row)))}: one of them has an error, please report it"
                )
            total += count
        return total


def _fired(det: np.ndarray) -> list[int]:
    """The detectors of a packed syndrome."""
    return [int(d) for d in np.flatnonzero(np.unpackbits(det, bitorder="little"))]


class CompiledDecoder(_OnProcessor):
    """A decoder that is one program, without help from the outside.

    The memory has the tables of the program first, and then the syndrome, packed into 32-bit words.
    The program puts its answer into the register ``x24``.

    Attributes:
        can_fail: Whether a shot without an answer is counted as a logical error, instead of raising one.
    """

    can_fail = False

    def __init__(
        self,
        code: np.ndarray,
        detectors: int,
        observables: int = 1,
        *,
        tables: Sequence[int] | np.ndarray = (),
        name: str = "compiled program",
    ):
        """Prepare a program for the engine.

        Args:
            code: The machine code, as 32-bit words.
            detectors: How many detectors a syndrome has.
            observables: How many observables the program predicts, at most 32.
            tables: The memory before the syndrome.
            name: What to call it in messages.
        """
        if not 0 <= observables <= MOST:
            raise ValueError(f"the answer has at most {MOST} observables, not {observables}")
        self.code = np.asarray(code, dtype=np.uint32)
        self.num_detectors, self.num_observables, self.name = detectors, observables, name
        self._tables = np.asarray(tables, dtype=np.uint32)
        self._start = np.append(self._tables, np.zeros((detectors + 31) // 32, dtype=np.uint32))
        self._processor = _engine.Processor(self.code)

    def __reduce__(self) -> tuple:
        rebuild: Callable = partial(type(self), tables=self._tables, name=self.name)
        return rebuild, (self.code, self.num_detectors, self.num_observables)

    def _run(self, det: np.ndarray, threads: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        place, count = len(self._tables), self.num_observables
        return self._processor.decode(self._start, place, det, count, threads)

    def attempt(self, det: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The predictions for packed syndromes, packed, and which of them have no answer. Their
        predictions are zero.
        """
        predicted, verdict, steps = self._run(det, 1)
        self.shots += len(det)
        self.steps += int(steps.sum())
        predicted[verdict != 0] = 0
        return predicted, verdict != 0

    def _memory(self, det: np.ndarray) -> list[int]:
        syndrome = sum(1 << d for d in _fired(det))
        words = (self.num_detectors + 31) // 32
        return [*self._tables.tolist(), *(syndrome >> 32 * i & 0xFFFFFFFF for i in range(words))]

    def _refused(self, det: np.ndarray, shot: int) -> Exception:
        fired = " ".join(map(str, _fired(det)))
        return Refused(
            f"{self.name} has no answer for shot {shot}, with the detectors that fired: {fired}"
        )


_GOLDEN, _ALL = 0x9E3779B97F4A7C15, 2**64 - 1


def _mix(z: int) -> int:
    """``mix`` in ``streams.hpp``."""
    z &= _ALL
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9 & _ALL
    z = (z ^ z >> 27) * 0x94D049BB133111EB & _ALL
    return z ^ z >> 31


def _rounded(x: float) -> int:
    """The nearest integer to a positive number, and the larger one if there are two."""
    low = math.floor(x)
    return low + (x - low >= 0.5)


@dataclass(frozen=True)
class BpOsdModel:
    """The errors and the options of BP+OSD as whole numbers: ``Model`` in ``BpOsd.lean``.

    Attributes:
        checks: The number of detectors.
        columns: For each error the detectors that it flips, its observables as bits, its prior, its
            weight and the largest message to it.
        starts: For each start the number of iterations, the factor of the messages, what the first
            factor is short of it, and the order of the detectors.
        order: How many columns are flipped in pairs, or are in the sets of ``osd_e``.
        further: How many pivots there are beyond those that explain the syndrome.
        parallel: Whether all checks send their messages at once.
        kind: The number of the kind of ordered statistics decoding in ``bp_osd.OSD``.
    """

    checks: int
    columns: list[tuple[list[int], int, int, int, int]]
    starts: list[tuple[int, int, int, list[int]]]
    order: int
    further: int
    parallel: bool
    kind: int

    @classmethod
    def of(cls, decoder: BpOsd) -> BpOsdModel:
        """The numbers with which the engine computes."""
        start, bits, probability = decoder.errors
        d, columns = decoder.num_detectors, []
        for i, j, p in zip(start, start[1:], probability):
            checks, odds = [b for b in bits[i:j] if b < d], math.log1p(-p) - math.log(p)
            flips = sum(1 << b - d for b in bits[i:j] if b >= d)
            prior, weight = min(16383, _rounded(64 * odds)), _rounded(2**20 * odds)
            columns.append((checks, flips, prior, weight, (32767 - prior) // len(checks)))
        iterations, scales, order, further, parallel, kind = decoder.settings
        starts = []
        for s, (most, scale) in enumerate(zip(iterations, scales, strict=True)):
            keys = [_mix((s << 32 | c) + _GOLDEN) if s else c for c in range(d)]
            turns = sorted(range(d), key=keys.__getitem__)
            starts.append((most, _rounded(32768 * (scale or 1)), 0 if scale else 32768, turns))
        return cls(d, columns, starts, order, further, parallel, kind)

    def tables(self) -> list[int]:
        """The memory of the program before the syndrome: ``Model.tables``."""
        d, n, starts = self.checks, len(self.columns), len(self.starts)
        near: list[list[int]] = [[] for _ in range(d)]
        for j, column in enumerate(self.columns):
            for c in column[0]:
                near[c].append(j)
        entries, best, words = sum(map(len, near)), max(self.order, 1), (d + 31) // 32
        lengths = [d + 1, entries, n + 1, entries, n, n, n, n, 4 * starts, starts * d, 32]
        lengths += [n, n, n, d, entries, n, d, d, n, n, n, n, 16, d * words, words, words, words]
        lengths += [d, n, n, n, best + 1, best * words]
        place = list(itertools.accumulate(lengths, initial=_CELLS))
        header = [d, n, starts, best, self.further, int(self.parallel), sum(map(bool, near)), words]
        header += [*place[:9], place[34], *place[10:15], entries + 3 * n + 2 * d, *place[15:34]]
        # the turns of all loops in two words, and the size of the memory
        header += [2**32 - 1, 2**32 - 1, place[34] + words]
        checks, flips, prior, weight, limit = zip(*self.columns) if n else ((),) * 5
        # the place of a bit, by the first five bits of its product with a constant
        places = sorted(range(32), key=lambda k: (0x077CB531 << k & 0xFFFFFFFF) >> 27)
        return [
            *(header + [0] * (_CELLS - 2 - len(header)) + [self.kind, self.order]),
            *itertools.accumulate(map(len, near), initial=0),
            *itertools.chain(*near),
            *itertools.accumulate(map(len, checks), initial=0),
            *itertools.chain(*checks),
            *(*prior, *limit, *weight, *flips),
            *(x for s, start in enumerate(self.starts) for x in (*start[:3], place[9] + s * d)),
            *itertools.chain(*(start[3] for start in self.starts)),
            *places,
            *([0] * (place[34] - place[11])),
        ]

    def text(self) -> str:
        """This model as a term of Lean."""
        columns = ",\n    ".join(
            str((*c,)).replace("(", "⟨").replace(")", "⟩") for c in self.columns
        )
        starts = ",\n    ".join(str(s).replace("(", "⟨").replace(")", "⟩") for s in self.starts)
        return (
            f"⟨{self.checks}, [\n    {columns}], [\n    {starts}],\n"
            f"  {self.order}, {self.further}, {str(self.parallel).lower()}, {self.kind}⟩"
        )


class CompiledBpOsd(CompiledDecoder):
    """BP+OSD as one program in DecoderIR, compiled to machine code. It is the decoder
    :class:`scalerqec.bp_osd.BpOsd` of the engine: the same integers, the same steps, the same
    options, and so the same answers, but more slowly.

    The program is a definition in Lean (``BpOsd.program`` in ``BpOsd.lean``), and it is one for all
    codes: the errors and the options are tables in its memory. That the C++ code of
    :class:`~scalerqec.bp_osd.BpOsd` gives the same answers is tested, not proved.

    Attributes:
        model: The whole numbers with which the program computes.
    """

    def __init__(self, model: stim.DetectorErrorModel, **options: Any):
        """Prepare the program for a detector error model.

        Args:
            model: Every error may flip any number of detectors.
            options: Those of :class:`scalerqec.bp_osd.BpOsd`.
        """
        engine = BpOsd(model, **options)
        self._made, self.can_fail = (model, options), engine.can_fail
        self.model = BpOsdModel.of(engine)
        super().__init__(
            machine_code("BpOsd"),
            model.num_detectors,
            model.num_observables,
            tables=self.model.tables(),
            name=engine.name,
        )

    @property
    def specified(self) -> Specified:
        """What it promises, with the whole program and the proof."""
        from . import decoders

        return decoders.bp_osd(**self._made[1])

    @cached_property
    def proof(self) -> CircuitProof:
        """What is proved about it for this circuit. ``proof.check()`` asks Lean."""
        from .decoder_lean import CircuitProof

        return CircuitProof(self)

    def __reduce__(self) -> tuple:
        model, options = self._made
        return partial(type(self), **options), (model,)


class _Proposed(_OnProcessor):
    """What the decoders have in common in which a program checks the proposals of a matching."""

    edges: list[Edge]
    longest: int = _engine.CheckedMatching.longest
    """The largest number of words of a proposal."""
    _model: stim.DetectorErrorModel
    _engine: Any

    def _prepare(self, model: stim.DetectorErrorModel) -> None:
        if not isinstance(model, stim.DetectorErrorModel):
            raise TypeError(
                "expected a stim.DetectorErrorModel, such as circuit.detector_error_model(), not "
                f"{type(model).__name__}"
            )
        self._model = model
        self.num_detectors = model.num_detectors
        self.num_observables = model.num_observables
        if self.num_observables > MOST:
            raise Unsupported(
                f"{self.name} knows at most {MOST} observables, not {self.num_observables}"
            )

    def _graph(self) -> tuple:
        """The graph for the engine."""
        n = self.num_detectors
        return (
            n,
            self.num_observables,
            [e.detectors[0] for e in self.edges],
            [e.detectors[1] if len(e.detectors) == 2 else n for e in self.edges],
            [e.weight for e in self.edges],
            [sum(1 << k for k in e.observables) for e in self.edges],
        )

    @cached_property
    def _entries(self) -> tuple[list[int], list[list[tuple[int, int]]]]:
        """The records of the edges, and for each detector the other end and the number of its
        edges.
        """
        n = self.num_detectors
        near: list[list[tuple[int, int]]] = [[] for _ in range(n)]
        records: list[int] = []
        for number, edge in enumerate(self.edges):
            ends = edge.detectors if len(edge.detectors) == 2 else (*edge.detectors, n)
            records += [*ends, 2 * edge.weight, sum(1 << k for k in edge.observables)]
            for a, b in {ends, ends[::-1]}:
                if a < n:
                    near[a].append((b, number))
        return records, near

    def _image(self, fired: list[int], words: list[int], start: int = 0) -> list[int]:
        """`Checker.image` in Certified.lean, part by part: the memory for a pass."""
        n, m = self.num_detectors, len(self.edges)
        records, near = self._entries
        lists = start + 8 + 4 * m
        first = lists + 2 * n
        marks = first + 2 * sum(map(len, near))
        heights = marks + n + 1
        rooms = heights + n + 1
        heads: list[int] = []
        entries: list[int] = []
        for row in near:
            heads += [first + len(entries), len(row)]
            entries += [x for b, number in row for x in (b, rooms + number)]
        return [
            *(n, marks, heights, rooms + m, len(words), start + 8, lists, m),
            *(records + heads + entries + [0] * (2 * n + 2)),
            *(2 * edge.weight for edge in self.edges),
            *(len(fired), *fired, *words),
        ]

    def _run(self, det: np.ndarray, threads: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self._engine.decode(det, threads)

    def _memory(self, det: np.ndarray) -> list[int]:
        return self._image(_fired(det), self._engine.propose(det).tolist())

    def _refused(self, det: np.ndarray, shot: int) -> Exception:
        proposed = self._engine.propose(det)
        if not all(map(len, proposed if isinstance(proposed, tuple) else (proposed,))):
            return ValueError(f"no errors of the model explain the detectors of shot {shot}")
        return Refused(
            f"the proved program refused the correction for shot {shot}, so there is no answer. "
            "The search for corrections in the C++ engine has an error; the circuit and the "
            "other answers are not affected. Please report it with the circuit, the seed of the "
            f"run, and the detectors that fired: {' '.join(map(str, _fired(det)))}"
        )


def _table(rules: list[Rule]) -> np.ndarray:
    """The rules for the engine."""
    return np.array(rules, dtype=np.uint32).reshape(-1, 3)


class CertifiedMatching(_Proposed):
    """Minimum-weight perfect matching with a proof for each answer.

    It works on the same graph as ``pymatching.Matching``, with the same integer weights, and finds
    corrections of the same weight. If there are several, it may take another one. Each shot has two
    steps: a blossom algorithm in C++ proposes a correction and the proof that no other one weighs
    less, and a program in RV32IM machine code checks both. Only the program counts for the theorem.

    Attributes:
        edges: The graph. The proof of an answer is about these weights.
    """

    name = "certified matching"
    _ours = "matching"

    def __init__(self, model: stim.DetectorErrorModel, *, edges: list[Edge] | None = None):
        """Prepare the decoder for a detector error model.

        Args:
            model: Every error, or every part of an error, flips at most two detectors.
            edges: The matching graph, if it is known already.

        Raises:
            Unsupported: if the model has no matching graph with positive weights, or more than 32
                observables.
        """
        self._prepare(model)
        self.edges = matching_graph(model) if edges is None else edges
        self.code = machine_code("Matching")
        self._engine = _engine.CheckedMatching(*self._graph(), self.code)

    def __reduce__(self) -> tuple:
        return partial(type(self), edges=self.edges), (self._model,)

    @cached_property
    def matcher(self) -> Matching:
        """PyMatching on the same graph. It takes no part in the decoding. `Decoder` asks it for the
        gap of a shot, for example.
        """
        return Matching.from_detector_error_model(self._model)


def connected(detectors: int, edges: Iterable[tuple[Sequence[int], object]]) -> np.ndarray:
    """The detectors that edges connect with an observable, packed as a syndrome.

    Args:
        detectors: How many there are.
        edges: Each with its detectors, and with something that is true if it flips an observable.
    """
    near: dict[int, set[int]] = {}
    left = list[int]()
    for ends, flips in edges:
        for d in ends:
            near.setdefault(d, set()).update(ends)
        left += ends if flips else ()
    found = set[int]()
    while left:
        if (d := left.pop()) not in found:
            found.add(d)
            left += near[d]
    bits = np.zeros(detectors, dtype=np.uint8)
    bits[sorted(found)] = 1
    return np.packbits(bits, bitorder="little")


class CertifiedOneBasis(CertifiedMatching):
    """`CertifiedMatching`, but the program gets only the detectors that the matching graph connects
    with an observable. In a memory these are the detectors of one basis. The others tell nothing
    about the observables in this graph. This is ``"matching on one basis"`` of
    :func:`scalerqec.certify.error_rate`, where such a decoder has a closer lower end.
    """

    name = "certified matching on one basis"

    @cached_property
    def seen(self) -> np.ndarray:
        """The detectors that the program gets, packed as a syndrome."""
        return connected(self.num_detectors, ((e.detectors, e.observables) for e in self.edges))

    def _run(self, det: np.ndarray, threads: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return super()._run(det & self.seen, threads)

    def _memory(self, det: np.ndarray) -> list[int]:
        return super()._memory(det & self.seen)

    def _refused(self, det: np.ndarray, shot: int) -> Exception:
        return super()._refused(det & self.seen, shot)


class CertifiedCorrelated(_Proposed):
    """Correlated matching with a proof for each answer.

    It matches as ``pymatching.Matching`` with ``enable_correlations=True``: the errors that a first
    pass finds make those errors cheaper that often come with them, such as the two parts of a Y
    error, and a second pass matches with the new weights. For each pass a blossom algorithm in C++
    proposes a correction and a proof that it is of minimum weight. One program checks both, and it
    changes the weights in between.

    So every answer is one that the specification of correlated matching allows (``TwoPass`` in
    ``written/lean/DecoderProof/Correlated.lean``). If there are several corrections of minimum weight,
    each pass may take any of them. An answer need not have minimum weight for the weights of the
    circuit, because those of the second pass depend on the first one.

    Attributes:
        edges: The graph of the first pass.
        rules: How the first pass changes the weights.
    """

    name = "certified correlated matching"
    _ours = "two_passes"
    use_correlated_decoding = True  # the same attribute as in sinter
    by_basis = False

    def __init__(
        self,
        model: stim.DetectorErrorModel,
        *,
        graph: tuple[list[Edge], list[Rule]] | None = None,
    ):
        """Prepare the decoder for a detector error model.

        Args:
            model: The one with ``decompose_errors=True``, in which every part of an error flips one
                or two detectors.
            graph: The matching graph and the rules, if they are known already.

        Raises:
            Unsupported: if the model has no matching graph with positive weights, or more than 32
                observables.
        """
        self._prepare(model)
        self.edges, rules = correlated_graph(model) if graph is None else graph
        self.rules = sorted(rules)
        self.code = machine_code("TwoPass")
        self._engine = _engine.CheckedCorrelated(*self._graph(), _table(self.rules), self.code)
        self.longest = self._engine.longest

    def __reduce__(self) -> tuple:
        return partial(type(self), graph=(self.edges, self.rules)), (self._model,)

    @cached_property
    def matcher(self) -> Matching:
        """PyMatching with the same rules. It takes no part in the decoding. `Decoder` asks it which
        detectors matter, for example.
        """
        return Matching.from_detector_error_model(self._model, enable_correlations=True)

    def _memory(self, det: np.ndarray) -> list[int]:
        first, second = self._engine.propose(det)
        return self._both(_fired(det), first.tolist(), second.tolist(), self.longest)

    def _both(
        self, fired: list[int], first: list[int], second: list[int], longest: int
    ) -> list[int]:
        """`Checker.both` in Correlated.lean, part by part: the memory with room for ``longest`` words
        of the first proposal.
        """
        m = len(self.edges)
        start = 8 + 2 * m + 3 * len(self.rules)
        one = self._image(fired, first, start)
        again = start + len(self._image([0] * self.num_detectors, [0] * longest))
        two = self._image(fired, second, again)
        rooms = two[3] - m
        heads: list[int] = []
        entries: list[int] = []
        for cause in range(m):
            mine = [r for r in self.rules if r.cause == cause]
            heads += [8 + 2 * m + len(entries), len(mine)]
            for r in mine:
                entries += [again + 8 + 4 * r.edge + 2, rooms + r.edge, 2 * r.weight]
        fill = [0] * (again - start - len(one))
        return [start, again, 0, 0, 0, 0, 0, m, *heads, *entries, *one, *fill, *two]


class CertifiedByBasis(CertifiedCorrelated):
    """The same. `scalerqec.decoding.Decoder` gives it a model in which each part of an error flips
    detectors of one basis, if that is better.
    """

    by_basis = True

    @property
    def specified(self) -> Specified:
        """What it promises."""
        from . import decoders

        return decoders.two_passes(by_basis=True)
