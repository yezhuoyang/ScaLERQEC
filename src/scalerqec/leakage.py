"""Circuits that Stim cannot read, for all methods of `scalerqec.rare`: leakage, T gates and other
rotations.

    e = experiment(text, transitions={"repump": repump(0.78, 0.10)})
    print(ladder(e, seconds=60))

The circuits are written in Clifft's dialect of Stim's language
(https://github.com/unitaryfoundation/clifft):

    LEAKAGE(p) q ...                      each qubit leaks with probability p, unless it has leaked before
    LEAKAGE_INTERACTION(x, y, z, s) a b   if a has leaked and b has not: X, Y or Z on b, and with probability s b leaks, too
    LEVEL_TRANSITION[name] q ...          jumps between levels, such as the return of a leaked qubit; see `repump`
    HERALD_LEAKAGE_EVENT q ...            a measurement result that tells whether q has leaked
    T, T_DAG, R_X(a), R_ZZ(a), TPP, ...   rotations exp(-i pi a P / 2) about a Pauli operator P; a = 1/4 for T
    CH, CCX, CCZ

A gate or an error that involves a leaked qubit does nothing at all, also not to the other qubit.
(CH, CCX and CCZ are short for several gates; see `docs/leakage.md`.) A leaked qubit reads 1 with
probability `leaked_one`, and a reset brings it back.
"""

from __future__ import annotations

import math
import re
import secrets
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from functools import cached_property, partial
from types import SimpleNamespace
from typing import Any

import numpy as np
import stim

from . import _engine
from .decoding import Decoder
from .postselection import detectors_with, resolved
from .rare.experiment import Experiment
from .sampling import CircuitLike, circuit_text, unpack

Transitions = Mapping[str, Sequence[Sequence[float]] | np.ndarray]

STIM = stim.gate_data()  # the instructions that Stim knows
ESCAPES = str.maketrans({"\\": r"\B", "]": r"\C", "\n": r"\n", "\r": r"\r"})  # in tags
ROTATIONS = {
    "T": "Z",
    "T_DAG": "Z",
    "R_X": "X",
    "R_Y": "Y",
    "R_Z": "Z",
    "R_XX": "XX",
    "R_YY": "YY",
    "R_ZZ": "ZZ",
    "TPP": "",
    "TPP_DAG": "",
    "R_PAULI": "",
}
T = 0.25  # the angle of a T gate, halfway between two Clifford gates
NO_EVENTS = np.zeros(0, np.uint32)


def repump(to_zero: float, to_one: float) -> np.ndarray:
    """The matrix for a LEVEL_TRANSITION[name] that brings a leaked qubit back to 0 or to 1 with
    these probabilities.

    It is Clifft's T[to][from]: the probability to jump from one of the levels 0, 1, leaked from 0,
    leaked from 1, and lost to another one. What is missing to 1 in a column is the probability that
    nothing happens. So T[0][0] is not that: a jump from 0 to 0 destroys a superposition.
    """
    matrix = np.zeros((5, 5))
    matrix[0, 2:4], matrix[1, 2:4] = to_zero, to_one
    return matrix


def _matrices(transitions: Transitions | None) -> dict[str, np.ndarray]:
    if not (transitions is None or hasattr(transitions, "items")):
        raise TypeError(
            'transitions must give a matrix for every name, such as {"heat": matrix} for '
            "LEVEL_TRANSITION[heat]"
        )
    matrices = {name: np.array(matrix, float) for name, matrix in (transitions or {}).items()}
    for name, matrix in matrices.items():
        if matrix.shape != (5, 5) or not ((matrix >= 0) & (matrix <= 1)).all():
            raise ValueError(
                f"transitions[{name!r}] must be a 5 x 5 matrix of probabilities [to][from] for the "
                "levels 0, 1, leaked from 0, leaked from 1, and lost"
            )
    return matrices


def folded(circuit: CircuitLike, transitions: Transitions | None = None) -> str:
    """The circuit that the decoder believes in: the same one in Stim's language, with leakage as
    Pauli noise.

    LEAKAGE(p) becomes DEPOLARIZE1(3 p / 4), which makes the qubit completely random with
    probability p, and the other instructions for leakage are dropped (heralds are 0 then). A
    LEVEL_TRANSITION that makes qubits leak or decay counts like LEAKAGE with the average
    probability of doing so, if `transitions` has its matrix.

    A rotation becomes the nearest Clifford gate and the Pauli error that the rest of the rotation
    amounts to without coherence. T gates lie halfway between two Clifford gates; they become S
    gates, without an error.
    """
    out, matrices = [], _matrices(transitions)
    for line, name, tag, arguments, targets in _instructions(circuit):
        if name in STIM or name[-1] in "{}":
            out.append(_text(name, tag, arguments, targets))
        elif name == "LEAKAGE":
            out.append(_text("DEPOLARIZE1", tag, [0.75 * arguments[0]], targets))
        elif name == "LEVEL_TRANSITION":
            if tag in matrices and (p := float(matrices[tag][:, :2].sum()) / 2):
                out.append(_text("DEPOLARIZE1", tag, [0.75 * p], targets))
        elif name == "HERALD_LEAKAGE_EVENT":
            out.append("MPAD" + " 0" * len(targets))
        elif name in ROTATIONS:
            gates, rest, products = _nearest(name, arguments, targets)
            if 1e-12 < abs(rest) < T - 1e-12:
                gates += [
                    f"E({math.sin(math.pi / 2 * rest) ** 2!r}) {product}" for product in products
                ]
            out += gates
        elif name != "LEAKAGE_INTERACTION":
            raise ValueError(
                f"line {line}: no Clifford gate resembles {name}, so there is no error model to "
                "build a decoder from: "
                "pass a decoder that is built already, or a scalerqec.decoding.Decoder for an "
                "error model of your own"
            )
    return "\n".join(out) + "\n"


def noiseless(circuit: CircuitLike) -> str:
    """The circuit without its noise. Heralds are 0 then."""
    out: list[str] = []
    for line, name, tag, arguments, targets in _instructions(circuit):
        # the lines keep their numbers, for the messages of errors
        out += [""] * (line - 1 - len(out))
        gate = STIM.get(name)
        if name.startswith("HERALD"):
            out.append("MPAD" + " 0" * len(targets))
        elif gate and gate.produces_measurements:
            out.append(_text(name, tag, [], targets))
        elif not (gate and gate.is_noisy_gate) and name not in (
            "LEAKAGE",
            "LEAKAGE_INTERACTION",
            "LEVEL_TRANSITION",
        ):
            out.append(_text(name, tag, arguments, targets))
    return "\n".join(out)


def _without_small_rotations(circuit: str) -> str:
    """The circuit with the nearest Clifford gate in place of every rotation that is no T gate."""
    out: list[str] = []
    for _, name, tag, arguments, targets in _instructions(circuit):
        gates, rest, _ = _nearest(name, arguments, targets) if name in ROTATIONS else ([], T, [])
        out += gates if abs(rest) < T - 1e-12 else [_text(name, tag, arguments, targets)]
    return "\n".join(out)


def _instructions(circuit: CircuitLike) -> Iterator[tuple[int, str, str, list[float], list[str]]]:
    """(line, name, tag, arguments, targets) of every instruction, and of the lines "REPEAT n {" and
    "}" as if they were some.
    """

    def walk(block: list[tuple]) -> Iterator[tuple]:
        for line, name, tag, arguments, targets in block:
            if name == "REPEAT":
                yield line, f"REPEAT {arguments} {{", "", [], []
                yield from walk(targets)
                yield 0, "}", "", [], []
            else:
                yield line, name, tag, arguments, targets

    return walk(_engine.parse_circuit(circuit_text(circuit)))


def _text(name: str, tag: str, arguments: list[float], targets: list[str]) -> str:
    numbers = ", ".join(repr(number).removesuffix(".0") for number in arguments)
    head = (
        name
        + (f"[{tag.translate(ESCAPES)}]" if tag else "")
        + (f"({numbers})" if arguments else "")
    )
    return f"{head} {' '.join(targets).replace('* ', '*')}".rstrip()


def _nearest(
    name: str, arguments: list[float], targets: list[str]
) -> tuple[list[str], float, list[str]]:
    """The nearest Clifford gate to a rotation, what is left of the angle, and the Pauli operators
    that it rotates about.
    """
    angle, basis = (
        arguments[0] if arguments else -T if name.endswith("_DAG") else T,
        ROTATIONS[name],
    )
    if basis:
        targets = [basis[0] + q for q in targets]
        products = [targets[i : i + len(basis)] for i in range(0, len(targets), len(basis))]
    else:
        products = [product.split("*") for product in " ".join(targets).replace("* ", "*").split()]
    # halfway: away from 0, so that T_DAG stays the inverse of T
    quarters = int(math.copysign(abs(2 * angle) + 0.5 + 1e-12, angle))
    gates = ["SPP " + " ".join("*".join(product) for product in products)] * (quarters % 4)
    return gates, angle - quarters / 2, [" ".join(product).replace("!", "") for product in products]


class LeakageModel:
    """The faults of a Clifford circuit with Pauli noise and leakage, and samplers for them; the
    counterpart of `FaultModel`.

    The fault events of a shot are Pauli errors and leaks, one column for every kind and place. All
    other random choices (what a leaked qubit does to its partners, when it returns, what it reads)
    are functions of the seed of the shot. Their probabilities stay as they are when the noise is
    scaled.

    transitions: a matrix for every name in a LEVEL_TRANSITION[name]; see `repump`.
    leaked_one: the probability that a leaked qubit reads 1.
    """

    # of samplers that do not return flips: the outputs without noise, as the bytes of a row
    reference: np.ndarray | None = None

    def __init__(
        self, circuit: CircuitLike, transitions: Transitions | None = None, leaked_one: float = 0.5
    ):
        self.text = circuit_text(circuit)
        self._use(_engine.LeakageSampler(self.text, _matrices(transitions), leaked_one))

    def _use(self, sampler: Any) -> None:
        self.sampler, self.rates, self.total_rate = sampler, sampler.rate, sampler.total_rate
        info = _engine.circuit_info(self.text)
        self.num_detectors: int = info["detectors"]
        self.num_observables: int = info["observables"]

    def sample(
        self, shots: int, seed: int | None = None, first: int = 0, threads: int = 0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Bit-packed flips of the detectors and observables relative to the noiseless circuit, as
        from `FaultModel.sample`.
        """
        det, obs = self.sampler.sample(
            shots, secrets.randbits(64) if seed is None else seed, first, threads
        )[-2:]
        if self.reference is not None:
            det, obs = (
                det ^ self.reference[: det.shape[1]],
                obs ^ self.reference[det.shape[1] :][: obs.shape[1]],
            )
        return det, obs

    def render(self, counts: np.ndarray, events: np.ndarray, seeds: np.ndarray) -> np.ndarray:
        """The same for shots with the given fault events, as rows of 64-bit words (see
        `sampler.layout`).
        """
        rows = self.sampler.render(counts, events, seeds, 1)
        return rows if self.reference is None else rows ^ self.reference.view(np.uint64)

    @cached_property
    def quiet(self) -> np.ndarray | None:
        """All rows that a shot without fault events can have, or None if they are not known."""
        base, path = self.sampler.law(NO_EVENTS, np.zeros(self.sampler.choices, np.uint8))
        if path or len(base) > 13:  # path: a qubit leaks in every shot
            return None
        rows = base[:1]
        for coin in base[1:]:  # what a random result flips
            rows = np.concatenate([rows, rows ^ coin])
        return rows


class NearCliffordModel(LeakageModel):
    """The same for circuits with a few T gates or other rotations, and for all other models of
    leakage.

    Measurements in such circuits can be random even without noise. A flip is a deviation from the
    usual value: the one that the noiseless circuit has in more than 90 % of the shots, or else the
    one it has when the nearest Clifford gates replace the rotations other than T, for these can be
    coherent errors. A detector without a usual value is reported as it is, and an observable
    without one is refused.

    Args:
        circuit: The circuit.
        transitions: They may also act on qubits that have not leaked, treat the leaked levels
            differently, or lose qubits. A jump out of 0 and 1 is a fault event if it is equally
            likely from both. If not, its probability is the same at every noise scale, too.
        leaked_one: One probability, or three for the levels leaked from 0, leaked from 1, and lost.
        postselect: A shot ends as soon as one of these detectors fires, and nothing else is known
            of it.
        max_active: Circuits that need more active qubits are refused; time and memory grow like
            2 ** max_active.
    """

    def __init__(
        self,
        circuit: CircuitLike,
        transitions: Transitions | None = None,
        leaked_one: float | Sequence[float] = 0.5,
        postselect: Iterable[int] = (),
        max_active: int = 20,
    ):
        self.text = circuit_text(circuit)
        options = {
            "transitions": {
                name: matrix.tolist() for name, matrix in _matrices(transitions).items()
            },
            "leaked_readout": _readout(leaked_one).tolist(),
            "max_active": max_active,
        }
        quiet = noiseless(self.text)
        ones, first = _ones(quiet, options)
        if ((ones > 0.1) & (ones < 0.9)).any():
            ones = np.where(
                (ones > 0.1) & (ones < 0.9),
                _ones(_without_small_rotations(quiet), options)[0],
                ones,
            )
        for k, share in enumerate(ones[first:]):
            if 0.1 < share < 0.9:
                raise ValueError(
                    f"observable L{k} is random even without noise: it is 1 in {share:.0%} of the "
                    "shots, so it has no right value"
                )
        # the sampler gives a shot up if one of these is 1
        clear = [d for d in postselect if ones[d] < 0.9]
        self._use(_engine.NearCliffordSampler(self.text, postselect_detectors=clear, **options))
        usual = np.packbits(ones >= 0.9, bitorder="little")
        # with noise, more can follow after the observables than without
        self.reference = np.zeros(8 * self.sampler.layout.words, np.uint8)
        self.reference[: len(usual)] = usual

    @cached_property
    def quiet(self) -> np.ndarray | None:
        """As in `LeakageModel`."""
        try:  # the limit stands for a few seconds
            rows, _ = self.sampler.law(
                NO_EVENTS, limit=1 << max(4, 22 - max(6, self.sampler.active_qubits))
            )
        except ValueError:
            return None
        return rows ^ self.reference.view(np.uint64)


def _readout(leaked_one: float | Sequence[float]) -> np.ndarray:
    ones = np.array(leaked_one, float)
    if ones.shape not in ((), (3,)) or not ((ones >= 0) & (ones <= 1)).all():
        raise ValueError(
            "leaked_one must be one probability, or three for the levels leaked from 0, leaked "
            "from 1, and lost"
        )
    return np.broadcast_to(ones, 3)


def _ones(text: str, options: dict[str, Any]) -> tuple[np.ndarray, int]:
    """How often each detector and observable of a row is 1, from 200 shots, and the position of the
    first observable.
    """
    sampler, shots = _engine.NearCliffordSampler(text, **options), 200
    rows = sampler.render(np.zeros(shots, np.uint32), NO_EVENTS, np.arange(shots, dtype=np.uint64))
    ones, layout = (
        unpack(rows.view(np.uint8), 64 * sampler.layout.words).mean(axis=0),
        sampler.layout,
    )
    # measurement results follow
    return ones[: 8 * (layout.det_bytes + layout.obs_bytes)], 8 * layout.det_bytes


def model(
    circuit: CircuitLike,
    transitions: Transitions | None = None,
    leaked_one: float | Sequence[float] = 0.5,
    postselect: Iterable[int] = (),
    max_active: int = 20,
) -> LeakageModel:
    """A LeakageModel if it understands the circuit, for it is much faster, else a
    NearCliffordModel.
    """
    text, ones = circuit_text(circuit), _readout(leaked_one)
    if _engine.circuit_info(text)["clifford"] and np.ptp(ones) == 0:
        try:
            return LeakageModel(text, transitions, float(ones[0]))
        except ValueError:
            pass  # the other one reports what is wrong with the circuit itself
    return NearCliffordModel(text, transitions, leaked_one, postselect, max_active)


class NothingToDecode:
    """The decoder if every detector discards the shot when it fires."""

    def __init__(self, observables: int):
        self.observables = observables

    def decode_batch(self, shots: np.ndarray) -> np.ndarray:
        """No observable is flipped, whatever the shots are."""
        return np.zeros((len(shots), self.observables), bool)


class LeakageExperiment(Experiment):
    """Shots of a circuit with leakage or a few gates beyond Clifford, judged by a decoder.

    The decoder is made from the error model of the `folded` circuit, unless it is built already (an
    object with decode_batch, or a `scalerqec.decoding.Decoder`). None: PyMatching or BP+OSD, as in
    `Experiment`, and nothing at all if all detectors are in `postselect`. For the other options see
    `LeakageModel` and `NearCliffordModel`.
    """

    cancels = False  # a qubit that leaks twice does not come back

    def __init__(
        self,
        circuit: CircuitLike,
        decoder: Any = None,
        *,
        transitions: Transitions | None = None,
        leaked_one: float | Sequence[float] = 0.5,
        max_active: int = 20,
        postselect: Any = (),
        workers: int = 1,
    ):
        text = circuit_text(circuit)
        postselect = resolved(postselect, text)
        self.options: dict[str, Any] = {
            "transitions": transitions,
            "leaked_one": leaked_one,
            "max_active": max_active,
        }
        if unused := _matrices(transitions).keys() - set(
            re.findall(r"LEVEL_TRANSITION\[(.*?)\]", text)
        ):
            warnings.warn(
                f"transitions has a matrix {min(unused)!r}, but there is no "
                f"LEVEL_TRANSITION[{min(unused)}] in the circuit",
                stacklevel=3,
            )
        super().__init__(
            text,
            _decoder(text, decoder, transitions, postselect),
            postselect=postselect,
            workers=workers,
        )

    def _compile(self) -> None:
        detectors, observables = (
            _engine.circuit_info(self.text)[what] for what in ("detectors", "observables")
        )
        if (self.decoder.num_detectors, self.decoder.num_observables) != (detectors, observables):
            raise ValueError(
                "the decoder was built for a circuit with other detectors or observables"
            )
        self.sees = self.decoder.sees | self._select(detectors, observables)
        self.model = model(
            self.text, postselect=[d for d in self.postselect if isinstance(d, int)], **self.options
        )
        # one that does not give up the discarded shots
        self._to_the_end: NearCliffordModel | None = None
        self.rates, self.total_rate = self.model.rates, self.model.total_rate
        self.table = SimpleNamespace(group=self.model.sampler.group)
        self._events = self.model.sampler
        uneven = getattr(self._events, "uneven_jumps", False)
        self.unscaled = (
            "jumps of LEVEL_TRANSITION that depend on the level, 0 or 1, are as likely as at scale "
            "1 (see docs/leakage.md)"
            if uneven
            else ""
        )
        layout = self._events.layout
        self.words = layout.words
        # matching refuses events at detectors that no error of its model flips
        seen = np.zeros(8 * self.words, np.uint8)
        seen[: layout.det_bytes] = np.packbits(self.sees, bitorder="little")
        seen[layout.det_bytes : layout.det_bytes + layout.obs_bytes] = 255
        self._seen = seen.view(np.uint64)

    @property
    def seeded(self) -> bool:
        """Always: what a leaked qubit does depends on the seed of the shot."""
        return True

    def worlds(self, limit: int) -> tuple[np.ndarray, np.ndarray] | None:
        """One seed if all shots without fault events have the same outcome, else None."""
        if self.model.quiet is None:
            return None
        failed = self._judge(self.model.quiet & self._seen)
        return (np.zeros(1, np.uint64), np.ones(1)) if (failed == failed[0]).all() else None

    def _render(
        self, events: np.ndarray, counts: np.ndarray, seeds: np.ndarray | None
    ) -> np.ndarray:
        if seeds is None:
            raise ValueError(
                "the outcome of a shot depends on more than its fault events here: pass one seed "
                "per shot"
            )
        return self.model.render(counts, events, seeds) & self._seen

    def _verdicts(self, rows: np.ndarray, may_guess: bool = False) -> tuple[np.ndarray, np.ndarray]:
        try:
            return super()._verdicts(rows, may_guess)
        except ValueError as error:
            raise ValueError(
                f"the decoder refuses a shot ({error}). Leaked qubits can make detectors fire in a "
                "way that no error of the folded circuit "
                "explains. If this is the reason, pass a decoder for an error model with more "
                "errors, for example "
                "decoding.Decoder(folded(circuit)) with an X_ERROR before every measurement in the "
                "folded circuit"
            ) from error

    def judge(
        self, events: np.ndarray, counts: np.ndarray, seeds: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """As in `Experiment`, also for shots that the sampler would give up after an alarm."""
        if not isinstance(self.model, NearCliffordModel) or not self.postselect:
            return super().judge(events, counts, seeds)
        return self._judge_all(
            self.unselected.render(np.asarray(counts, np.uint32), events, seeds) & self._seen
        )

    @property
    def unselected(self) -> NearCliffordModel | None:
        """A model that simulates all shots to the end, also the discarded ones.

        None if no gate needs one.
        """
        if self._to_the_end is None and isinstance(self.model, NearCliffordModel):
            self._to_the_end = NearCliffordModel(self.text, **self.options)
        return self._to_the_end

    @property
    def chunk_shots(self) -> int:
        """As in `Experiment`."""
        return self._events.chunk_shots

    def _nonzero_rows(self, shots: int, seed: int, first: int, threads: int) -> np.ndarray:
        chunk, parts = self.chunk_shots, [np.zeros((0, self.words), np.uint64)]
        step = max(1, (1 << 24) // (8 * self.words * chunk)) * chunk  # 16 MB at a time
        for start in range(0, shots, step):
            det, obs = self.model.sample(min(step, shots - start), seed, first + start, threads)
            rows = np.zeros((len(det), 8 * self.words), np.uint8)
            rows[:, : det.shape[1]], rows[:, det.shape[1] : det.shape[1] + obs.shape[1]] = det, obs
            words = rows.view(np.uint64) & self._seen
            parts.append(words[words.any(axis=1)])
        return np.concatenate(parts)

    def __reduce__(self):
        return partial(LeakageExperiment, postselect=self.postselect, **self.options), (
            self.text,
            self.decoder,
        )


experiment = LeakageExperiment  # what you call; the class is what you get


def _decoder(
    text: str, decoder: Any, transitions: Transitions | None, postselect: tuple
) -> Decoder:
    if isinstance(decoder, Decoder):
        return decoder
    info = _engine.circuit_info(text)
    # the reports of errors that discard nothing are of use to a decoder, but not if T gates turn the corrections
    checks = range(info["detectors"]) if info["clifford"] else detectors_with(text, "detectors")
    if decoder is None and set(postselect).issuperset(checks):
        decoder = NothingToDecode(info["observables"])
    if isinstance(decoder, type) or not hasattr(decoder, "decode_batch"):
        try:
            return Decoder(folded(text, transitions), decoder)
        except ValueError as error:
            if info["clifford"]:
                raise
            raise ValueError(
                "no decoder can be built from the circuit with Clifford gates in place of the "
                f"rotations: {error}. If every detection event should discard the shot, as in "
                'magic state cultivation, say postselect="detectors": then nothing is decoded'
            ) from error
    # all that is needed of the error model if the decoder exists already
    sizes = stim.DetectorErrorModel()
    if info["detectors"]:
        sizes.append("detector", [], [stim.target_relative_detector_id(info["detectors"] - 1)])
    if info["observables"]:
        sizes.append(
            "logical_observable", [], [stim.target_logical_observable_id(info["observables"] - 1)]
        )
    return Decoder(sizes, decoder)


def qccd_sampler(circuit: CircuitLike, transitions: Transitions) -> Callable:
    """A sampler with the interface that the program QCCD expects.

    QCCD is a compiler and simulator for trapped-ion machines. In any other program use
    `model(circuit, transitions).sample`, or `experiment` for a logical error rate.

    Args:
        circuit: A circuit with leakage, as in `LeakageModel`.
        transitions: The matrices of its LEVEL_TRANSITION instructions.

    Returns:
        A function sampler(seed=None, threads=1), which takes the place of QCCD's
        `LeakageCircuit(circuit, transitions).sampler`. It returns draw(shots) -> (detectors,
        observables), boolean arrays relative to the noiseless circuit. Every draw takes its own
        seed from numpy.random.default_rng(seed), and the shots do not depend on the number of
        threads. They are other shots than those of Clifft with the same seed.

    Raises:
        ValueError: A detector or an observable is random even without noise.
    """
    source, quiet = (
        model(circuit, transitions),
        np.hstack(model(noiseless(circuit)).sample(1000, 0)),
    )
    if (quiet != quiet[0]).any():
        raise ValueError("the noiseless circuit's detectors or observables are not deterministic")

    def sampler(seed: int | None = None, threads: int = 1) -> Callable:
        if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
            raise ValueError(f"threads must be a positive integer, not {threads!r}")
        seeds = np.random.default_rng(seed)

        def draw(shots: int) -> tuple[np.ndarray, np.ndarray]:
            det, obs = source.sample(shots, int(seeds.integers(2**63)), 0, threads)
            return unpack(det, source.num_detectors), unpack(obs, source.num_observables)

        return draw

    return sampler
