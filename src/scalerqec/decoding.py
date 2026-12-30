"""One interface for all decoders: bit-packed detectors in, bit-packed predicted observables out."""

from __future__ import annotations

import copy
import pickle
import re
import tempfile
import time
from collections import Counter
from collections.abc import Collection
from functools import cached_property
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import stim
from pymatching import Matching
from scipy.sparse import coo_array, csr_array
from scipy.sparse.csgraph import connected_components

from . import _engine
from ._drawn import Drawn
from .bp_osd import (
    ERROR,
    BpOsd,
    Known,
    Part,
    add_error,
    bases,
    by_detectors,
    connected,
    heralds,
    split_by_basis,
)
from .certified import (
    CertifiedByBasis,
    CertifiedCorrelated,
    CertifiedMatching,
    CertifiedOneBasis,
    CompiledBpOsd,
    CompiledDecoder,
    _OnProcessor,
)
from .confidence import Gap
from .corrects import Corrects, far
from .decoder_language import Graph, HeraldedProgram, WrittenDecoder, WrittenProgram
from .decoders import OurDecoder, OutsideDecoder
from .decoders import blossom as our_blossom
from .decoders import matching as our_matching
from .language.shown import Text, listed
from .promised import Checks, Run, try_sets
from .promises import MOST_SETS, Promise
from .sampling import CircuitLike, circuit_text, clifford_circuit, unpack
from .specified import EACH_GRAPH, EACH_SHOT, EVERY_GRAPH, Specified

MEMORY = 64_000_000  # bytes for remembered predictions
# one shot is judged a second time for so many syndromes that were decoded, and for 16 times as many
# shots
AGAIN = 64
# syndromes for one call, at least, if there is time: BP+OSD decodes a few hundred at a time more
# slowly
FULL = 1000
# so often at most is an unknown decoder asked again before an answer is called exact: one that
# guesses in 1 of 10,000 cases is noticed then
LOOKS = 1 << 16
SWEEP = 1_000_000_000  # bytes for the table of stimbposd's sweep; one syndrome takes about 5 s then
# so many errors, the first ones, are tried one by one to see whether matching suits a circuit
SINGLE = 5000
# It does not if single errors that it decodes wrongly, and BP+OSD does not, are a larger part of
# the noise than this. They are 0.15 to 0.28 for the color code with d = 3, 0.015 to 0.02 with d = 5
# (larger ones cannot be split at all), 0.04 to 0.07 for the Steane code with flags, 0.03 for the
# toric code with d = 3 and crosstalk; at most 0.0034 for a surface code with d = 3 and flags,
# 0.0023 with crosstalk, and 0 for all others.
MISSED = 0.007
# errors with p >= 1/2 in the text of an error model
LIKELY = re.compile(r"error(?:\[[^]]*\])?\((?:1\)|0\.[5-9])")
UNSEEN = re.compile(r"(?m)^ *error(?:\[[^]]*\])?\([^)]*\)[^D\n]*$")  # errors that flip no detector

# Parts of an error that PyMatching ignores: more than two detectors, or observables alone in an
# error that is seen by detectors.
IGNORED = re.compile(
    r"(?m)^ *error[^\n]*?(?:(?:D\d+(?: L\d+)*(?: |$)){3}|\^(?: L\d+)+(?= \^|$)|\)(?: L\d+)+ \^)"
)

# Why PyMatching does not understand an error model, and what to do about it.
LARGER = "PyMatching would ignore errors that flip more than two detectors"
ALONE = "PyMatching would ignore parts of errors that flip an observable but no detector"
ADVICE = {
    LARGER: 'Stim does not split them into smaller ones (stim.Circuit.detector_error_model(decompose_errors=True)); use decoder="bposd" or your own decoder',
    ALONE: 'use decoder="bposd", or the name "pymatching" if this is what you want',
}
ITS_JOB = "a function that is given as decoder must build one from a stim.DetectorErrorModel"
# what can be the matter with a single shot: the decoder has no answer, or its answer breaks a
# promise, or a search took too long to find this out
MARKS = ("silent", "broken", "unchecked")
NOT_THIS = "It says nothing for this circuit"


def bposd(
    dem: stim.DetectorErrorModel,
    max_bp_iters: int = 30,
    osd_method: str | None = None,
    osd_order: int = 60,
    **options: Any,
) -> Any:
    """BP+OSD of the package stimbposd, for comparison: the name "bposd" means `BpOsd`, which is
    faster and needs no other package. For other options, use functools.partial(bposd,
    max_bp_iters=...).

    osd_method "osd_cs" improves the first solution by a sweep over one or two more errors, for
    which it needs a table of (errors - detectors)^2 bytes. None: "osd_cs" if the table fits into 1
    GB, otherwise the first solution ("osd_0").

    If several errors flip the same detectors, it believes in the observables that are most likely
    then. The package stimbposd alone would believe in those of the last error, however rare it is.
    """
    try:
        from stimbposd import BPOSD
    except ImportError as error:
        raise ImportError(
            "decoding.bposd needs the package stimbposd, which needs version 2 of ldpc: "
            'pip install stimbposd "ldpc<3". decoder="bposd" does not need them'
        ) from error
    free = max(dem.num_errors - dem.num_detectors, 0)
    first = osd_method is None and free**2 > SWEEP
    method = osd_method or ("osd_0" if first else "osd_cs")
    table = free * {"osd_cs": free, "osd_e": 2 ** min(osd_order, free)}.get(method, 0)
    try:
        # the package would end the whole program instead of raising an error
        np.empty(table, np.uint8)
    except (MemoryError, ValueError):
        raise ValueError(
            f'osd_method="{method}" needs a table of {table / 1e9:.0f} GB for this circuit; '
            '"osd_0" needs none'
        ) from None
    osd_order = 0 if method == "osd_0" else osd_order
    decoder = BPOSD(
        dem + _last_word(dem),
        max_bp_iters=max_bp_iters,
        osd_method=method,
        osd_order=osd_order,
        **options,
    )
    if first:
        decoder.warning = (
            "BP+OSD takes its first solution: the usual sweep over more errors would need "
            f"{free**2 / 1e9:.0f} GB for this circuit"
        )
    return decoder


def _last_word(dem: stim.DetectorErrorModel) -> stim.DetectorErrorModel:
    """For all detectors that several errors flip together, the most likely observables, as errors
    that never happen.
    """
    lines = []
    for detectors, patterns in by_detectors(dem).items():
        if len(patterns) > 1:
            targets = [f"D{d}" for d in detectors] + [
                f"L{k}" for k in max(patterns, key=patterns.__getitem__)
            ]
            lines.append(f"error(0) {' '.join(targets)}")
    return stim.DetectorErrorModel("\n".join(lines))


def error_model_circuit(dem: stim.DetectorErrorModel) -> str:
    """The text of a circuit with this error model: one qubit for every detector and observable, and
    one instruction for every error.
    """
    detectors, size = dem.num_detectors, dem.num_detectors + dem.num_observables
    where, tags = dem.get_detector_coordinates(), [""] * detectors
    lines = [f"QUBIT_COORDS({', '.join(map(repr, xyz))}) {d}" for d, xyz in where.items() if xyz]
    for error in dem.flattened():
        if error.type == "detector" and error.tag:
            tags[error.targets_copy()[0].val] = f"[{error.tag}]"
        if error.type == "error":
            flipped: set[int] = set()
            # a target may occur in several parts of an error; twice is not at all
            for target in error.targets_copy():
                if not target.is_separator():
                    flipped ^= {target.val + detectors * target.is_logical_observable_id()}
            if flipped:
                tag = f"[{error.tag}]" if error.tag else ""
                lines.append(
                    f"E{tag}({error.args_copy()[0]!r}) "
                    + " ".join(f"X{q}" for q in sorted(flipped))
                )
    lines.append("M " + " ".join(map(str, range(size))))
    lines += [
        f"DETECTOR{tag}({', '.join(map(repr, where[d]))}) rec[{d - size}]"
        for d, tag in enumerate(tags)
    ]
    lines += [
        f"OBSERVABLE_INCLUDE({k}) rec[{detectors + k - size}]" for k in range(size - detectors)
    ]
    return "\n".join(lines)


class Correlated:
    """PyMatching in two passes.

    The second one knows what the first one has found: which qubits were erased, for example, or
    that an X error may be half of a Y error.
    """

    use_correlated_decoding = True  # the same attributes as in sinter
    by_basis = False  # the parts of an error are those that Stim gives

    def __init__(self, source: stim.DetectorErrorModel | Matching):
        self.matcher = (
            source
            if isinstance(source, Matching)
            else Matching.from_detector_error_model(source, enable_correlations=True)
        )

    def decode_batch(self, shots: np.ndarray, **packed: bool) -> np.ndarray:
        """The predictions of the matcher, with correlations."""
        return self.matcher.decode_batch(shots, enable_correlations=True, **packed)


class CorrelatedByBasis(Correlated):
    """The same. `Decoder` gives it a model in which each part of an error flips detectors of one
    basis, if that is better.
    """

    by_basis = True


def certified_search() -> type:
    """`scalerqec.searched.CertifiedHypergraph`. It is only loaded if somebody asks for it."""
    from .hypergraph import needs_numba
    from .searched import CertifiedHypergraph

    needs_numba("the search for errors that flip more than two detectors")
    return CertifiedHypergraph


FAST = (Matching, Correlated, BpOsd, CertifiedMatching, CertifiedCorrelated)
# these always give the same answer
STEADY = (
    *FAST,
    CorrelatedByBasis,
    CertifiedByBasis,
    CertifiedOneBasis,
    CompiledDecoder,
    WrittenProgram,
)
NAMES = (
    *("pymatching", "correlated", "correlated_by_basis", "bposd", "separate_xz", "certified"),
    *("matching", "matching on one basis", "blossom", "blossom on one basis"),
)
"""The names of decoders. `scalerqec.logical_error_rate` and `scalerqec.certify.error_rate` mean the
same by them."""


def known(name: str) -> None:
    """Refuse a name that is none of a decoder."""
    if name not in NAMES:
        *some, last = (f'"{x}"' for x in NAMES)
        raise ValueError(f'unknown decoder "{name}": the names are {", ".join(some)} and {last}')


class _Files:
    """A sinter decoder that only takes shots from a file and writes its predictions into another
    one.

    Those of the package ldpc are built again for every file, which takes as long as 30 to 100
    shots. But after that, their method `decode` works on single shots. It is used if its
    predictions for some test shots are those of the file.
    """

    def __init__(self, decoder: Any, dem: stim.DetectorErrorModel):
        # a copy, because it may keep what belongs to this circuit
        self.decoder, self.dem = copy.copy(decoder), dem
        self.single: bool | None = None  # whether `decode` can be used

    def decode_shots_bit_packed(self, *, bit_packed_detection_event_data: np.ndarray) -> np.ndarray:
        if self.single is None:
            self.single = self._agrees()
        return (self._one_by_one if self.single else self._all)(bit_packed_detection_event_data)

    def _all(self, det: np.ndarray) -> np.ndarray:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
            folder = Path(name)
            self.dem.to_file(folder / "model.dem")
            det.tofile(folder / "shots.b8")
            self.decoder.decode_via_files(
                num_shots=len(det),
                num_dets=self.dem.num_detectors,
                num_obs=self.dem.num_observables,
                dem_path=folder / "model.dem",
                dets_b8_in_path=folder / "shots.b8",
                obs_predictions_b8_out_path=folder / "predictions.b8",
                tmp_dir=folder,
            )
            return np.fromfile(folder / "predictions.b8", np.uint8).reshape(len(det), -1)

    def _one_by_one(self, det: np.ndarray) -> np.ndarray:
        return np.packbits(
            [self.decoder.decode(shot) for shot in unpack(det, self.dem.num_detectors)],
            axis=1,
            bitorder="little",
        )

    def _agrees(self) -> bool:
        """Whether `decode` and the files say the same about six shots with three errors each: in
        every second shot, one of them flips observables.
        """
        kinds: tuple[list, list] = [], []
        for error in self.dem.flattened():
            if error.type == "error":
                kinds[
                    any(target.is_logical_observable_id() for target in error.targets_copy())
                ].append(error.targets_copy())
        if not all(kinds) or not hasattr(self.decoder, "decode"):
            return False
        rng, shots = np.random.default_rng(0), np.zeros((6, self.dem.num_detectors), bool)
        for i, shot in enumerate(shots):
            for errors in (kinds[i % 2], kinds[0], kinds[0]):
                for target in errors[rng.integers(len(errors))]:
                    if target.is_relative_detector_id():
                        shot[target.val] ^= True
        det = np.packbits(shots, axis=1, bitorder="little")
        expected = self._all(det)
        try:
            return len(np.unique(expected, axis=0)) > 1 and np.array_equal(
                self._one_by_one(det), expected
            )
        except Exception:  # it means something else by `decode`
            return False


class Guesses(RuntimeError):
    """A decoder does not always predict the same for the same detectors.

    This is no ValueError, after which another method would be tried.
    """


class Decoder(Drawn):
    """Wraps PyMatching, BP+OSD, a sinter decoder, or anything else with a decode_batch method.

    decoder may be
      * None: PyMatching if it suits the circuit: all errors split into parts that flip at most two
        detectors, and it does not decode many single errors wrongly that BP+OSD corrects, as in
        small color codes and in codes with flags. With correlations if some detectors are heralds.
        Otherwise BP+OSD;
      * "pymatching": minimum-weight matching. It treats the parts of an error as separate errors.
        So the herald of an erasure tells it nothing about the error that comes with it;
      * "correlated": PyMatching in two passes, of which the second one uses what the first one has
        found. An error is split into the parts that Stim gives, as with sinter;
      * "correlated_by_basis": the same, but each part of an error flips detectors of one basis,
        unless Stim's parts correct more single errors. It is often better (see `_parts`);
      * "bposd": belief propagation, then ordered statistics decoding (see `BpOsd`);
      * "separate_xz": the same for X checks and Z checks apart, as in many papers (see
        `SeparateXZ`);
      * "certified": a proved program checks every answer. It is minimum-weight matching (see
        `CertifiedMatching`) where None would take PyMatching, and an exact search for the fewest
        errors where None would take BP+OSD (see `scalerqec.searched.CertifiedHypergraph`);
      * "matching": only this matching, `scalerqec.decoders.matching()`. "matching on one basis": the
        same program, but it gets only the detectors that are connected with an observable;
      * "blossom" and "blossom on one basis": the same with `scalerqec.decoders.blossom()`, one proved
        program without a search from outside. It is slower. These four have proved ends in
        `scalerqec.certify.error_rate`;
      * a function that builds a decoder from a stim.DetectorErrorModel;
      * a sinter.Decoder;
      * an object with decode_batch(bool[shots, detectors]) -> 0 or 1 [shots, observables]. With a
        single observable the result may also have the shape [shots]. If it has a method
        gap(bool[shots, detectors]) -> float[shots], too, this tells for `gap` how sure it is;
      * a decoder with a specification: from `scalerqec.decoders`, or a text of your own for
        `scalerqec.decoder_language`. One that Lean has not checked is refused: with
        ``x.compile(unproved=True)`` it is used, and every result says so. The promises about each
        answer that nobody has proved are checked while it runs, see `review`.

    Equal syndromes must get equal predictions. A decoder that guesses, because it has a time limit
    or a random schedule, for example, raises the error `Guesses` as soon as that is noticed. Only
    `monte_carlo` can use such a decoder, with remember=False, and `scalerqec.logical_error_rate`
    does so by itself. A decoder that is built here gets the circuit's error model with every error
    split into parts that flip at most two detectors. If Stim cannot split them, it gets the model
    as it is; PyMatching is refused then, because it would silently ignore the larger errors. An
    error of probability p > 1/2 enters the model with probability 1 - p, and the flips that it
    makes when nothing special happens are undone around the decoder: BP+OSD fails with such errors
    otherwise.

    `remember` keeps the predictions for syndromes that were seen before. This pays off for slow
    decoders, so it is the default for all but PyMatching and BP+OSD.
    """

    def __init__(
        self,
        circuit: CircuitLike | stim.DetectorErrorModel,
        decoder: Any = None,
        *,
        remember: bool | None = None,
    ):
        source = circuit if isinstance(circuit, stim.DetectorErrorModel) else circuit_text(circuit)
        self._arguments = (source, decoder, remember)
        self._source = (
            source
            if isinstance(source, stim.DetectorErrorModel)
            else clifford_circuit(source, "a decoder")
        )
        self.num_detectors: int = self._source.num_detectors
        self.num_observables: int = self._source.num_observables
        self._model: stim.DetectorErrorModel | None = None  # from which the decoder was built
        # what errors of probability above 1/2 flip as a rule
        self._always: tuple[np.ndarray, ...] | None = None
        self._gap: Gap | None = None  # made when it is needed
        self.reason = ""  # why it is not plain matching, if nobody asked for another decoder
        self._split = ""  # into which parts the errors are split, for matching in two passes

        outside = decoder if isinstance(decoder, OutsideDecoder) else None
        if outside:
            decoder = outside.given
        self._decoder = self._build(decoder)
        self._unused = self._heralds()
        if decoder is None and self._unused:
            self._decoder, self._unused, self.reason = (
                self._build("correlated"),
                [],
                "there are heralds, which say where an error is likely",
            )
        if decoder is None and self._missed > MISSED:
            self.reason = (
                f"PyMatching would decode single errors wrongly that are {_in_percent(self._missed)} "
                "% of the noise"
            )
            self._decoder, self._missed = self._build("bposd"), 0.0
        if isinstance(decoder, str) and decoder == "certified" and self._missed > MISSED:
            self._decoder, self._missed = self._build(certified_search()), 0.0
        self.reason = "; ".join(filter(None, (self.reason, self._split)))

        # what it promises, if it has a specification
        self.specified: Specified | None = outside or getattr(self._decoder, "specified", None)
        if outside:
            self.name = outside.name
        if self.specified:
            self.specified.demand()
        # then the decoders for X and Z have checks of their own
        self._apart = isinstance(self._decoder, Apart) and not outside
        self._checks = self._checked()
        if self._always:
            self._always = tuple(
                np.packbits(bits, bitorder="little") for bits in (*self._always, self.sees)
            )
        ends = self._decoder.ends if isinstance(self._decoder, Apart) else [self._decoder]
        fast = all(isinstance(end, FAST) for end in ends) and self._checks is None
        # Syndromes that make a reasonable amount of work: methods with a time limit look at the
        # clock after so many.
        self.batch = min(
            end.batch if isinstance(end, BpOsd) else 20_000 if fast else 1_000 for end in ends
        )
        # it always gives the same answer
        self._steady = all(type(end) in STEADY for end in ends)
        # when some shots are judged a second time, and what `seconds` was the last time
        self._due, self._looked = 0, 0.0
        # syndromes handed to the decoder so far, the time that it took for them, and for the
        # quickest call
        self.decoded, self.seconds, self.quickest = 0, 0.0, np.inf
        # "shots" for `mistakes` so far, and how many of them have one of the `MARKS`
        self.counts: Counter[str] = Counter()
        self._marks: dict[str, set[bytes]] = {mark: set() for mark in MARKS}  # syndromes
        self._memory: dict[bytes, bytes] | None = (
            {} if (not fast if remember is None else remember) else None
        )
        try:
            # when nothing fired
            self._quiet = self._run(np.zeros((1, (self.num_detectors + 7) // 8), np.uint8))
        except (ValueError, NotImplementedError, RuntimeError) as error:
            raise ValueError(
                f"{self.name} cannot decode even an empty syndrome: {error}"
            ) from error
        self._tried: dict[Promise, str] = {}
        self._untried = self._try_few()

    def _checked(self) -> Checks | None:
        """What checks the promises in every shot, if there are any that need it."""
        if self.specified is None or self._apart:
            return None
        promises = [p for p in self.specified.promises if self.specified.way(p) == EACH_SHOT]
        if not promises:
            return None
        if isinstance(self._decoder, WrittenProgram):
            return Checks(promises, self._decoder.graph)
        model = self._its_model()
        whole = self.specified is not None and not self.specified.pairs
        return Checks(promises, self._graph, None if whole else model)

    def _its_model(self) -> stim.DetectorErrorModel:
        """The error model of the decoder, also of one that was built somewhere else."""
        if self._model is not None:
            return self._model
        model, _ = self._error_model()
        always, self._always, self._model = self._always, None, None
        if always:
            raise ValueError(
                f"the promises of {self.name} cannot be checked for errors with p > 1/2: give a "
                "function that builds this decoder from a stim.DetectorErrorModel"
            )
        return model

    def _try_few(self) -> dict[Promise, str]:
        """Tries the promises ``∀ T, φ: { s = ∂T } ↦ { c = L(T) }`` and ``… ↦ { c ≠ ⊥ }`` for this circuit.

        Returns:
            The promises that say nothing here, and those that were not tried, each with the reason.

        Raises:
            PromiseBroken: if the decoder does not keep it.
        """
        if self.specified is None:
            return {}
        if self._apart:
            return {p: why for d in self._decoder._decoders for p, why in d._untried.items()}
        left = {}
        for p in self.specified.promises:
            tried = self.specified.way(p) == EACH_GRAPH or bool(self.specified.doubt)
            if not p.errors or not (tried or self.specified.way(p) == EVERY_GRAPH):
                continue
            which, g = Corrects(p, self.specified.graph_name), self._graph
            if no := which.false(g):
                left[p] = f"{NOT_THIS}, because '{no}' is not true."
                continue
            known = self.specified if isinstance(self.specified, WrittenDecoder) else None
            derived = known and known.way(p) == EVERY_GRAPH and p != known.half
            if known and derived and not known.enough(g):
                left[p] = (
                    "It is not known for this circuit: with the promised number of steps, the loops cannot take all their turns."
                )
                continue
            if not tried:
                continue
            try:
                sets = which.sets(g, MOST_SETS)
            except ValueError as error:
                left[p] = f"Nobody has tried it here: {error}."
                continue
            if sets is None:
                left[p] = (
                    f"Nobody has tried it here: there are more than {MOST_SETS:,} such sets of edges."
                )
                continue
            run: Run = lambda det: (self._run(det), self._marked("silent", det))
            try_sets(self.name, which.shown, g, sets, run, any_answer=p.name == "answers")
            self._tried[p] = which.tried(len(sets))
        return left

    @property
    def about_others(self) -> set[Promise]:
        """The promises ``∀ T, φ: …`` that say nothing for this circuit, because φ is false for its graph."""
        return {p for p, why in self._untried.items() if why.startswith(NOT_THIS)}

    def advise(self, promises: Collection[Promise], what: str) -> None:
        """Adds to the warnings about these promises what helps."""
        for p in promises:
            self._untried[p] += f" {what}"
        self.__dict__.pop("warnings", None)

    @property
    def _graph(self) -> Graph:
        """The graph that the promises are about: that of the program, or the one of the errors."""
        if isinstance(self._decoder, WrittenProgram):
            return self._decoder.graph
        whole = self.specified is not None and not self.specified.pairs
        return (Graph.whole if whole else Graph.of)(
            self._its_model()
        )  # only a `WrittenProgram` has another scale

    @cached_property
    def _far(self) -> str:
        """The distance of the graph, if a promise is about it."""
        if self.specified is None:
            return ""
        about = [p for p in self.specified.promises if p.errors and p not in self._untried]
        which = [Corrects(p, self.specified.graph_name) for p in about]
        if any(w.times for w in which):
            if self._apart:
                return "each part of this decoder has a graph of its own, and so a g.distance of its own"
            if isinstance(self._decoder, HeraldedProgram):
                return "every shot has weights of its own here, and so a g.distance of its own"
        return far(which, self._graph) if which else ""

    @property
    def promised(self) -> str:
        """The promises that are checked in every shot, or ""."""
        checks = self._decoder._decoders[0]._checks if self._apart else self._checks
        return str(checks) if checks else ""

    @property
    def review(self) -> Text:
        """The specification of the decoder in words, and what is known about it for this circuit.
        Nothing if it has none.
        """
        if self.specified is None:
            return Text("")
        lines = [f"{self.specified.said(p)}: {said}" for p, said in self._tried.items()]
        lines += [self._far] if self._far else []
        lines += self._checks.review if self._checks else ()
        if self._checks and (shots := self.counts["shots"]):
            lines.append(
                f"{shots:,} shots so far: {self.counts['broken']:,} answers break a promise, and for "
                f"{self.counts['unchecked']:,} the search took too long"
            )
        here = ["", "For this circuit:", *(f"• {line}" for line in lines)] if lines else []
        unknown = {**self._untried, **(self._checks.empty if self._checks else {})}
        return Text("\n".join([self.specified.reviewed(unknown), *here]), prose=True)

    # decoders themselves can rarely be pickled: build them again in the other process
    def __reduce__(self):
        try:
            pickle.dumps(self._arguments[1])
        except Exception as error:
            raise TypeError(
                f"{self.name} cannot be sent to another process ({error}). Pass a function that "
                "builds the decoder "
                "from a stim.DetectorErrorModel, defined at the top level of a module, or use "
                "workers=1"
            ) from error
        return _rebuild, self._arguments

    def _build(self, decoder: Any) -> Any:
        """A Matching, a compiled sinter decoder, or another object with decode_batch."""
        if isinstance(decoder, str):
            known(decoder)
            if decoder.startswith("matching"):
                decoder = our_matching(one_basis=decoder != "matching")
            elif decoder.startswith("blossom"):
                decoder = our_blossom(one_basis=decoder != "blossom")
        exactly = isinstance(decoder, OurDecoder)  # this one, or none
        if exactly:
            decoder = decoder.given
        names = {
            "pymatching": Matching.from_detector_error_model,
            "correlated": Correlated,
            "correlated_by_basis": CorrelatedByBasis,
            "bposd": BpOsd,
            "separate_xz": SeparateXZ,
            "certified": CertifiedMatching,
        }
        automatic = decoder is None
        wanted = (
            decoder in (CertifiedMatching, CertifiedOneBasis)
            if exactly
            else isinstance(decoder, str) and decoder == "pymatching"
        )
        if automatic or isinstance(decoder, str):
            decoder = names[decoder or "pymatching"]
        # the class of a sinter decoder, which wants no error model
        elif isinstance(decoder, type) and hasattr(decoder, "compile_decoder_for_dem"):
            decoder = decoder()
        model, problem = None, ""  # problem: why PyMatching does not understand the model
        if isinstance(decoder, type) or not (
            hasattr(decoder, "decode_batch") or hasattr(decoder, "compile_decoder_for_dem")
        ):
            if not callable(decoder):
                raise TypeError(
                    f"{type(decoder).__name__} is not a decoder: it has no decode_batch method. "
                    "Pass a function that builds a decoder from the "
                    "circuit's stim.DetectorErrorModel, or a decoder for sinter, such as those in "
                    "ldpc.sinter_decoders"
                )
            model, problem = self._error_model(wanted)
            if automatic and problem:
                decoder, self.reason = BpOsd, problem
            if decoder in (Correlated, CorrelatedByBasis) and problem:
                raise ValueError(f"{problem}: {ADVICE[problem]}")
            if getattr(decoder, "by_basis", False) and not problem:
                self._model = model = self._parts(model)
            if decoder in (CertifiedMatching, CertifiedOneBasis) and problem:
                if exactly:
                    raise ValueError(f"{problem}: use scalerqec.decoders.search()")
                decoder = certified_search()

            try:
                decoder = decoder(model)
            except (TypeError, AttributeError) as error:
                raise TypeError(
                    f"{ITS_JOB}, but this one ended with {type(error).__name__}: "
                    f"{str(error).splitlines()[0]}"
                ) from error
        # it would use them only if it is told to
        if isinstance(decoder, Matching) and _knows_correlations(decoder):
            decoder = Correlated(decoder)
        ours = {
            Matching: "PyMatching",
            Correlated: "PyMatching with correlations",
            CorrelatedByBasis: "PyMatching with correlations",
        }
        self.name: str = (
            decoder.name
            if isinstance(decoder, (Apart, _OnProcessor, BpOsd))
            else ours.get(type(decoder), type(decoder).__name__)
        )
        if hasattr(decoder, "compile_decoder_for_dem"):
            if model is None:
                model, problem = self._error_model()
            try:
                decoder = decoder.compile_decoder_for_dem(dem=model)
            except NotImplementedError:  # sinter works with files then
                decoder = _Files(decoder, model)
        elif not hasattr(decoder, "decode_batch"):
            raise TypeError(
                f"{ITS_JOB}, but this one returned {self.name}, which has no decode_batch method"
            )
        matching = getattr(decoder, "matcher", decoder)  # sinter wraps a Matching into an object
        what, observables = (
            ("matching", "num_fault_ids")
            if isinstance(matching, Matching)
            else ("decoder", "num_observables")
        )
        size = [getattr(matching, name, None) for name in ("num_detectors", observables)]
        if all(isinstance(n, int) for n in size) and size != [
            self.num_detectors,
            self.num_observables,
        ]:
            raise ValueError(
                f"the {what} has {size[0]} detectors and {size[1]} observables, the circuit has "
                f"{self.num_detectors} and {self.num_observables}"
            )
        if isinstance(matching, Matching):
            if problem:
                raise ValueError(f"{problem}: {ADVICE[problem]}")
            if min(matching.boundary, default=self.num_detectors) < self.num_detectors:
                raise ValueError(
                    "node i of the matching must be detector i, so its boundary nodes must come "
                    "after all detectors"
                )
        return decoder

    def _error_model(self, matching: bool = False) -> tuple[stim.DetectorErrorModel, str]:
        """The detector error model for the decoder, and why PyMatching does not understand all
        parts of its errors, if so. If `matching` is wanted, it may ignore parts without detectors:
        those who ask for PyMatching expect what it does with Stim's model.
        """
        model, problem = self._source, ""
        if isinstance(model, stim.Circuit):
            model, problem = _split(model, matching)
        elif IGNORED.search(str(model)):
            split = _by_basis(model)
            if split is None:
                split, problem = _split(stim.Circuit(error_model_circuit(model)), matching)
            model = model if problem else split
        text = str(model)
        if LIKELY.search(text) or UNSEEN.search(text):
            model = self._usual(model)
        self._model = model
        return model, problem

    def _parts(self, model: stim.DetectorErrorModel) -> stim.DetectorErrorModel:
        """The model for matching in two passes. The parts of an error say which edges come
        together, so they matter more than for one pass.

        Stim splits some errors into two edges to the boundary although one edge joins both
        detectors. Then the first pass makes a wrong explanation cheap (PyMatching issue 193,
        arXiv:2610.26785). With parts of one basis this is rare. They are taken if there are two
        bases, unless more single errors are decoded wrongly with them, which happens for some
        codes of distance 3.
        """
        other = self._other_parts(model)
        self._split = "the parts of errors are Stim's: this circuit has none of one basis"
        if other is None:
            return model
        errors = _SingleErrors(model)
        if errors.part(Correlated(other)) > errors.part(Correlated(model)):
            self._split = "the parts of errors are Stim's: they correct more single errors here"
            return model
        self._split = "the parts of errors are those of one basis"
        return other

    def _other_parts(self, model: stim.DetectorErrorModel) -> stim.DetectorErrorModel | None:
        """The model with parts of one basis, if there are two bases."""
        circuit = self._source if isinstance(self._source, stim.Circuit) else None
        return _by_basis(model, circuit, two=True)

    @cached_property
    def _better_by_basis(self) -> str:
        """What parts of one basis would change for matching in two passes, if they are better."""
        ours = isinstance(self._decoder, CertifiedCorrelated)
        if self._model is None or not (ours or type(self._decoder) is Correlated) or self._split:
            return ""
        errors = _SingleErrors(self._model)
        now = errors.wrong(self._decoder)
        other = self._other_parts(self._model) if now.any() else None
        if other is None:
            return ""
        then = errors.wrong(Correlated(other))
        if errors.rates[then].sum() >= errors.rates[now].sum():
            return ""
        name = "decoders.two_passes(by_basis=True)" if ours else '"correlated_by_basis"'
        return (
            f"{self.name} decodes {(now & ~then).sum()} of {len(now):,} single errors wrongly "
            f"that it corrects if their parts are of one basis: decoder={name}"
        )

    def _usual(self, model: stim.DetectorErrorModel) -> stim.DetectorErrorModel:
        """The model without errors that no detector sees, which some decoders refuse, and with
        every probability p > 1/2 replaced by 1 - p. What the errors with p > 1/2 flip as a rule
        goes to `_always`.
        """
        rest = stim.DetectorErrorModel()
        detectors, observables = (
            np.zeros(self.num_detectors, bool),
            np.zeros(self.num_observables, bool),
        )
        for error in model.flattened():
            if error.type != "error":
                rest.append(error)
                continue
            p, targets = error.args_copy()[0], error.targets_copy()
            if not any(target.is_relative_detector_id() for target in targets):
                continue
            if p <= 0.5:
                rest.append(error)
                continue
            for target in targets:
                if not target.is_separator():
                    (detectors if target.is_relative_detector_id() else observables)[
                        target.val
                    ] ^= True
            if p < 1:
                rest.append("error", 1 - p, targets)
        if self.num_detectors:  # their numbers must stay the same
            rest.append("detector", [], [stim.target_relative_detector_id(self.num_detectors - 1)])
        if self.num_observables:
            rest.append(
                "logical_observable",
                [],
                [stim.target_logical_observable_id(self.num_observables - 1)],
            )
        if detectors.any() or observables.any():
            self._always = detectors, observables
        return rest

    @property
    def _matching(self) -> Matching | None:
        """The graph, if the decoder is matching in one pass."""
        # sinter and the decoders with a proof wrap it into an object
        matching = getattr(self._decoder, "matcher", self._decoder)
        return (
            matching
            if isinstance(matching, Matching)
            and not getattr(self._decoder, "use_correlated_decoding", False)
            else None
        )

    @cached_property
    def sees(self) -> np.ndarray:
        """Which detectors can change a prediction, as one bool per detector.

        Matching works on every connected part of its graph separately, so the detectors in parts
        without observables do not matter: in a memory experiment, those of the other basis. For
        BP+OSD and for matching with correlations, only the detectors that no error flips do not
        matter, such as the heralds of leakage. For all other decoders the answer is that every
        detector may matter.
        """
        if isinstance(self._decoder, (BpOsd, Apart)):
            return self._decoder.sees
        matching = getattr(self._decoder, "matcher", self._decoder)
        if not isinstance(matching, Matching):
            return np.ones(self.num_detectors, bool)
        # in two passes. If a detector without a neighbour fires, it finds no solution
        if self._matching is None:
            return np.isin(
                np.arange(self.num_detectors),
                [node for a, b, _ in matching.edges() for node in (a, b) if node is not None],
            )
        first, second, seen = [], [], []
        # all boundary nodes count as one, which can only join parts
        outside = min(matching.boundary, default=None)
        # b is None for an edge to the boundary that has no node
        for a, b, edge in matching.edges():
            a, b = (outside if node in matching.boundary else node for node in (a, b))
            if a is not None and b is not None:
                first.append(a)
                second.append(b)
            if edge["fault_ids"]:
                seen.append(b if a is None else a)
        size = matching.num_nodes
        part = connected_components(
            coo_array((np.ones(len(first)), (first, second)), (size, size)), directed=False
        )[1]
        return np.isin(part, part[seen])[: self.num_detectors]

    def _heralds(self) -> list[int]:
        """Detectors that matching cannot use, although they say that some other error is likely, as
        in an erasure. They have no neighbour in its graph.
        """
        if self._model is None or self._matching is None:
            return []
        alone, boundary = set(range(self.num_detectors)), self._matching.boundary
        for a, b, edge in self._matching.edges():
            nodes = {a, b} - {None} - boundary
            if len(nodes) == 2 or edge["fault_ids"]:
                alone -= nodes
        return heralds(self._model, alone)

    @cached_property
    def _missed(self) -> float:
        """The part of the noise that are single errors which BP+OSD corrects and matching does not.

        With many of them, a color code or a code with flags does not seem to correct errors at all.
        """
        if self._model is None or not isinstance(
            getattr(self._decoder, "matcher", self._decoder), Matching
        ):
            return 0.0
        matching = Matching.from_detector_error_model if self._matching else Correlated
        errors = _SingleErrors(self._model)
        missed = errors.part(matching(errors.weak))
        return missed - errors.part(BpOsd(errors.weak)) if missed else 0.0

    @property
    def doubt(self) -> str:
        """That it is not proved, or "" if it is, or if it promises nothing: every result says this."""
        doubt = self.specified.doubt if self.specified else ""
        return f"{self.name} is NOT PROVED. {doubt}" if doubt else ""

    @cached_property
    def warnings(self) -> tuple[str, ...]:
        """What the user of this decoder should know about this circuit."""
        said = [self.doubt, getattr(self._decoder, "warning", None)]
        if self.specified:
            said += [
                f"{self.name} promises {self.specified.said(p)}. {why}"
                for p, why in self._untried.items()
            ]
        if self.specified and (some := [p.of for p in self.specified.promises if p.assumed]):
            said.append(f"it is ASSUMED, and not proved, that {self.name} keeps {listed(some)}")
        said += self._checks.empty.values() if self._checks else ()
        said.append(self._better_by_basis)
        if self._missed > 1e-9:
            said.append(
                f"{self.name} decodes single errors wrongly that BP+OSD corrects "
                f'({_in_percent(self._missed)} % of the noise): decoder="bposd"'
            )
        if self._unused:
            said.append(
                "PyMatching makes no use of heralds "
                f'(D{self._unused[0]}{f" and {len(self._unused) - 1} other detectors" * (len(self._unused) > 1)}), which say where an error is likely: decoder="correlated" does'
            )
        return tuple(filter(None, said))

    def _run(self, det: np.ndarray) -> np.ndarray:
        """The predictions, and marks for the syndromes with which something is the matter."""
        silent = np.zeros(len(det), bool)
        if getattr(self._decoder, "can_fail", False):
            predicted, silent = self._decoder.attempt(det)
            self._mark("silent", det[silent])
        else:
            predicted = self._answers(det)
        if isinstance(self._decoder, Apart):
            for mark in MARKS:
                self._mark(mark, det[self._decoder.marked(mark, det)])
        if self._checks:
            some, answers = det[~silent], predicted[~silent]
            broken, unknown = self._checks(some, answers)
            self._mark("broken", some[broken])
            self._mark("unchecked", some[unknown])
        return predicted

    def _mark(self, mark: str, det: np.ndarray) -> None:
        self._marks[mark].update(row.tobytes() for row in det)

    def _marked(self, mark: str, det: np.ndarray) -> np.ndarray:
        """Which syndromes have a mark, of those that have been decoded."""
        if not (some := self._marks[mark]):
            return np.zeros(len(det), bool)
        return np.array([row.tobytes() in some for row in det], bool)

    def _answers(self, det: np.ndarray) -> np.ndarray:
        decoder = self._decoder
        if isinstance(decoder, STEADY):
            return decoder.decode_batch(det, bit_packed_shots=True, bit_packed_predictions=True)
        if hasattr(decoder, "decode_shots_bit_packed"):  # sinter
            packed = np.asarray(
                decoder.decode_shots_bit_packed(bit_packed_detection_event_data=det)
            )
            expected = (len(det), (self.num_observables + 7) // 8)
            # one more byte means "discard this shot"
            if packed.dtype != np.uint8 or packed.shape != expected:
                raise ValueError(
                    f"{self.name} returned {packed.dtype} {packed.shape} instead of uint8 "
                    f"{expected}"
                )
            return packed
        predicted = np.asarray(decoder.decode_batch(unpack(det, self.num_detectors)))
        if predicted.ndim == 1 and self.num_observables == 1:
            predicted = predicted[:, None]
        if predicted.shape != (len(det), self.num_observables):
            raise ValueError(
                f"{self.name} returned shape {predicted.shape} for {len(det)} shots and "
                f"{self.num_observables} observables"
            )
        flips = predicted.astype(bool)
        if (flips != predicted).any():
            raise ValueError(f"{self.name} returned predictions other than 0 and 1")
        return np.packbits(flips, axis=1, bitorder="little")

    def __call__(self, det: np.ndarray, *, again: bool = False) -> np.ndarray:
        """Predicted observables of bit-packed syndromes, bit-packed.

        Only shots with detection events are decoded. With `again`, no remembered prediction is
        used.
        """
        det = np.ascontiguousarray(det)
        if det.dtype != np.uint8 or det.ndim != 2 or det.shape[1] != (self.num_detectors + 7) // 8:
            raise ValueError(
                f"expected bit-packed syndromes of {self.num_detectors} detectors, not {det.dtype} "
                f"{det.shape}"
            )
        det = self._shown(det)
        busy = det.any(axis=1)
        predicted = np.repeat(self._quiet, len(det), axis=0)
        if busy.any():
            predicted[busy] = self._decode(det[busy], again)
        return predicted ^ self._always[1] if self._always else predicted

    def _shown(self, det: np.ndarray) -> np.ndarray:
        """What the decoder sees. Matching may refuse detectors that it does not need, whether they
        are flipped as a rule or were cleared.
        """
        return (det ^ self._always[0]) & self._always[2] if self._always else det

    @property
    def can_fail(self) -> bool:
        """Whether it can be without an answer for a shot."""
        ends = self._decoder.ends if isinstance(self._decoder, Apart) else [self._decoder]
        return any(getattr(end, "can_fail", False) for end in ends)

    @property
    def why_silent(self) -> str:
        """Why it may have no answer for a shot."""
        return (
            "belief propagation finds no errors for some shots, and nothing comes after it"
            if isinstance(self._decoder, (BpOsd, CompiledBpOsd))
            else "a limit in its text, such as `max`, may be too small"
        )

    def silent(self, det: np.ndarray) -> np.ndarray:
        """Which of these syndromes have no answer, of those that have been decoded. The predictions
        for them mean nothing, and these shots are counted as logical errors. Only decoders from a text (see
        `scalerqec.decoder_language`) and belief propagation alone have such syndromes.
        """
        return self._marked("silent", self._shown(det))

    def marks(self, det: np.ndarray) -> Counter[str]:
        """How many of these syndromes have each of the `MARKS`, of those that have been decoded."""
        shown = self._shown(det)
        return Counter({mark: int(self._marked(mark, shown).sum()) for mark in MARKS})

    def _timed(self, det: np.ndarray) -> np.ndarray:
        start = time.perf_counter()
        predicted = self._run(det)
        took = max(time.perf_counter() - start, 1e-9)
        self.decoded, self.seconds, self.quickest = (
            self.decoded + len(det),
            self.seconds + took,
            min(self.quickest, took),
        )
        return predicted

    def _decode(self, det: np.ndarray, again: bool) -> np.ndarray:
        if again or self._memory is None:
            return self._timed(det)
        rows, back = np.unique(det.view(f"V{det.shape[1]}").reshape(-1), return_inverse=True)
        keys = [row.tobytes() for row in rows]
        new = [key for key in keys if key not in self._memory]
        if new:
            # bytes per entry, with Python's overhead
            size = det.shape[1] + self._quiet.shape[1] + 200
            if (len(self._memory) + len(new)) * size > MEMORY:
                self._memory.clear()
                for some in self._marks.values():  # the empty syndrome is decoded only once
                    some &= {bytes(det.shape[1])}
                new = keys
            step = 4 if self.decoded < 1000 else AGAIN  # small codes have few syndromes
            # not every single one, if they come one by one
            twice = [] if self._steady else new[(step - 1 - self.decoded) % step :: step]
            predicted = self._timed(
                np.frombuffer(b"".join(new + twice), np.uint8).reshape(len(new) + len(twice), -1)
            )
            self._memory.update(zip(new, (row.tobytes() for row in predicted)))
            if any(
                self._memory[key] != row.tobytes() for key, row in zip(twice, predicted[len(new) :])
            ):
                raise self._guesses()
        return np.frombuffer(b"".join(self._memory[key] for key in keys), np.uint8).reshape(
            len(keys), self._quiet.shape[1]
        )[back]

    def failures(self, det: np.ndarray, obs: np.ndarray, *, may_guess: bool = False) -> np.ndarray:
        """For every shot, whether any observable is predicted wrongly.

        The decoder `may_guess` if every shot stands for itself, and if nothing is remembered.
        """
        return self.mistakes(det, obs, may_guess=may_guess).any(axis=1)

    def mistakes(self, det: np.ndarray, obs: np.ndarray, *, may_guess: bool = False) -> np.ndarray:
        """For every shot, which observables are predicted wrongly, bit-packed. If there is no answer
        for a shot, these are all.

        For `may_guess` see `failures`.
        """
        before, predicted = self.decoded, self(det)
        if obs.dtype != np.uint8 or obs.shape != predicted.shape:
            raise ValueError(
                f"expected bit-packed observables of shape {predicted.shape}, not {obs.dtype} "
                f"{obs.shape}"
            )
        wrong = predicted ^ obs
        wrong[self.silent(det)] = np.packbits(
            np.ones(self.num_observables, bool), bitorder="little"
        )
        self.counts.update(self.marks(det), shots=len(det))
        if not (self._steady or may_guess and self._memory is None):
            self._due += self.decoded - before + len(det) // 16
            # If a call takes long whatever it is for, there is not one more after every call.
            if (looks := self._due // AGAIN) and (
                not self._looked or self.seconds - self._looked >= 16 * self.quickest
            ):
                # failures first: one that comes from a wrong guess is right the next time
                some, self._due = np.argsort(~wrong.any(axis=1), kind="stable")[:looks], 0
                self.confirm(det[some], predicted[some])
                self._looked = self.seconds
        return wrong

    def gap(self, det: np.ndarray) -> np.ndarray:
        """How sure the decoder is about bit-packed syndromes: by how many dB the best explanation
        with another logical outcome is less likely than the best one of all (see
        `scalerqec.confidence.Gap`), and 0 if it predicts something else than this one. A gap of 10
        dB means 10 times less likely. Plain matching knows this, BP+OSD can estimate it well (see
        `scalerqec.BpOsd.gap`), and so can every decoder with a method gap(bool[shots, detectors])
        -> float[shots].
        """
        if not len(det):
            return np.zeros(0)
        det = (det ^ self._always[0]) & self._always[2] if self._always else det
        own, blocks = (
            getattr(self._decoder, "gap", None),
            np.array_split(det, len(det) * self.num_detectors // 50_000_000 + 1),
        )
        if own is not None:
            gaps = [np.asarray(own(unpack(block, self.num_detectors)), float) for block in blocks]
            if [gap.shape for gap in gaps] != [(len(block),) for block in blocks]:
                raise ValueError(
                    f"the method gap of {self.name} must return one number for every shot"
                )
            return np.concatenate(gaps)
        if self._matching is None:
            raise ValueError(
                "only plain matching and BP+OSD know the gap to the next logical outcome, and "
                f'here {self.name} decodes: use decoder="pymatching" or "bposd", or one of your '
                "own with a method gap(shots)"
            )
        if self._gap is None:
            # else the graph can differ from that of the model
            ours = self._arguments[1] is None or isinstance(self._arguments[1], str)
            self._gap = Gap.of_model(self._model) if ours else Gap.of_matching(self._matching)
        gaps = []
        for block in blocks:
            gap, outcome = self._gap(block)
            if self._gap.crossed:
                predicted = self._run(block)
                gap[(np.packbits(outcome, axis=1, bitorder="little") != predicted).any(axis=1)] = (
                    0.0
                )
            gaps.append(gap)
        return np.concatenate(gaps)

    def forget(self) -> None:
        """Remember nothing, from now on.

        Plain Monte Carlo can then use this decoder even if it guesses.
        """
        self._arguments, self._memory = (*self._arguments[:2], False), None

    def confirm(self, det: np.ndarray, predicted: np.ndarray, seconds: float = 0.0) -> None:
        """Ask an unknown decoder for these predictions a second time, and raise an error if they
        are different. With `seconds` it is asked for some of them, then for twice as many, and so
        on, until the time is over or `LOOKS` times.
        """
        start, n, rows = time.perf_counter(), min(64, len(det)), slice(None)
        while not self._steady:
            if seconds:
                # any odd number: neighbours are alike, and the time may be too short for all
                rows = np.arange(n, 2 * n, dtype=np.int64) * 40503 % len(det)
            if (self(det[rows], again=True) != predicted[rows]).any():
                raise self._guesses()
            n *= 2
            if n >= LOOKS or time.perf_counter() - start >= seconds:
                break

    def _guesses(self) -> Guesses:
        return Guesses(
            f"{self.name} gives different predictions for the same detectors, but equal shots are "
            "judged only once. It must not guess. "
            "Only `monte_carlo` can use a decoder that does, with Decoder(circuit, decoder, "
            "remember=False)"
        )


class Apart:
    """Several decoders, each of which sees some of the detectors. Their predictions are added
    modulo 2.
    """

    num_detectors: int
    num_observables: int

    def _take(self, parts: list[tuple[np.ndarray, str]], decoder: Any, how: str) -> None:
        """For each decoder, which detectors it sees (bool), and its errors."""
        size = f"\ndetector D{self.num_detectors - 1}" * (self.num_detectors > 0) + (
            f"\nlogical_observable L{self.num_observables - 1}" * (self.num_observables > 0)
        )
        self._sides = [np.packbits(seen, bitorder="little") for seen, _ in parts]
        self._decoders = [
            Decoder(stim.DetectorErrorModel(errors + size), decoder) for _, errors in parts
        ]
        self.ends = [d._decoder for d in self._decoders]  # what does the work
        self.specified = self._decoders[0].specified
        self.sees = np.logical_or.reduce(
            [d.sees & seen for d, (seen, _) in zip(self._decoders, parts)]
        )
        self.name = f"{self._decoders[0].name}, {how}"

    def decode_batch(self, shots: np.ndarray) -> np.ndarray:
        """The predictions of all decoders, added modulo 2: bool[shots, observables]."""
        det = np.packbits(np.asarray(shots, bool), axis=1, bitorder="little")
        flips = np.bitwise_xor.reduce(
            [decoder(det & side) for decoder, side in zip(self._decoders, self._sides)]
        )
        return unpack(flips, self.num_observables)

    def marked(self, mark: str, det: np.ndarray) -> np.ndarray:
        """Which packed syndromes have one of the `MARKS` for any of the decoders."""
        some: np.ndarray = np.logical_or.reduce(
            [d._marked(mark, d._shown(det & side)) for d, side in zip(self._decoders, self._sides)]
        )
        return some

    def gap(self, shots: np.ndarray) -> np.ndarray:
        """The smallest gap of the decoders, if all of them know theirs: see `Decoder.gap`."""
        det = np.packbits(np.asarray(shots, bool), axis=1, bitorder="little")
        least: np.ndarray = np.minimum.reduce(
            [decoder.gap(det & side) for decoder, side in zip(self._decoders, self._sides)]
        )
        return least


class SeparateXZ(Apart):
    """Decodes X and Z errors apart, as many papers on CSS codes do: one decoder sees only the X
    checks, another one only the Z checks, and a Y error counts for both of them.

        circuit = codes.bicycle_code("[[72,12,6]]").memory(6, "XZ")
        logical_error_rate(circuit, noise=SD6NoiseModel(0.004), decoder=decoding.SeparateXZ)

    For other settings, give a function that builds it: partial(SeparateXZ, decoder=partial(BpOsd,
    schedule="parallel", scale=0)).

    Args:
        dem: The error model of the circuit.
        decoder: For each kind of checks, everything that `Decoder` takes.
        kinds: 0 for every detector of an X check and 1 for every one of a Z check. By default the
            third coordinate of the detectors, as in the circuits of `scalerqec.codes`. A flag
            there, with four coordinates, belongs to the other side: that of an X check tells of X
            errors, which the Z checks see.
    """

    def __init__(self, dem: stim.DetectorErrorModel, decoder: Any = "bposd", kinds: Any = None):
        self.num_detectors, self.num_observables = dem.num_detectors, dem.num_observables
        if kinds is None:
            places = dem.get_detector_coordinates()
            kinds = [
                c[2] if len(c) == 3 else 1 - c[2] if len(c) == 4 else -1
                for _, c in sorted(places.items())
            ]
        kinds = np.asarray(kinds)
        if kinds.shape != (dem.num_detectors,) or not np.isin(kinds, (0, 1)).all():
            raise ValueError(
                "SeparateXZ must know for every detector whether it is of an X or of a Z check: "
                "pass kinds=, with 0 for X and 1 for Z"
            )
        errors = [
            (
                args,
                [
                    ([d for d in part if d[0] == "D"], [o for o in part if o[0] == "L"])
                    for part in map(str.split, parts.split("^"))
                ],
            )
            for args, parts in ERROR.findall(str(dem.flattened()))
        ]
        # An observable belongs to the checks that see alone what flips it.
        owners: dict[str, set[int]] = {f"L{i}": set() for i in range(dem.num_observables)}
        by_both = set()
        for _, parts in errors:
            seen = {int(kinds[int(d[1:])]) for detectors, _ in parts for d in detectors}
            for o in (o for _, observables in parts for o in observables):
                if len(seen) == 1:
                    owners[o] |= seen
                elif seen:
                    by_both.add(o)
        unclear = [
            o for o, owner in owners.items() if len(owner) > 1 or (not owner and o in by_both)
        ]
        if unclear:
            raise ValueError(
                f"X and Z checks cannot be decoded apart: {unclear[0]} belongs to none of them "
                "alone"
            )
        sides = []
        for kind in (0, 1):
            lines = []
            for args, parts in errors:
                kept = [
                    (
                        [d for d in detectors if kinds[int(d[1:])] == kind],
                        [o for o in observables if owners[o] == {kind}],
                    )
                    for detectors, observables in parts
                ]
                texts = [" ".join(d + o) for d, o in kept if d or o]
                if texts:
                    lines.append(f"error({args}) {' ^ '.join(texts)}")
            sides.append((kinds == kind, "\n".join(lines)))
        self._take(sides, decoder, "X and Z apart")


class EachObservable(Apart):
    """Decodes every observable by itself, each one with the checks that are near it.

    Transversal gates carry errors from one patch to others. Then many errors flip more than two
    detectors, which matching cannot use, but few of them flip more than two that are near the same
    observable (arXiv:2505.13587, arXiv:2505.13599).

        logical_error_rate(circuit, decoder=decoding.EachObservable)
        logical_error_rate(circuit, decoder=partial(EachObservable, decoder=decoders.matching()))

    The detectors form groups, such as the X checks of one patch in one round. A group is near an
    observable if some error flips the observable and one detector, and this one is in the group.
    So this is for patches with a boundary.

    Args:
        dem: The error model of the circuit.
        decoder: For each observable, everything that `Decoder` takes.
        groups: To which group a detector belongs: a function of its coordinates, or a list with a
            name for every detector. By default its first three coordinates. In the circuits of
            `Program` they are the ancilla, the time and the kind of the check. There, with m qubits
            in every patch, use ``groups=lambda at: (at[0] // m, at[1], at[2])``.
        split: An error that flips more than two detectors near an observable is split into smaller
            errors there. With False it is left out, as in both papers. Ten patches of distance 3
            with random gates then failed 1.5 times as often.
    """

    def __init__(
        self,
        dem: stim.DetectorErrorModel,
        decoder: Any = "pymatching",
        groups: Any = None,
        split: bool = True,
    ):
        self.num_detectors, self.num_observables = dem.num_detectors, dem.num_observables
        places = [at for _, at in sorted(dem.get_detector_coordinates().items())]
        if groups is None:
            groups = [tuple(at[:3]) for at in places if len(at) >= 3]
        groups = list(map(groups, places) if callable(groups) else groups)
        if len(groups) != self.num_detectors or len(set(groups)) == len(groups) > 1:
            raise ValueError(
                "EachObservable must know which detectors belong together, such as the X checks of "
                "one patch in one round: pass groups=, a function of the coordinates of a detector, "
                f"or a list with a name for each of the {self.num_detectors} detectors"
            )
        errors, parts = by_detectors(dem), []
        for k in range(self.num_observables):
            if not any(k in flips for found in errors.values() for flips in found):
                continue  # nothing to predict
            near = {
                groups[detectors[0]]
                for detectors, found in errors.items()
                if len(detectors) == 1 and any(k in flips for flips in found)
            }
            if not near:
                raise ValueError(
                    f"observable L{k} cannot be decoded by itself: no error flips it and one "
                    "detector, as at the boundary of a patch"
                )
            seen = np.array([group in near for group in groups])
            here: Known = {}
            for detectors, found in errors.items():
                for flips, p in found.items():
                    add_error(here, tuple(d for d in detectors if seen[d]), (k,) * (k in flips), p)
            here.pop((), None)
            smaller = split_by_basis(here, bases(here, self.num_detectors))
            small: Known = {}
            for detectors, found in here.items():
                for flips, p in found.items():
                    if len(detectors) <= 2:
                        add_error(small, detectors, flips, p)
                    elif split:
                        for part in smaller(detectors, flips) or ():
                            add_error(small, *part, p)
            lines = []
            for detectors, found in small.items():
                without, flipped = found.get((), 0.0), found.get((k,), 0.0)
                p = without + flipped - 2 * without * flipped
                # two errors look the same, and only one flips the observable: the likelier one counts
                lines.append(f"error({p!r}) {_targets((detectors, (k,) * (flipped > without)))}")
            parts.append((seen, "\n".join(lines)))
        if not parts:
            raise ValueError("no error flips an observable, so there is nothing to decode")
        self._take(parts, decoder, "each observable by itself")


def _in_percent(x: float) -> str:
    """With two digits, and 100 instead of 1e+02."""
    return f"{float(f'{100 * x:.2g}'):g}"


def _knows_correlations(matching: Matching) -> bool:
    """Whether it was built with enable_correlations=True."""
    try:
        matching.decode_batch(np.zeros((1, matching.num_detectors), bool), enable_correlations=True)
    except ValueError:
        return False
    return True


def _split(circuit: stim.Circuit, matching: bool = False) -> tuple[stim.DetectorErrorModel, str]:
    """The error model of a circuit, and "" or why Stim could not split all errors into parts that
    PyMatching understands. For `matching`, parts without detectors, which it ignores, are no
    reason.
    """
    problem = LARGER
    # Channels such as PAULI_CHANNEL_1 become independent errors here. This changes only what the
    # decoder believes about the noise, by a relative amount of order p; the sampled shots stay
    # exact.
    for split in (True, False):
        try:
            model = circuit.detector_error_model(
                decompose_errors=split, approximate_disjoint_errors=True
            )
        except ValueError as error:
            reason = error
            continue
        # Stim's parts have at most two detectors, but one of them may be an observable alone
        text = str(model) if split else ""
        if split and not matching and ("^ L" in text or ") L" in text) and IGNORED.search(text):
            problem = ALONE
            continue
        return model, "" if split else problem
    # DEPOLARIZE1(p > 3/4) has no error model, but the same channel in other words has one
    if "over-mixing" in str(reason):
        text = re.sub(
            r"DEPOLARIZE([12])(?:\[[^]]*\])?\(([^)]*)\)", _in_other_words, circuit_text(circuit)
        )
        return _split(stim.Circuit(text), matching)
    raise ValueError(_random_bit(circuit) or str(reason).splitlines()[0]) from reason


class _SingleErrors:
    """The first `SINGLE` errors of a model, each one alone."""

    def __init__(self, model: stim.DetectorErrorModel):
        # not a slice: that of Stim 1.15 loses the tags
        errors = ERROR.findall("\n".join(map(str, islice(model.flattened(), SINGLE))))
        errors = [e for e in errors if float(e[0])]  # the others never happen
        self.targets = [targets for _, targets in errors]
        self.rates = np.array([float(p) for p, _ in errors])
        self.det = np.zeros((len(errors), model.num_detectors), bool)
        self.obs = np.zeros((len(errors), model.num_observables), bool)
        for det, obs, targets in zip(self.det, self.obs, self.targets):
            # it may occur in several parts of the error; twice is not at all
            for target in targets.replace("^", "").split():
                (det if target[0] == "D" else obs)[int(target[1:])] ^= True

    @property
    def weak(self) -> stim.DetectorErrorModel:
        """A model with these errors and weak noise, where one error is always more likely than two.
        So the strength of the noise makes no difference.
        """
        rates = self.rates * (1e-4 / (self.rates.max(initial=0) or 1))
        lines = [f"error({p}){targets}" for p, targets in zip(rates, self.targets)]
        # the last ones may occur in none of these errors
        detectors, observables = self.det.shape[1], self.obs.shape[1]
        lines += [f"detector D{detectors - 1}"] * (detectors > 0)
        lines += [f"logical_observable L{observables - 1}"] * (observables > 0)
        return stim.DetectorErrorModel("\n".join(lines))

    def wrong(self, decoder: Any) -> np.ndarray:
        """Which of them the decoder decodes wrongly."""
        found: np.ndarray = (decoder.decode_batch(self.det) != self.obs).any(axis=1)
        return found

    def part(self, decoder: Any) -> float:
        """The part of the noise that these are."""
        return float(self.rates[self.wrong(decoder)].sum() / (self.rates.sum() or 1))


def _pairs_in_one_basis(circuit: stim.Circuit) -> tuple[np.ndarray, np.ndarray]:
    """All pairs of detectors that one Pauli error after an operation or one wrong result flips.

    First those in one basis, then those in two: there, the two other Pauli errors at the same place
    flip one of the detectors each, so the error is both of them at the same time. In a CSS code
    this is a Y error in a corner. In the XY code it is a Z error.
    """
    probe = stim.Circuit()
    for step in circuit.without_noise().flattened():
        probe.append(step)
        qubits = [t.qubit_value for t in step.targets_copy() if t.qubit_value is not None]
        if qubits:
            probe.append("DEPOLARIZE1", qubits, 0.1)
    found = _engine.sensitivities(str(probe))
    outputs = circuit.num_detectors + circuit.num_observables
    x, z, results = (
        csr_array((np.ones(len(bits), np.int8), bits, start), shape=(len(start) - 1, outputs))[
            :, : circuit.num_detectors
        ]
        for bits, start in ((found[k + "_bits"], found[k + "_start"]) for k in ("x", "z", "rec"))
    )
    y = x + z
    y.data %= 2
    y.eliminate_zeros()
    pairs: tuple[list[np.ndarray], list[np.ndarray]] = [], []
    for flips, *others in ((x, y, z), (y, x, z), (z, x, y), (results,)):
        two = np.diff(flips.indptr) == 2
        both = np.full(len(two), len(others) > 0)
        for other in others:
            both &= np.diff(other.indptr) == 1
        for found_pairs, these in zip(pairs, (two & ~both, two & both)):
            found_pairs.append(flips.indices[flips.indptr[:-1][these][:, None] + [0, 1]])
    return np.concatenate(pairs[0]), np.concatenate(pairs[1])


def _targets(part: Part) -> str:
    """As in an error model of Stim."""
    return " ".join([*(f"D{d}" for d in part[0]), *(f"L{k}" for k in part[1])])


def _by_basis(
    model: stim.DetectorErrorModel, circuit: stim.Circuit | None = None, *, two: bool = False
) -> stim.DetectorErrorModel | None:
    """The error model with all errors split by `split_by_basis`, or None if some errors have no
    parts. With `two`, it is also None if the circuit shows that the code does not have two bases.

    The circuit tells which errors with two detectors are of two bases (`_pairs_in_one_basis`). In a
    model they are those that do the same as two smaller errors (`bases`).

    A surface code with a twist or a folded patch, as for a logical Y, does not have two bases, and
    these parts fail 6 to 13 % more often than Stim's. Then an error of two bases has both detectors
    in one. A model does not show which errors these are.
    """
    errors = by_detectors(model)
    if circuit is None:
        basis = bases(errors, model.num_detectors)
    else:
        pairs, across = _pairs_in_one_basis(circuit)
        basis = connected(pairs, model.num_detectors)
        if two and (basis[across[:, 0]] == basis[across[:, 1]]).any():
            return None
    parts = split_by_basis(errors, basis)
    lines = [str(line) for line in model.flattened() if line.type != "error"]
    for detectors, known in errors.items():
        for observables, p in known.items():
            found = parts(detectors, observables) if detectors else (((), observables),)
            if found is None:
                return None
            lines.append(f"error({p!r}) {' ^ '.join(map(_targets, found))}")
    # The sizes must stay the same.
    lines += [f"detector D{model.num_detectors - 1}"] * (model.num_detectors > 0) + [
        f"logical_observable L{model.num_observables - 1}"
    ] * (model.num_observables > 0)
    return stim.DetectorErrorModel("\n".join(lines))


def _in_other_words(depolarize: re.Match) -> str:
    qubits, p = int(depolarize[1]), float(depolarize[2])
    paulis = 4**qubits - 1
    return f"PAULI_CHANNEL_{qubits}({', '.join([repr(p / paulis)] * paulis)})"


def _random_bit(circuit: stim.Circuit) -> str:
    """A sentence about a detector or observable that is random without noise, if there is one."""
    table = _engine.compile_circuit(str(circuit.without_noise()))
    if not len(table.coin_bits):
        return ""
    bit = int(table.coin_bits.min())
    name = f"detector D{bit}" if bit < table.detectors else f"observable L{bit - table.detectors}"
    return (
        f"{name} is random even without noise, so nothing can be learned from it: it must be a "
        "parity of measurements that has a fixed value"
    )


def _rebuild(source: str | stim.DetectorErrorModel, decoder: Any, remember: bool | None) -> Decoder:
    return Decoder(source, decoder, remember=remember)
