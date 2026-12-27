"""Decoders that decide step by step: some detectors first, and then others.

A real quantum computer cannot wait for the end of a circuit. `Windows` looks at a few rounds, keeps
the errors that begin in the first ones, and goes on with the rest:

    from functools import partial
    from scalerqec.windows import Windows

    logical_error_rate(circuit, decoder=partial(Windows, width=10, commit=5))

`InSteps` is the general form. With it, one decoder can take the Z checks first, and then the X checks
with what the errors that it has found do to them:

    logical_error_rate(circuit, decoder=partial(InSteps, steps=lambda at: at[2] == 0))

Any decoder can do the work in the steps. If it explains what it sees in every step, then the errors
that were kept explain all detectors together: an error is decided in the first step that has one of
its detectors, so no later step changes what an earlier one has explained.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from itertools import pairwise
from typing import Any

import numpy as np
import stim

from .bp_osd import BpOsd, Known, add_error, bases, by_detectors, split_by_basis
from .certified import CompiledBpOsd
from .decoders import OurDecoder
from .decoding import Apart, Decoder
from .sampling import unpack

# the probability of an error, and what it flips: detectors, and observables with numbers after these
Error = tuple[float, frozenset[int]]
Seen = tuple[int, ...]  # the detectors of an error, or of a part of it, that a step sees


class InSteps(Apart):
    """Decodes in steps. Each detector belongs to one step. An error belongs to the first step that has
    one of its detectors, and this step decides whether it has happened. What it flips elsewhere is
    undone before the next step.

    Several errors can look the same in a step and flip different things later. What one of them flips
    is undone, the one that is closest to all others. The difference to another one is an error that
    waits for a later step.

    Args:
        dem: The error model of the circuit.
        steps: The step of every detector: a function of its coordinates, or a list with a number for
            each one. The numbers only say which step comes first.
        decoder: For every step, everything that `scalerqec.decoding.Decoder` takes. By default
            PyMatching if it can use all errors, and else BP+OSD.
        ahead: How many of the following steps a step also sees, before they are decided.
        split: Whether an error that flips more than two detectors in a step is split into smaller
            ones, which are decided one by one, as matching needs it. One without such parts is left
            out. By default for all decoders but BP+OSD. Matching without `ahead` takes the detectors
            of a step as those of one basis; if each step has both, use `Windows`.
    """

    def __init__(
        self,
        dem: stim.DetectorErrorModel,
        steps: Callable[[list[float]], float] | Sequence[float],
        decoder: Any = None,
        ahead: int = 0,
        split: bool | None = None,
    ):
        own = _ranks(dem, steps, "steps=")
        sees = [(own >= k) & (own <= k + ahead) for k in range(own.max(initial=-1) + 1)]
        self._plan(dem, decoder, own, sees, split, None if ahead else 0 * own)
        self.name = f"{self._decoders[0].name}, in {len(sees)} steps"

    def _plan(
        self,
        dem: stim.DetectorErrorModel,
        decoder: Any,
        own: np.ndarray,
        sees: list[np.ndarray],
        split: bool | None,
        basis: np.ndarray | None = None,
    ) -> None:
        """Builds the decoder of every step.

        Args:
            own: The step to which each detector belongs.
            sees: For each step, which detectors it sees (bool).
            basis: A number for each detector. Small errors flip detectors with the same one. By
                default two detectors have the same one if an error flips just these two.
        """
        self.num_detectors, self.num_observables = dem.num_detectors, dem.num_observables
        known = by_detectors(dem)
        errors = [
            (p, frozenset(detectors) | {len(own) + o for o in observables})
            for detectors, found in known.items()
            for observables, p in found.items()
        ]
        steps = _Steps(own, sees, bases(known, len(own)) if basis is None else basis)
        if decoder is None or split is None:
            split = not _is_bp_osd(decoder)
        models = [*steps.models(errors, split)]
        if decoder is None:
            decoder = "bposd" if steps.left_out else "pymatching"
            if steps.left_out:
                models = [*steps.models(errors, False)]
        built: dict[str, Decoder] = {}  # equal steps have one decoder
        self._decoders, self._sees, self._flips = [], [], []
        for (model, flips), seen in zip(models, sees):
            if not len(flips):  # nothing that it finds matters
                continue
            if model not in built:
                built[model] = Decoder(stim.DetectorErrorModel(model), decoder)
            self._decoders.append(built[model])
            self._sees.append(np.flatnonzero(seen))
            self._flips.append(flips)
        if not self._decoders:
            raise ValueError("no error flips an observable, so there is nothing to decode")
        self.ends = [d._decoder for d in self._decoders]
        self.specified = self._decoders[0].specified
        self.sees = np.zeros(self.num_detectors, bool)
        for d, places in zip(self._decoders, self._sees):
            self.sees[places] |= d.sees

    def _walk(self, left: np.ndarray) -> Iterator[tuple[Decoder, np.ndarray]]:
        """Every step with the packed syndromes that it sees, after what the steps before have found.

        Args:
            left: bool[shots, detectors + observables], with the detection events. At the end it has
                the predictions.
        """
        for decoder, places, flips in zip(self._decoders, self._sees, self._flips):
            det = np.packbits(left[:, places], axis=1, bitorder="little")
            left[:, flips] ^= unpack(decoder(det), len(flips))
            yield decoder, det

    def _start(self, shots: np.ndarray) -> np.ndarray:
        return np.hstack([shots, np.zeros((len(shots), self.num_observables), bool)])

    def decode_batch(self, shots: np.ndarray) -> np.ndarray:
        """The predictions: bool[shots, observables]."""
        left = self._start(np.asarray(shots, bool))
        for _ in self._walk(left):
            pass
        return left[:, self.num_detectors :]

    def marked(self, mark: str, det: np.ndarray) -> np.ndarray:
        """Which packed syndromes have one of the `MARKS` in any of the steps."""
        some = np.zeros(len(det), bool)
        if any(decoder._marks[mark] for decoder in self._decoders):
            for decoder, seen in self._walk(self._start(unpack(det, self.num_detectors))):
                some |= decoder._marked(mark, decoder._shown(seen))
        return some

    def gap(self, shots: np.ndarray) -> np.ndarray:
        """Not known: a step does not know what the others would find."""
        raise ValueError(f"nobody knows the gap to the next logical outcome for {self.name}")


class Windows(InSteps):
    """Decodes a few rounds, keeps the errors that begin in the first ones, and goes on with the rest.

    The last window keeps all errors that are left. In the others, errors can reach beyond the window.
    They have fewer detectors there.

    Args:
        dem: The error model of the circuit.
        width: How many rounds a window has.
        commit: From how many rounds errors are kept, and by how many the next window is further. By
            default half of them.
        decoder: For every window, everything that `scalerqec.decoding.Decoder` takes. By default
            PyMatching if it can use all errors, and else BP+OSD.
        round_of: The round of a detector: a function of its coordinates, or a list with a number for
            each one. By default the coordinate that never falls from one detector to the next.
        split: As in `InSteps`.
    """

    def __init__(
        self,
        dem: stim.DetectorErrorModel,
        width: int,
        commit: int | None = None,
        decoder: Any = None,
        round_of: Callable[[list[float]], float] | Sequence[float] | None = None,
        split: bool | None = None,
    ):
        commit = max(1, width // 2) if commit is None else commit
        if not 1 <= commit <= width:
            raise ValueError(
                f"a window of {width} rounds cannot keep the errors of {commit}: commit must be "
                "between 1 and width"
            )
        rounds = _ranks(dem, _rounds(dem) if round_of is None else round_of, "round_of=")
        count = int(rounds.max(initial=0)) + 1
        last = max(0, -((width - count) // commit))  # the first window that reaches the end
        own = np.minimum(rounds // commit, last)
        ends = [k * commit + width for k in range(last)] + [count]
        sees = [(own >= k) & (rounds < end) for k, end in enumerate(ends)]
        self._plan(dem, decoder, own, sees, split)
        self.name = f"{self._decoders[0].name}, in windows of {width} rounds that keep {commit}"


class _Steps:
    """What the decoders of the steps get.

    Attributes:
        own: The step to which each detector belongs.
        sees: For each step, which detectors it sees (bool).
        basis: A number for each detector. A small error flips only detectors with the same one.
        left_out: Whether an error was left out because it has no small parts.
    """

    def __init__(self, own: np.ndarray, sees: list[np.ndarray], basis: np.ndarray):
        self.own, self.sees, self.basis = own, sees, basis
        self.left_out = False

    def models(self, errors: Iterable[Error], split: bool) -> Iterator[tuple[str, np.ndarray]]:
        """For each step an error model of what it sees. Its observables are the detectors of later
        steps and the observables of the circuit, as far as an error that is decided here flips them.
        The second result has their numbers, with those of observables after all detectors.
        """
        waiting: list[list[Error]] = [[] for _ in self.sees]  # by the step that decides them
        for error in errors:
            self._wait(waiting, error)
        for k, seen in enumerate(self.sees):
            now, last = waiting[k], int(self.own[seen].max(initial=k))
            shown = now + [error for some in waiting[k + 1 : last + 1] for error in some]
            parts = self._parts([(p, self._detectors(flips, seen)) for p, flips in shown], split)
            due = [[v for v in views if k in self.own[[*v]]] for views in parts]
            later = [frozenset(x for x in flips if self._after(x, k)) for _, flips in now]
            likely = _likely([p for p, _ in now], due, later)
            for (p, _), views, rest in zip(now, due, later):
                for v in views:
                    rest ^= likely[v]
                self._wait(waiting, (p, rest))
            yield _model(seen, [(p, views) for (p, _), views in zip(shown, parts)], likely)

    def _detectors(self, flips: Iterable[int], seen: np.ndarray) -> Seen:
        return tuple(sorted(x for x in flips if x < len(self.own) and seen[x]))

    def _after(self, x: int, k: int) -> bool:
        """Whether this is an observable, or a detector that a step after step k decides."""
        return x >= len(self.own) or bool(self.own[x] > k)

    def _wait(self, waiting: list[list[Error]], error: Error) -> None:
        """Nobody can see an error without detectors."""
        if steps := [self.own[x] for x in error[1] if x < len(self.own)]:
            waiting[min(steps)].append(error)

    def _parts(self, errors: list[tuple[float, Seen]], split: bool) -> list[list[Seen]]:
        """For each error the parts that are decided one by one."""
        if not split:
            return [[v] if v else [] for _, v in errors]
        small: Known = {}
        for p, v in errors:
            if 0 < len(v) <= 2:
                add_error(small, v, (), p)
        smaller = split_by_basis(small, self.basis)
        parts = [smaller(v, ()) if v else () for _, v in errors]
        self.left_out |= None in parts
        return [[v for v, _ in some or ()] for some in parts]


def _likely(
    probability: list[float], due: list[list[Seen]], later: list[frozenset[int]]
) -> dict[Seen, frozenset[int]]:
    """For errors that look the same in a step, what one of them flips later: the one that is closest
    to all others, so that as little as possible is left for later steps.

    Args:
        probability: Of each error.
        due: The parts of each error that the step decides.
        later: What it flips after this step.
    """
    found: dict[Seen, dict[frozenset[int], float]] = {v: {} for views in due for v in views}
    for p, views, flips in zip(probability, due, later):
        if len(views) == 1:  # with two of them, nobody knows which one flips it
            ways = found[views[0]]
            ways[flips] = ways.get(flips, 0.0) + p

    def left(one: frozenset[int], ways: dict[frozenset[int], float]) -> tuple[float, int]:
        return sum(p * len(one ^ other) for other, p in ways.items()), len(one)

    return {
        v: min(ways, key=lambda one: left(one, ways), default=frozenset())
        for v, ways in found.items()
    }


def _model(
    seen: np.ndarray, errors: list[tuple[float, list[Seen]]], does: dict[Seen, frozenset[int]]
) -> tuple[str, np.ndarray]:
    """The error model for the detectors that are `seen`. A part of an error also flips what it `does`,
    and the second result has the numbers of these observables.
    """
    numbers = np.array(sorted({x for flips in does.values() for x in flips}), int)
    place, text = np.cumsum(seen) - 1, {}
    for v in {v for _, views in errors for v in views}:
        flips = np.searchsorted(numbers, sorted(does.get(v, ())))
        text[v] = " ".join([f"D{place[d]}" for d in v] + [f"L{i}" for i in flips])
    lines: dict[str, float] = {}
    for p, views in errors:
        if line := " ^ ".join(text[v] for v in views):
            q = lines.get(line, 0.0)
            lines[line] = p + q - 2 * p * q
    sizes = [f"detector D{seen.sum() - 1}"] * bool(seen.any())
    sizes += [f"logical_observable L{len(numbers) - 1}"] * bool(len(numbers))
    return "\n".join([f"error({p!r}) {line}" for line, p in lines.items()] + sizes), numbers


def _ranks(dem: stim.DetectorErrorModel, numbers: Any, name: str) -> np.ndarray:
    """0 for the detectors with the smallest number, 1 for those with the next one, and so on."""
    if callable(numbers):
        numbers = [numbers(at) for _, at in sorted(dem.get_detector_coordinates().items())]
    numbers = np.asarray(numbers, float)
    if numbers.shape != (dem.num_detectors,) or not np.isfinite(numbers).all():
        raise ValueError(
            f"{name} must be a function of the coordinates of a detector, or a list with a number for "
            f"each of the {dem.num_detectors} detectors"
        )
    ranks: np.ndarray = np.unique(numbers, return_inverse=True)[1]
    return ranks.reshape(-1)


def _rounds(dem: stim.DetectorErrorModel) -> list[float]:
    """The coordinate that never falls from one detector to the next, and has the most values."""
    places = [at for _, at in sorted(dem.get_detector_coordinates().items())]
    same = len({*map(len, places)}) == 1
    rising = [at for at in zip(*places) if same and all(a <= b for a, b in pairwise(at))]
    counts = sorted((len({*at}) for at in rising), reverse=True)
    if not counts or counts[0] == 1 or counts[0] in counts[1:]:
        raise ValueError(
            "the coordinates of the detectors do not tell their rounds: pass round_of=, a function of "
            "the coordinates of a detector, or a list with the round of every detector"
        )
    return [*max(rising, key=lambda at: len({*at}))]


def _is_bp_osd(decoder: Any) -> bool:
    """Whether it takes an error as a whole: BP+OSD of this package, with any options."""
    given = decoder.given if isinstance(decoder, OurDecoder) else decoder
    given = getattr(given, "func", given)
    return given is BpOsd or given is CompiledBpOsd or isinstance(given, str) and given == "bposd"
