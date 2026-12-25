"""Are two noisy circuits the same experiment?

::

    from scalerqec import same_experiment

    match = same_experiment(my_circuit, stim.Circuit.from_file("published.stim"))
    print(match)                  # the same experiment: 1248 mechanisms and 24 detectors agree
    match.detectors               # number in the first -> number in the second

What a decoder sees of a circuit is its error model: a list of independent faults, each with a probability, the detectors that
it changes and the observables that it flips. Two circuits whose lists agree have the same logical error rate with every decoder,
whatever their gates are. The detectors may have other numbers in the second circuit, so a renumbering is searched for. The
answer is a proof in both directions: a renumbering is checked fault by fault, and if there is none, a property that does not
depend on the numbering differs, or all possibilities were tried.

This is the way to check a circuit of your own against one that a paper has published.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import stim

from .inputs import experiment

Fault = tuple[frozenset[int], frozenset[int]]  # detectors, observables
Model = dict[Fault, float]


@dataclass(frozen=True)
class Match:
    """The answer of `same_experiment`. It is true if the experiments are the same."""

    detectors: dict[int, int] | None  # from the numbers of the first to those of the second
    reason: str

    def __bool__(self) -> bool:
        return self.detectors is not None

    def __str__(self) -> str:
        return self.reason


def same_experiment(a: Any, b: Any, *, tolerance: float = 1e-6, noise: Any = None) -> Match:
    """Look for a renumbering of the detectors that turns one error model into the other.

    Args:
        a, b: Noisy circuits, detector error models, or anything else that `logical_error_rate` accepts.
        tolerance: Probabilities that differ by less than this factor are equal. Published circuits often have few digits.
        noise: A noise model for both, if the circuits have none.
    """
    first, second = _model(a, noise), _model(b, noise)
    sizes = [(len(m), len({d for f, _ in m for d in f})) for m in (first, second)]
    if sizes[0] != sizes[1]:
        return Match(None, "different: the first has {} mechanisms on {} detectors, the second {} on {}".format(*sizes[0], *sizes[1]))
    classes = _classes([*first.values(), *second.values()], tolerance)
    one, two = ([(f, (classes[p], o)) for (f, o), p in m.items()] for m in (first, second))
    counts = [Counter((len(f), len(o), p) for f, (p, o) in m) for m in (one, two)]
    for x in counts[0] - counts[1]:
        p = min(p for p, c in classes.items() if c == x[2])
        what = f"with probability {p:.4g} that change {x[0]} detector(s) and {x[1]} observable(s)"
        return Match(None, f"different: the first has {counts[0][x]} mechanism(s) {what}, the second {counts[1][x]}")
    found = _search(one, two, {}, {})
    if found is None:
        return Match(None, "different: the mechanisms have the same sizes and probabilities, but they are connected in another way")
    return Match(found, f"the same experiment: {len(one)} mechanisms and {len(found)} detectors agree")


def _model(source: Any, noise: Any) -> Model:
    """All faults with an effect. Faults with the same effect are one."""
    if isinstance(source, stim.DetectorErrorModel):
        dem = source
    elif isinstance(source, stim.Circuit) and noise is None:
        dem = source.detector_error_model(approximate_disjoint_errors=True)
    else:
        e = experiment(source, noise=noise)
        dem = stim.Circuit(e.text).detector_error_model(approximate_disjoint_errors=True)
        e.close()
    model: dict[Fault, float] = defaultdict(float)
    for op in dem.flattened():
        if op.type == "error" and (p := op.args_copy()[0]) > 0:
            detectors, observables = set(), set()
            for t in op.targets_copy():
                if t.is_relative_detector_id():
                    detectors ^= {t.val}
                elif t.is_logical_observable_id():
                    observables ^= {t.val}
            fault = frozenset(detectors), frozenset(observables)
            model[fault] = model[fault] * (1 - p) + p * (1 - model[fault])
    model.pop((frozenset(), frozenset()), None)
    return dict(model)


def _classes(values: list[float], tolerance: float) -> dict[float, int]:
    """Numbers for groups of probabilities that are equal within the tolerance."""
    classes, last, number = {}, 0.0, 0
    for p in sorted(set(values)):
        if p > last * (1 + tolerance):
            number += 1
        classes[p], last = number, p
    return classes


Faults = list[tuple[frozenset[int], tuple[int, frozenset[int]]]]


def _colours(faults: Faults, fixed: dict[int, int], names: dict[Any, int]) -> dict[int, int]:
    """Refine the colours of the detectors until the faults around them tell no more (Weisfeiler and Leman).

    `names` gives equal situations the same number in both models."""
    around = defaultdict(list)
    for i, (detectors, _) in enumerate(faults):
        for d in detectors:
            around[d].append(i)
    colour = {d: fixed.get(d, 0) for d in around}
    while True:
        seen = [names.setdefault((kind, tuple(sorted(colour[d] for d in f))), len(names) + 1) for f, kind in faults]
        new = {d: names.setdefault((colour[d], tuple(sorted(seen[i] for i in mine))), len(names) + 1) for d, mine in around.items()}
        if len(set(new.values())) == len(set(colour.values())):
            return new
        colour = new


def _search(a: Faults, b: Faults, fixed_a: dict[int, int], fixed_b: dict[int, int]) -> dict[int, int] | None:
    names: dict[Any, int] = {}
    ca, cb = _colours(a, fixed_a, names), _colours(b, fixed_b, names)
    if Counter(ca.values()) != Counter(cb.values()):
        return None
    groups = defaultdict(lambda: ([], []))
    for side, colours in enumerate((ca, cb)):
        for d, c in colours.items():
            groups[c][side].append(d)
    several = [pair for pair in groups.values() if len(pair[0]) > 1]
    if not several:
        renumber = {x[0]: y[0] for x, y in groups.values()}
        moved = Counter((frozenset(renumber[d] for d in f), kind) for f, kind in a)
        return renumber if moved == Counter(b) else None
    ones, others = min(several, key=lambda pair: len(pair[0]))
    mark = -1 - len(fixed_a)  # one detector gets a colour of its own, and so must its partner
    for other in others:
        found = _search(a, b, {**fixed_a, ones[0]: mark}, {**fixed_b, other: mark})
        if found is not None:
            return found
    return None
