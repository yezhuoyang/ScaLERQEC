"""Hotspots: which faults are behind the logical errors?

The analysis samples shots of a noisy circuit, lets a decoder judge them, and looks at the faults in
the shots with a logical error. For every fault site, and for every category of sites (see
``qepg.auto_label``), it estimates

    P(fired | logical error),

the probability that an error happened there, given that the shot ended in a logical error. The
estimate is a ratio of two counts, without bias, and has an exact 95 % interval (Clopper-Pearson).
Around a probability q its half width is about 2 sqrt(q (1 - q) / K) for K logical errors, so a few
hundred of them are needed. Every interval holds with 95 % for itself: among 100 sites, expect up to
5 that lie outside of theirs. P(fired) without the condition is calculated from the noise, not
sampled.

A site that is noisy also fires in many shots without a logical error. The *lift*, P(fired | logical
error) / P(fired), says how much more often it fires in the failing ones. A logical error usually
takes several faults, so the probabilities of all sites add up to more than 1.

`scalerqec.diagnose` answers the same question for any circuit, also where failures are too rare to
sample, and draws the result.

Typical usage::

    from scalerqec.Analysis.hotspot import HotspotAnalyzer

    analyzer = HotspotAnalyzer(qepg_graph, label_map, decoder=matcher)
    result = analyzer.analyze(noise_probs, num_shots=1_000_000)
    analyzer.print_report(result)
"""

from __future__ import annotations

import itertools
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import stim

from .. import qepg
from ..Clifford.noiselabel import NoiseLabelMap
from ..decoding import Decoder as _Decoder
from ..rare.estimate import binomial_interval

# shots * (outputs + fault sites) that are treated at a time; they take up to 100 MB
CELLS = 10_000_000


class Decoder(Protocol):
    """Any object with this method can judge the shots, for example a pymatching.Matching or a
    scalerqec.bp_osd.BpOsd.
    """

    def decode_batch(self, detector_outcomes: np.ndarray) -> np.ndarray:
        """bool[shots, detectors] -> 0 or 1 for [shots, observables], or [shots] if there is one
        observable.
        """
        ...


@dataclass
class CategoryReport:
    """What the sites of one category have to do with logical errors.

    A category *fires* if any of its sites does.

    Attributes:
        category: The label.
        count: Number of fault sites with this label.
        p_fired: P(fired), calculated from the noise.
        p_fired_given_error: P(fired | logical error).
        p_error_given_fired: P(logical error | fired); nan if the category never fires.
        lift: ``p_fired_given_error / p_fired``; nan if the category never fires.
        num_logical_errors: Number of shots with a logical error.
        low, high: 95 % interval for ``p_fired_given_error``.
    """

    category: str
    count: int
    p_fired: float
    p_fired_given_error: float
    p_error_given_fired: float
    lift: float
    num_logical_errors: int
    low: float = 0.0
    high: float = 1.0


@dataclass
class SiteReport:
    """What one fault site has to do with logical errors.

    Attributes:
        site: Its number: the order of the noise targets in the circuit.
        line: The line of the circuit that it belongs to.
        qubit: Its qubit.
        category: Its label.
        p_fired, p_fired_given_error, lift, low, high: As in :class:`CategoryReport`.
    """

    site: int
    line: int
    qubit: int
    category: str
    p_fired: float
    p_fired_given_error: float
    lift: float
    low: float
    high: float


@dataclass
class HotspotResult:
    """The result of :meth:`HotspotAnalyzer.analyze`.

    Attributes:
        num_shots: Number of shots.
        num_logical_errors: Number of shots with a logical error.
        ler: The logical error rate, ``num_logical_errors / num_shots``.
        category_reports: One report per category, highest lift first. Empty if there was no logical
            error.
        config_reports: The combinations of categories that fired together in shots with a logical
            error, the most frequent one first: dicts with ``configuration``, ``count``,
            ``fraction`` and ``categories``.
        site_reports: One report per fault site, highest ``p_fired_given_error`` first.
        low, high: 95 % interval for ``ler``.
    """

    num_shots: int
    num_logical_errors: int
    ler: float
    category_reports: list[CategoryReport]
    config_reports: list[dict[str, Any]]
    site_reports: list[SiteReport] = field(default_factory=list)
    low: float = 0.0
    high: float = 1.0


class HotspotAnalyzer:
    """Attributes logical errors to fault sites and their categories.

    Args:
        qepg_graph: The circuit, from ``qepg.compile_QEPG()``. It may have several observables; a
            shot has a logical error if the decoder predicts any of them wrongly.
        label_map: A label for every fault site of this circuit: from ``qepg.auto_label()``, or a
            :class:`~scalerqec.Clifford.noiselabel.NoiseLabelMap`.
        decoder: Any object with ``decode_batch``.
    """

    def __init__(
        self,
        qepg_graph: qepg.QEPGGraph,
        label_map: qepg.NoiseLabelMap | NoiseLabelMap,
        decoder: Decoder,
    ) -> None:
        if isinstance(label_map, qepg.NoiseLabelMap):
            labels = [label_map.get_type(i).name.lower() for i in range(len(label_map))]
        else:
            labels = [label_map.get_label(i) or "" for i in range(label_map.total)]
        if len(labels) != qepg_graph.get_total_noise() or "" in labels:
            raise ValueError(
                f"the circuit has {qepg_graph.get_total_noise()} fault sites, but there are labels "
                f"for {len(labels) - labels.count('')}"
            )
        if not hasattr(decoder, "decode_batch"):
            raise TypeError(
                f"{type(decoder).__name__} is not a decoder: it has no decode_batch method"
            )
        self._graph, self._labels = qepg_graph, labels
        self._detectors, observables = (
            qepg_graph.get_total_detector(),
            qepg_graph.get_total_observable(),
        )
        if observables == 0:
            raise ValueError("the circuit has no observable, so it has no logical errors")
        outputs = f"logical_observable L{observables - 1}\n" + (
            f"detector D{self._detectors - 1}" if self._detectors else ""
        )
        self._decoder = _Decoder(stim.DetectorErrorModel(outputs), decoder)

    def analyze(
        self,
        noise_probs: np.ndarray | None = None,
        num_shots: int = 1_000_000,
        corr_sources_a: np.ndarray | None = None,
        corr_sources_b: np.ndarray | None = None,
        corr_probs: np.ndarray | None = None,
        min_config_count: int = 5,
        seed: int | None = None,
    ) -> HotspotResult:
        """Sample shots and attribute the logical errors.

        Args:
            noise_probs: The probabilities of X, Y and Z at every fault site, shape ``(sites, 3)``.
                Without them, the noise in the text of the circuit is used, whatever it is.
            num_shots: Number of shots.
            corr_sources_a, corr_sources_b, corr_probs: In addition to ``noise_probs``, DEPOLARIZE2
                with probability ``corr_probs[i]`` on the sites ``corr_sources_a[i]`` and
                ``corr_sources_b[i]``.
            min_config_count: Combinations of categories that occur less often are not reported.
            seed: Makes the result reproducible.
        """
        faults = self._graph.faults(
            noise_probs=noise_probs,
            corr_sources_a=corr_sources_a,
            corr_sources_b=corr_sources_b,
            corr_probs=corr_probs,
        )
        if num_shots < 1:
            raise ValueError("num_shots must be at least 1")
        sites, categories = len(self._labels), sorted(set(self._labels))
        category = np.array([categories.index(label) for label in self._labels], np.int64)
        rng = np.random.default_rng(seed)
        in_site, in_category = np.zeros(sites, np.int64), np.zeros(len(categories), np.int64)
        together: Counter[tuple[bool, ...]] = Counter()
        alike = _alike(faults)
        chunk = max(
            1, min(100_000, CELLS // (self._detectors + self._decoder.num_observables + sites))
        )
        for first in range(0, num_shots, chunk):
            shots = min(chunk, num_shots - first)
            fired = self._failing_shots(*_draw(rng, alike, shots), faults, shots)
            by_category = np.zeros((len(fired), len(categories)), bool)
            for c in range(len(categories)):
                by_category[:, c] = fired[:, category == c].any(axis=1)
            in_site += fired.sum(axis=0)
            in_category += by_category.sum(axis=0)
            together.update(map(tuple, by_category.tolist()))

        failures = together.total()
        result = HotspotResult(num_shots, failures, failures / num_shots, [], [])
        result.low, result.high = binomial_interval(failures, num_shots)
        if failures == 0:
            return result
        for name, k, p in zip(
            categories, in_category.tolist(), _p_fired(faults, category, len(categories)).tolist()
        ):
            given, lift = k / failures, k / failures / p if p else np.nan
            report = CategoryReport(
                name,
                self._labels.count(name),
                p,
                given,
                float(np.minimum(1, lift * result.ler)),
                lift,
                failures,
                *binomial_interval(k, failures),
            )
            result.category_reports.append(report)
        result.category_reports.sort(key=lambda r: -np.nan_to_num(r.lift, nan=-1))
        place = self._graph.sites()
        for s, (k, p) in enumerate(
            zip(in_site.tolist(), _p_fired(faults, np.arange(sites), sites).tolist())
        ):
            given, lift = k / failures, k / failures / p if p else np.nan
            line, qubit = int(place["line"][s]), int(place["qubit"][s])
            result.site_reports.append(
                SiteReport(
                    s, line, qubit, self._labels[s], p, given, lift, *binomial_interval(k, failures)
                )
            )
        result.site_reports.sort(key=lambda r: -r.p_fired_given_error)
        for which, count in together.most_common():
            if count >= min_config_count:
                names = [c for c, yes in zip(categories, which) if yes]
                entry = {
                    "configuration": " + ".join(names) or "(no noise)",
                    "count": count,
                    "fraction": count / failures,
                    "categories": names,
                }
                result.config_reports.append(entry)
        return result

    def _failing_shots(
        self, shot: np.ndarray, fault: np.ndarray, faults: dict[str, np.ndarray], shots: int
    ) -> np.ndarray:
        """For fault[i] in shot[i]: bool[shots with a logical error, sites], where an error
        happened.
        """
        width = self._detectors + self._decoder.num_observables
        cells = np.zeros(shots * width, np.uint8)
        row, place = _entries(shot, fault, faults["start"])
        np.bitwise_xor.at(cells, row * width + faults["bits"][place], 1)
        outputs = cells.reshape(shots, width)
        det, obs = outputs[:, : self._detectors], outputs[:, self._detectors :]
        failed = np.flatnonzero(
            self._decoder.failures(
                np.packbits(det, axis=1, bitorder="little"),
                np.packbits(obs, axis=1, bitorder="little"),
            )
        )
        number = np.full(shots, -1)
        number[failed] = np.arange(len(failed))
        row, place = _entries(shot, fault, faults["site_start"])
        keep = number[row] >= 0
        fired = np.zeros((len(failed), len(self._labels)), bool)
        fired[number[row[keep]], faults["sites"][place[keep]]] = True
        return fired

    @staticmethod
    def print_report(result: HotspotResult, sites: int = 10) -> None:
        """Print the categories, the combinations of them, and the ``sites`` fault sites with the
        highest P(fired | error).
        """
        if not result.category_reports:
            print(
                f"No logical errors observed in {result.num_shots} shots: nothing to report, LER < "
                f"{result.high:.2g} (95 %)"
            )
            return
        line = "=" * 98
        print(
            f"\n{line}\n  Hotspot Analysis  ({result.num_logical_errors} logical errors, LER = "
            f"{result.ler:.6f}, {result.num_shots} shots)\n{line}"
        )
        print(
            f"  {'Category':<25s} {'Count':>5s}  {'P(fire)':>8s}  {'P(fire|err)':>11s}  "
            f"{'P(err|fire)':>11s}  {'Lift':>7s}  95 % for P(fire|err)"
        )
        print(f"  {'-' * 25} {'-' * 5}  {'-' * 8}  {'-' * 11}  {'-' * 11}  {'-' * 7}  {'-' * 20}")
        for r in result.category_reports:
            print(
                f"  {r.category:<25s} {r.count:>5d}  {r.p_fired:>8.4f}  "
                f"{r.p_fired_given_error:>11.4f}  {r.p_error_given_fired:>11.4f}  "
                f"{r.lift:>7.2f}  {r.low:.4f} ... {r.high:.4f}"
            )
        if result.config_reports:
            print(f"\n  {'Categories that fired together':<70s} {'Count':>8s}  {'Fraction':>8s}")
            print(f"  {'-' * 70} {'-' * 8}  {'-' * 8}")
            for c in result.config_reports:
                print(f"  {c['configuration']:<70s} {c['count']:>8d}  {c['fraction']:>8.1%}")
        if sites:
            print(
                f"\n  {'Site':>5s} {'Line':>5s} {'Qubit':>5s}  {'Category':<18s} {'P(fire)':>8s}  "
                f"{'P(fire|err)':>11s}  {'Lift':>9s}  95 % for P(fire|err)"
            )
            print(
                f"  {'-' * 5} {'-' * 5} {'-' * 5}  {'-' * 18} {'-' * 8}  {'-' * 11}  {'-' * 9}  "
                f"{'-' * 20}"
            )
            for s in result.site_reports[:sites]:
                print(
                    f"  {s.site:>5d} {s.line:>5d} {s.qubit:>5d}  {s.category:<18s} "
                    f"{s.p_fired:>8.4f}  {s.p_fired_given_error:>11.4f}  "
                    f"{s.lift:>9.2f}  {s.low:.4f} ... {s.high:.4f}"
                )
        print(line)


def _alike(faults: dict[str, np.ndarray]) -> list[tuple[tuple[float, ...], np.ndarray]]:
    """Groups the noise channels by the probabilities of their faults: these, and the first fault of
    every such channel.
    """
    border = [0, *(np.flatnonzero(np.diff(faults["channel"])) + 1).tolist(), len(faults["channel"])]
    probability, alike = faults["probability"].tolist(), defaultdict(list)
    for a, b in itertools.pairwise(border):
        alike[tuple(probability[a:b])].append(a)
    return [(p, np.array(first)) for p, first in alike.items()]


def _draw(
    rng: np.random.Generator, alike: list[tuple[tuple[float, ...], np.ndarray]], shots: int
) -> tuple[np.ndarray, np.ndarray]:
    """Which faults happen in which shots: arrays of shots and of faults.

    Of every channel, at most one per shot.
    """
    shot, fault = [], []
    for p, first in alike:
        cells = shots * len(first)  # one for every channel and shot
        count = rng.multinomial(cells, [*p, max(0.0, 1 - sum(p))])[:-1]
        cell = rng.choice(cells, count.sum(), replace=False)
        shot.append(cell % shots)
        fault.append(first[cell // shots] + np.repeat(np.arange(len(p)), count))
    return np.concatenate(shot), np.concatenate(fault)


def _entries(
    shot: np.ndarray, fault: np.ndarray, start: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """All places start[f] ... start[f + 1] - 1 of all given faults f, and the shot for each of
    them.
    """
    size = start[fault + 1] - start[fault]
    before = np.cumsum(size) - size
    return np.repeat(shot, size), np.arange(size.sum()) + np.repeat(start[fault] - before, size)


def _p_fired(faults: dict[str, np.ndarray], group: np.ndarray, groups: int) -> np.ndarray:
    """The probability that at least one error happens among the sites s with group[s] == g, for
    every group g.
    """
    fault = np.repeat(np.arange(len(faults["probability"])), np.diff(faults["site_start"]))
    # a fault with two errors in the same group counts once
    pairs = np.unique(fault * groups + group[faults["sites"]])
    fault, g = pairs // groups, pairs % groups
    pairs, place = np.unique(
        faults["channel"][fault].astype(np.int64) * groups + g, return_inverse=True
    )
    p = np.bincount(place, faults["probability"][fault], len(pairs))  # of a channel and a group
    with np.errstate(divide="ignore"):  # p = 1
        return 0 - np.expm1(np.bincount(pairs % groups, np.log1p(-np.minimum(p, 1)), groups))
