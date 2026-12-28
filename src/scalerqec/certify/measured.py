"""A proved interval compared with measurements of the same circuit, noise and decoder.

A theorem about a logical error rate can be right and still be about something else than what was
meant: the statement, the translation of the circuit or the decoder may be wrong. So
:meth:`Certificate.cross_check` measures the logical error rate with the methods of
:mod:`scalerqec.rare`, which know nothing about Lean, and asks for each result whether it can lie
between the proved ends. A result that cannot raises :class:`Contradiction`.

A measurement never enters a theorem. It can only show that something is wrong.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pymatching
import stim
from scipy.special import ndtri

from ..decoding import Decoder
from ..rare.cross_check import CHANCE, Report, _distance
from ..rare.cross_check import cross_check as compare
from ..rare.estimate import Estimate
from ..rare.experiment import Experiment
from .chain import find_strip
from .decoders import Predictor, compile_decoder, guarded
from .exact import read_table
from .floor import strip_detectors
from .lightest import PROPOSERS, Hypergraph
from .lightest import guarded as search_guarded
from .model import Unsupported, error_model, matching_graph, plain_model
from .symptoms import Answers

if TYPE_CHECKING:
    from .certificate import Certificate

_CONTRACT = (
    "matching_bound",
    "matching_rate",
    "weaker_bound",
    "drawn_limits",
    "fewest_bound",
    "fewest_interval",
    "fewest_classes",
    "fewest_ties",
)
"""The theorems about all decoders that keep the contract of the certificate."""


class Contradiction(RuntimeError):
    """Two theorems, or a theorem and a measurement, exclude each other. ``result`` is the
    :class:`CrossCheck`, or the message of :func:`scalerqec.certify.error_rate`.
    """

    def __init__(self, result: CrossCheck | str):
        super().__init__(result if isinstance(result, str) else f"{result.verdict}\n{result}")
        self.result = result


@dataclass(frozen=True)
class End:
    """One end of the proved interval."""

    value: Fraction
    theorem: str
    who: str
    """The decoders that the theorem is about."""
    needs: str = ""
    """What must be true of the measured decoder: ``contract``, ``sampled`` or nothing."""


@dataclass(frozen=True)
class Measured:
    """One measurement against the proved ends."""

    method: str
    ler: float
    low: float
    high: float
    """The ends of the 95 % interval."""
    inside: bool
    """Whether the 95 % interval and the proved interval have a point in common."""
    z: float
    """How far the result lies above the upper end (positive) or below the lower end (negative), in
    standard errors. Zero if it lies between them.
    """


@dataclass(frozen=True)
class CrossCheck:
    """What :meth:`Certificate.cross_check` has found.

    ``print`` shows what is proved, what was measured and what is assumed. ``summary()`` has the
    same as plain data.
    """

    decoder: str
    lower: End | None
    upper: End | None
    rows: list[Measured]
    report: Report
    """The comparison of the methods with each other, see :func:`scalerqec.rare.cross_check`."""
    axioms: list[str]
    confidence: str | None
    """If the ends are limits from draws or samples: the probability that they hold."""
    tests: list[str]
    assumptions: list[str]
    circuit: str
    """The file with the circuit."""

    @property
    def limit(self) -> float:
        """The size of ``z`` that chance exceeds in one per cent of such checks at most, if all
        methods and theorems are right.
        """
        return float(ndtri(1 - CHANCE / 2 / max(1, len(self.rows))))

    @property
    def outside(self) -> list[Measured]:
        """The results that chance does not explain."""
        return [r for r in self.rows if abs(r.z) > self.limit]

    @property
    def consistent(self) -> bool:
        """Whether every result can lie between the proved ends, and the methods agree."""
        return not self.outside and not self.report.disagreements

    @property
    def verdict(self) -> str:
        """The result in words."""
        if self.outside:
            found = "; ".join(
                f"{r.method} is {'above the upper' if r.z > 0 else 'below the lower'} end "
                f"(z = {r.z:+.1f})"
                for r in self.outside
            )
            broken = {self.upper if r.z > 0 else self.lower for r in self.outside}
            what = ["the statement of the theorem", "the translation of the circuit", "the sampler"]
            if any(end and end.needs == "contract" for end in broken):
                what.append("the decoder, which may break the contract (try guard=True)")
            return (
                f"CONTRADICTION: {found}. Chance exceeds |z| = {self.limit:.1f} in only "
                f"{100 * CHANCE:g} % of such checks. One of these is wrong: {', '.join(what)}"
            )
        if self.report.disagreements:
            return f"CONTRADICTION between the methods of sampling. {self.report.verdict}"
        apart = [r.method for r in self.rows if not r.inside]
        text = (
            f"consistent: {len(self.rows) - len(apart)} of {len(self.rows)} results have a 95 % "
            "interval that meets the proved one"
        )
        if apart:
            text += f"; {', '.join(apart)} misses it by no more than chance explains"
        return text + self._sharpness()

    def _sharpness(self) -> str:
        """How wrong the measured rate could be without being noticed."""
        best = min(self.rows, key=lambda r: r.high / r.low if r.low > 0 else np.inf)
        if best.low <= 0:
            return ". No result has a lower limit above zero, so this means little"
        ways = []
        if self.upper:
            ways.append(f"{float(self.upper.value) / best.low:.3g} times higher")
        if self.lower and self.lower.value:
            ways.append(f"{best.high / float(self.lower.value):.3g} times lower")
        return f". An error is noticed for certain only if it makes the rate {' or '.join(ways)}"

    def __str__(self) -> str:
        sure = f", with the confidence {self.confidence}" if self.confidence else ""
        lines = [f"PROVED in Lean{sure}, with the axioms {', '.join(self.axioms)}:"]
        for end, words in ((self.lower, "at least"), (self.upper, "at most")):
            if end:
                lines.append(
                    f"  {words:8s} {float(end.value):<11.6g}   {end.who} (theorem {end.theorem})"
                )
        lines.append(f"TESTED with {self.decoder} on {self.circuit}:")
        lines.append(f"  {'method':12s} {'LER':>10s}   {'95 % interval':22s}   against the theorem")
        for r in self.rows:
            word = "consistent"
            if not r.inside:
                word = f"{'above' if r.z > 0 else 'below'} it, z = {r.z:+.1f}"
                word += ", NOT by chance" if abs(r.z) > self.limit else ", chance can do that"
            lines.append(f"  {r.method:12s} {r.ler:10.3e}   [{r.low:.3e}, {r.high:.3e}]   {word}")
        lines += [f"  no result from {name}: {why}" for name, why in self.report.skipped.items()]
        lines += [f"  {t}" for t in self.tests]
        lines += ["ASSUMED, neither proved nor tested here:", *(f"  {a}" for a in self.assumptions)]
        return "\n".join([*lines, f"VERDICT: {self.verdict}"])

    def summary(self) -> dict[str, Any]:
        """The same as plain data, for JSON. The proved ends are exact fractions as text."""

        def end(e: End | None) -> dict[str, str] | None:
            if e is None:
                return None
            return {"value": str(e.value), "theorem": e.theorem, "decoders": e.who}

        return {
            "consistent": self.consistent,
            "verdict": self.verdict,
            "proved": {
                "lower": end(self.lower),
                "upper": end(self.upper),
                "axioms": self.axioms,
                "confidence": self.confidence,
            },
            "tested": {
                "decoder": self.decoder,
                "circuit": self.circuit,
                "methods": [
                    {k: v if isinstance(v, str | bool) else float(v) for k, v in vars(r).items()}
                    for r in self.rows
                ],
                "skipped": dict(self.report.skipped),
                "others": self.tests,
            },
            "assumed": self.assumptions,
        }


class _Rows:
    """A function from detection events to flips of the observables, as a decoder object."""

    def __init__(self, predict: Predictor, name: str):
        self.predict, self.name = predict, name

    def decode_batch(self, shots: np.ndarray) -> np.ndarray:
        """The flips of the observables, a row for each row of detection events."""
        return self.predict(np.asarray(shots, dtype=np.uint8))


def _look(folder: Path) -> list[int]:
    """The detectors that the decoder sees in the exact route."""
    row = (folder / "layout.txt").read_text(encoding="utf8").splitlines()[1]
    return [int(d, 16) for d in row.split()]


def _listed(folder: Path) -> _Rows:
    """The decoder of the theorem ``decoder_rate``: its answers are in ``decoder.table``."""
    look = _look(folder)
    answers = read_table((folder / "decoder.table").read_text(encoding="utf8"), len(look))
    place = 1 << np.arange(len(look))
    return _Rows(lambda x: answers[x[:, look].astype(int) @ place], "decoder.table")


def _family(certificate: Certificate) -> str:
    """The route with the contract that the certificate is about."""
    if certificate.route in ("strata", "drawn"):
        path = certificate.directory / "summary.json"
        route = str(json.loads(path.read_text(encoding="utf8"))["route"])
        return "chain" if route == "fewest" else route
    return "chain" if certificate.route in ("weaker", "fewest") else certificate.route


def _decoder(certificate: Certificate, decoder: Any, guard: bool | None) -> tuple[Decoder, str]:
    """The decoder to measure, made for the noise for which that of the certificate was made, and
    its name.
    """
    folder, family = certificate.directory, _family(certificate)
    file = "weights.stim" if (folder / "weights.stim").exists() else "circuit.stim"
    weights = stim.Circuit.from_file(str(folder / file))
    model = error_model(weights)[0]
    if decoder is None and family == "exact":
        own = _listed(folder)
        return Decoder(model, own), f"the decoder in {own.name}"
    if decoder is None and family not in ("chain", "cluster"):
        raise ValueError(f"a certificate of the route {family!r} names no decoder: pass decoder=")
    guard = family == "cluster" if guard is None else guard
    if decoder is None:
        decoder = "pymatching" if family == "chain" else "bposd"
    name = decoder if isinstance(decoder, str) else getattr(decoder, "__name__", "your decoder")
    if not guard:
        if decoder == "pymatching":
            # on the graph of the theorems, without another split
            matching = pymatching.Matching.from_detector_error_model(model)
            matching.ensure_num_fault_ids(model.num_observables)
            return Decoder(model, matching), "PyMatching"
        if isinstance(decoder, str) and decoder not in ("correlated", "bposd"):
            return Decoder(model, _Rows(compile_decoder(decoder, model), name)), name
        return Decoder(model, decoder), name
    if family == "cluster":
        graph = Hypergraph.from_model(plain_model(weights))
        if isinstance(decoder, str) and decoder in PROPOSERS:
            predict: Predictor = search_guarded(decoder, graph)
        else:
            predict = Answers(graph).guard(compile_decoder(decoder, model))
    else:
        strip = find_strip(matching_graph(model))
        predict = guarded(compile_decoder(decoder, model), strip, certificate.tolerance)
    return Decoder(model, _Rows(predict, name)), f"{name} with the guard"


def _ends(certificate: Certificate, listed: bool, seen: set[int]) -> tuple[End | None, End | None]:
    """The best proved ends for a decoder that sees the detectors ``seen``. ``listed`` means that
    its answers are those in ``decoder.table``.
    """
    lower, upper = [], []
    for c in certificate.claims:
        needs = ""
        if c.theorem in ("floor_strip_bound", "walks_strip_bound"):
            circuit = stim.Circuit.from_file(str(certificate.directory / certificate.circuit))
            if not seen <= set(strip_detectors(circuit)):
                continue
        elif c.theorem == "any_decoder":
            if not listed and not seen <= set(_look(certificate.directory)):
                continue
        elif c.theorem == "decoder_rate":
            if not listed:
                continue
        elif c.theorem in _CONTRACT:
            if listed:  # these answers have a theorem of their own, and may break the contract
                continue
            needs = "contract"
        elif c.theorem not in ("floor_bound", "walks_every_bound", "every_decoder"):
            continue
        if c.lower is not None:
            lower.append(End(c.lower, c.theorem, c.text, needs))
        if c.upper is not None:
            upper.append(End(c.upper, c.theorem, c.text, needs))
    if certificate.route in ("strata", "sampled") and certificate.limit is not None:
        who = "The decoder that was sampled, as the theorem says"
        upper.append(End(certificate.limit, certificate.claims[0].theorem, who, "sampled"))
    if not lower and not upper:
        raise Unsupported("the certificate has no theorem with a number about this decoder")
    return (
        max(lower, key=lambda e: e.value, default=None),
        min(upper, key=lambda e: e.value, default=None),
    )


def _against(e: Estimate, lower: End | None, upper: End | None) -> Measured:
    """Compare one result with the proved ends."""
    low = float(lower.value) if lower else 0.0
    high = float(upper.value) if upper else 1.0
    end = min(max(e.ler, low), high)
    z = 0.0 if end == e.ler else _distance(e, Estimate(end, end, end, "proved", 0.0))
    meet = z == 0 or (e.low <= high and e.high >= low)
    return Measured(e.method, float(e.ler), float(e.low), float(e.high), meet, z)


def cross_check(
    certificate: Certificate,
    decoder: Any = None,
    *,
    guard: bool | None = None,
    methods: Iterable[str] | None = None,
    seconds: float = 60,
    seed: int = 0,
    workers: int = 1,
) -> CrossCheck:
    """See :meth:`Certificate.cross_check`."""
    built, name = _decoder(certificate, decoder, guard)
    circuit = stim.Circuit.from_file(str(certificate.directory / certificate.circuit))
    listed = decoder is None and certificate.route == "exact"
    lower, upper = _ends(certificate, listed, set(np.flatnonzero(built.sees).tolist()))
    with Experiment(circuit, built, workers=workers) as experiment:
        report = compare(experiment, methods, seconds, seed)
    if not report.estimates:
        why = "; ".join(f"{k}: {v}" for k, v in report.skipped.items())
        raise ValueError(f"no method gave a result, so nothing was compared ({why})")
    rows = [_against(e, lower, upper) for e in report.estimates.values()]

    tests = []
    if certificate.conformance and decoder is None:
        tests.append(f"when the certificate was made, the decoder {certificate.conformance}")
    assumptions = [
        "The operations of Lean's circuits (LerProof/Circuit.lean) act like the quantum gates and "
        "faults of Stim.",
        "Lean's kernel is right.",
        "The methods of sampling share one table of faults and one decoder. An error there is seen "
        "only if it moves the rate out of the proved interval.",
    ]
    ends = [w for w, end in (("lower", lower), ("upper", upper)) if end and end.needs == "contract"]
    if ends:
        assumptions.insert(
            0,
            f"{name} keeps the contract of the {' and the '.join(ends)} end for every syndrome, not "
            "only when tested.",
        )
    result = CrossCheck(
        name,
        lower,
        upper,
        rows,
        report,
        list(certificate.axioms),
        certificate.confidence,
        tests,
        assumptions,
        certificate.circuit,
    )
    if not result.consistent:
        raise Contradiction(result)
    return result
