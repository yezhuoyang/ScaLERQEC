"""Theorems about logical error rates that Lean has checked, and what else is known about them."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from decimal import ROUND_CEILING, ROUND_FLOOR, Context, Decimal
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

import stim

from . import lean
from .decoders import Conformance
from .estimates import Estimate
from .model import Edge, Program, Unsupported, circuit_text, read_circuit

if TYPE_CHECKING:
    from .measured import CrossCheck

HEADER = "set_option Elab.async false\nset_option maxRecDepth 100000\n"
"""Lean's kernel needs this for large certificates: one theorem after the other, and long lists."""

NO_LIMIT = "set_option maxHeartbeats 0\n"
"""Reading a large circuit, or writing its statement, takes longer than Lean allows a command by
default.
"""

ALONG_CHAINS = ("chain", "fewest")
"""The routes that bound the failures of matching by the prices of chains."""

STRIP_TEXT = "Every decoder that reads only the detectors of the strip"
"""The claim ``floor_strip_bound``: the strip is the part of PyMatching's graph that the observable
crosses.
"""

FLOORS = {
    "lower": ("floor_bound", "Every decoder"),
    "lower_strip": ("floor_strip_bound", STRIP_TEXT),
    "walks": ("walks_every_bound", "Every decoder"),
    "walks_strip": ("walks_strip_bound", STRIP_TEXT),
}
"""The lower ends that :meth:`Certificate.floor` proves: their names in ``Floorsummary.json``, their
theorems, and the decoders that they are about.
"""


WHAT = {
    "circuit": "the circuit is that of {circuit}, as Stim reads it",
    "matching graph": "the graph is PyMatching's for {weights}",
    "visible matching graph": "the graph is PyMatching's for the detectors that the decoder sees",
    "symptoms": "the graph has the symptoms of the faults in circuit.stim",
    "earlier graph": "the graph is that of the proof in Proof.lean",
}
"""What :func:`finish` compares a theorem with."""

ABOUT = """/-!
These theorems are about {things} in the Lean files.  Lean does not know where these definitions come from, so it
is not proved that they are the ones you mean.  `certify` has compared them, as they are stored for the kernel, with what it was
given:

{lines}

The numbers are SHA-256.  Lean prints them when it runs the command `show_statement` in the files of this proof, and
`python -m scalerqec.certify fingerprint circuit.stim` computes them for a circuit of yours.  If they are not the same, the
theorems are about something else.
-/
"""


class ContractBroken(RuntimeError):
    """The decoder does not keep the contract that the bound is about."""

    def __init__(self, near: Conformance, ordinary: Conformance):
        which, result = (
            ("syndromes from the error model", ordinary)
            if near.kept
            else ("syndromes near a failure", near)
        )
        super().__init__(
            f"the decoder {str(result).replace('syndromes', which)}, so the bound would not be about this decoder; "
            "try guard=True"
        )
        self.result = result


def _digits(x: Fraction, rounding: str) -> str:
    """Six digits, rounded so that a bound stays true."""
    return f"{float(Context(6, rounding).divide(Decimal(x.numerator), Decimal(x.denominator))):.6g}"


def _rounded_up(x: Fraction) -> tuple[int, int]:
    """``x`` as a number with six digits over a power of ten, rounded up."""
    d = Context(6, ROUND_CEILING).divide(Decimal(x.numerator), Decimal(x.denominator))
    places = max(0, -int(d.as_tuple().exponent))
    return int(d.scaleb(places)), 10**places


@dataclass
class Claim:
    """One theorem in ``Claim.lean``."""

    theorem: str
    text: str
    lower: Fraction | None = None
    upper: Fraction | None = None
    power: int = 0
    """If this is not zero, the upper bound is ``r**power * upper`` for noise that is weaker by the
    factor ``r``.
    """

    def __str__(self) -> str:
        ends = [f"at least {_digits(self.lower, ROUND_FLOOR)}"] if self.lower is not None else []
        factor = f"r^{self.power} * " if self.power else ""
        ends += (
            [f"at most {factor}{_digits(self.upper, ROUND_CEILING)}"]
            if self.upper is not None
            else []
        )
        return self.text + (": " if ends else "") + " and ".join(ends)


def _floors(found: dict[str, Any]) -> list[Claim]:
    """The claims about lower ends, from what is in ``Floorsummary.json``."""
    return [
        Claim(theorem, text, Fraction(found[key]))
        for key, (theorem, text) in FLOORS.items()
        if found.get(key) is not None
    ]


@dataclass
class Certificate:
    """What was proved, what was only tested, and where the files are."""

    route: str
    claims: list[Claim]
    directory: Path
    circuit: str = field(default="circuit.stim", kw_only=True)
    """The file in the directory with the circuit that the claims are about."""
    conformance: Conformance | None = None
    """Whether the decoder kept the contract: on all syndromes in the exact route, near a failure in
    the chain route.
    """
    estimate: Estimate | None = None
    axioms: list[str] = field(default_factory=list)
    running_time: int | None = None
    faults: int | None = None
    """How many faults a failure needs, at least. Proved in the chain and the cluster route."""
    distance: int | None = None
    """Every logical operator has at least so many symptoms. Proved in the cluster route."""
    limit: Fraction | None = None
    """In the sampled route, for samples of runs with many faults, and from :meth:`drawn`: a larger
    logical error rate would make so few failures unlikely. From :meth:`drawn`, this and
    ``lower_limit`` are limits for every decoder within the contract, in the chain route and in the
    cluster route.
    """
    lower_limit: Fraction | None = None
    """From :meth:`drawn`: a smaller logical error rate would make so many failures unlikely."""
    decoder_limits: dict[str, tuple[Fraction, Fraction | None]] = field(default_factory=dict)
    """From :meth:`drawn`: the lower and the upper limit for single decoders, by name.
    ``Graph.least`` is the decoder of the Lean library. There is no upper limit for a decoder that
    need not keep the contract.
    """
    confidence: str | None = None
    second_kernel: str | None = None
    notes: list[str] = field(default_factory=list)
    seconds: dict[str, float] = field(default_factory=dict)
    size: dict[str, int] = field(default_factory=dict)
    """How many operations and detectors the proof is about, and how many values of the slack it
    distinguishes.
    """
    tolerance: int = 0
    fingerprints: dict[str, str] = field(default_factory=dict)
    """The SHA-256 of the circuit and of the graph in the theorems, by the names in :data:`WHAT`. They
    were compared with the given ones, which Lean cannot do.
    """

    @property
    def things(self) -> str:
        """What the theorems are about."""
        return "the circuit and the graph" if len(self.fingerprints) > 1 else "the circuit"

    @property
    def compared(self) -> list[str]:
        """What was compared, one line for each fingerprint."""
        weights = "weights.stim" if (self.directory / "weights.stim").exists() else "circuit.stim"
        return [
            f"{WHAT[k].format(circuit=self.circuit, weights=weights)}: {mark}"
            for k, mark in self.fingerprints.items()
        ]

    @property
    def bound(self) -> Fraction:
        """The upper bound of the first claim. In the exact route it is a theorem about the decoder
        itself. In the chain and the cluster route it is one about every decoder within the
        contract; whether the given decoder is one of them is only tested. The sampled route and
        :meth:`drawn` have no such bound, only a ``limit`` with a ``confidence``.
        """
        upper = self.claims[0].upper
        if upper is None or self.route == "drawn":
            raise Unsupported("samples prove no upper bound: see limit and confidence")
        return upper

    def __str__(self) -> str:
        lines = ["Proved in Lean, with the axioms " + ", ".join(self.axioms) + ":"]
        lines += [f"  {c}" for c in self.claims]
        if self.running_time is not None:
            lines.append(
                f"  running time: {self.running_time} RV32I instructions for every syndrome"
            )
        if self.fingerprints:
            lines.append(
                f"The theorems are about {self.things} in the Lean files. Compared, not proved, with SHA-256:"
            )
            lines += [f"  {x}" for x in self.compared]
        if self.estimate:
            lines.append("Tested, not proved:")
            near, ordinary = self.estimate.near, self.estimate.ordinary
            lines.append(f"  near a failure, the decoder {near}")
            lines.append(f"  for ordinary noise, the decoder {ordinary}")
            ratio = float(self.bound) / self.estimate.value if self.estimate.value else 0
            times = f"; the proved bound is {ratio:.2f} times as large" if ratio else ""
            lines.append(f"  logical error rate {self.estimate}{times}")
        elif self.conformance:
            lines.append(
                "Computed, not proved:" if self.route == "exact" else "Tested, not proved:"
            )
            lines.append(f"  the decoder {self.conformance}")
        lines += [f"Note: {n}" for n in self.notes]
        lines.append(f"Files: {self.directory}")
        return "\n".join(lines)

    def summary(self) -> dict:
        """The same as plain data."""
        out: dict[str, Any] = {
            "route": self.route,
            "claims": [
                {
                    "theorem": c.theorem,
                    "text": c.text,
                    "lower": None if c.lower is None else str(c.lower),
                    "upper": None if c.upper is None else str(c.upper),
                    "power": c.power,
                }
                for c in self.claims
            ],
            "axioms": self.axioms,
            "running_time": self.running_time,
            "faults": self.faults,
            "distance": self.distance,
            "limit": None if self.limit is None else str(self.limit),
            "lower_limit": None if self.lower_limit is None else str(self.lower_limit),
            "decoder_limits": {
                name: [None if x is None else str(x) for x in limits]
                for name, limits in self.decoder_limits.items()
            },
            "confidence": self.confidence,
            "tolerance": self.tolerance,
            "second_kernel": self.second_kernel,
            "notes": self.notes,
            "circuit": self.circuit,
            "fingerprints": self.fingerprints,
            "size": self.size,
            "seconds": {k: round(v, 1) for k, v in self.seconds.items()},
        }
        if self.conformance:
            out["conformance"] = vars(self.conformance)
        if self.estimate:
            e = self.estimate
            out["estimate"] = {
                k: getattr(e, k)
                for k in ("value", "error", "low", "high", "shots", "failures", "direct")
            }
            out["ordinary"] = vars(e.ordinary)
        return out

    @classmethod
    def load(cls, directory: str | Path) -> Certificate:
        """The certificate that :func:`certify` has written to a directory, without the samples."""
        folder = Path(directory)
        data = json.loads((folder / "summary.json").read_text(encoding="utf8"))

        def number(text: str | None) -> Fraction | None:
            return None if text is None else Fraction(text)

        claims = [
            Claim(
                c["theorem"],
                c["text"],
                number(c["lower"]),
                number(c["upper"]),
                c["power"],
            )
            for c in data["claims"]
        ]
        same = (
            "axioms",
            "running_time",
            "faults",
            "distance",
            "confidence",
            "second_kernel",
            "notes",
            "seconds",
            "size",
            "tolerance",
        )
        if (folder / "Floorsummary.json").exists():
            floors = json.loads((folder / "Floorsummary.json").read_text(encoding="utf8"))
            claims += _floors(floors)
        limit, lower = number(data.get("limit")), number(data.get("lower_limit"))
        return cls(
            data["route"],
            claims,
            folder,
            limit=limit,
            lower_limit=lower,
            circuit=data.get("circuit", "circuit.stim"),
            fingerprints=data.get("fingerprints", {}),
            **{k: data[k] for k in same},
        )

    def floor(
        self,
        circuit: stim.Circuit | None = None,
        *,
        memory: int = 6000,
        strip: bool = True,
        walks: bool = False,
        workers: int = 1,
    ) -> Fraction:
        """Prove a lower bound on the logical error rate that holds for every decoder, and add it to
        the claims.

        The bound is the probability that more than half of a logical operator occurs and nothing
        else near it: either added up over lines of faults that share no operation, or for all
        shortest operators in the faults of one round at once, or added up over the rounds, or from
        windows of runs and gaps (:mod:`scalerqec.certify.runs`), whichever is largest, see
        :mod:`scalerqec.certify.floor`. Lean checks it against the circuit alone: neither the
        decoder nor its graph is used. The files are written to the same directory.

        With ``strip``, a second bound is proved and added as the claim ``floor_strip_bound``: it
        holds for every decoder that reads only the detectors in the part of PyMatching's graph that
        the observable crosses, as a matching decoder does. It is usually the larger of the two, and
        it is the lower end that belongs to the upper bounds of a matching decoder: see
        :meth:`interval`. The theorem is about the same circuit; that the decoder reads no other
        detector is its hypothesis. It is left out, with a note, if the circuit has no such graph.

        With ``walks``, both bounds are also proved in the way of :mod:`scalerqec.certify.walks`, as
        the claims ``walks_every_bound`` and ``walks_strip_bound``. They are several times larger,
        but only for memory experiments of rotated surface codes, and Lean needs about two minutes
        for both at distance 3 and a quarter of an hour at distance 5. If the work is interrupted,
        a second call uses the files that Lean has accepted.

        Args:
            circuit: By default the certified circuit, ``circuit.stim`` in the directory.
            memory: The limit for each Lean process, in megabytes.
            strip: Also prove the bound for the decoders that read only the detectors of the strip.
            walks: Also prove the larger bounds from walks, if the circuit is a surface code.
            workers: How many Lean processes check the bounds from walks at the same time.

        Returns:
            The largest bound for every decoder.
        """
        from . import floor  # which needs this module's neighbours only
        from .walks import best_walks, prove_walks

        circuit = circuit or stim.Circuit.from_file(str(self.directory / "circuit.stim"))
        start = time.time()
        lower = floor.prove(self.directory, circuit, memory=memory)
        self.seconds["floor"] = time.time() - start
        data: dict[str, Any] = {"lower": str(lower), "seconds": round(self.seconds["floor"], 1)}
        if strip:
            start = time.time()
            try:
                keep = floor.strip_detectors(circuit)
            except Unsupported as e:
                self.notes.append(f"no floor for the decoders that read only the strip: {e}")
            else:
                narrow = floor.prove(self.directory, circuit, memory=memory, keep=keep)
                self.seconds["floor strip"] = time.time() - start
                data |= {
                    "lower_strip": str(narrow),
                    "strip": keep,
                    "seconds_strip": round(self.seconds["floor strip"], 1),
                }
        if walks:
            start = time.time()
            try:
                for every in (True, False) if strip else (True,):
                    name = "walks" if every else "walks_strip"
                    found = best_walks(circuit, every=every)
                    folder = self.directory / name
                    bound = prove_walks(folder, circuit, found, memory=memory, workers=workers)
                    data[name] = str(bound)
            except Unsupported as e:
                self.notes.append(f"no lower end from walks: {e}")
            self.seconds["walks"] = time.time() - start
        names = {theorem for theorem, _ in FLOORS.values()}
        self.claims = [c for c in self.claims if c.theorem not in names] + _floors(data)
        write(self.directory, "Floorsummary.json", json.dumps(data) + "\n")
        return max(Fraction(data[name]) for name in ("lower", "walks") if name in data)

    def interval(self, strip: bool = False) -> tuple[Fraction, Fraction]:
        """The proved pair ``[L, U]``.

        ``U`` is :attr:`bound`: at least the logical error rate of every decoder within the contract
        of this certificate. ``L`` is at most the logical error rate of every decoder: it is the
        largest claim about every decoder that :meth:`floor` adds, and zero before that.

        With ``strip``, ``L`` is the largest one of all claims that :meth:`floor` adds: it is at
        most the logical error rate of every decoder that reads only the detectors of the strip.
        The pair then encloses the logical error rate of the decoders that are within the contract
        and read only these detectors.
        """
        names = {theorem for theorem, text in FLOORS.values() if strip or text != STRIP_TEXT}
        lower = max(
            (c.lower for c in self.claims if c.theorem in names and c.lower is not None),
            default=Fraction(0),
        )
        return lower, self.bound

    def weaker(self, circuit: stim.Circuit, *, second_kernel: bool = False) -> Certificate:
        """Carry the bound over to a circuit with weaker noise. This needs no new certificate,
        because the proof is used again.

        ``circuit`` must have the operations of the certified circuit, and no fault may be more
        likely than there. The faults need not become weaker by the same factor: this can be a
        device whose gates all have error rates of their own. The decoder keeps its weights. The
        files are written to the same directory.

        Raises:
            Unsupported: if the circuits have other differences, or if this certificate does not
                come from the chain route.
        """
        if not self.faults or self.route not in ALONG_CHAINS:
            raise Unsupported("bounds for weaker noise need a certificate from the chain route")
        program = read_circuit(circuit)
        folder, k = self.directory, 1
        while (folder / f"Weaker{k}.stim").exists():
            k += 1
        name = f"Weaker{k}"
        write(folder, f"{name}.stim", circuit_text(circuit))
        commands = f'circuit_weaker weaker "{name}.stim" run "circuit.stim"\nshow_statement weaker "{name}statement.txt"\n'
        imports = "import Proof\nimport LerProof.LoadWeaker\nimport LerProof.Show\n"
        write(folder, f"{name}Proof.lean", imports + HEADER + NO_LIMIT + commands)
        try:
            result = lean.compile_file(folder, f"{name}Proof")
        except lean.LeanError as e:
            why = re.search(r"(the circuits (?:differ|have different)|a fault is)[^\n]*", str(e))
            if why is None:
                raise
            raise Unsupported(why.group(0).replace("in run", "in the certified circuit")) from e
        a, b = next(
            m.groups()
            for x in result.messages
            if (m := re.match(r"no fault is more than (\d+)/(\d+)", x))
        )
        top, ten = _rounded_up(Fraction(int(a), int(b)) ** self.faults * self.bound)
        words, spec = contract_text(
            self.tolerance, (folder / "weights.stim").exists(), "circuit.stim"
        )
        text = (
            f"/-- {words}.  No fault is more than {a}/{b} times as likely as in circuit.stim. -/\n"
            f"theorem weaker_bound {{D : Nat → Nat}} (h : {spec}) : weaker.circuit.ler D ≤ ({top} : Rat) / {ten} :=\n"
            "  Rat.le_trans (run.weaker (by decide +kernel) (by decide +kernel) weaker.below h) (by decide +kernel)\n"
        )
        claim = Claim(
            "weaker_bound", f"{words}, on the circuit {name}.stim", None, Fraction(top, ten)
        )
        out = Certificate("weaker", [claim], folder, faults=self.faults, tolerance=self.tolerance)
        out.circuit = f"{name}.stim"
        out.notes.append(
            f"no fault is more than {float(Fraction(int(a), int(b))):.4g} times as likely as in circuit.stim"
        )
        out.seconds["proof"] = result.seconds
        finish(folder, out, text, program, None, None, second_kernel, name)
        write(folder, f"{name}summary.json", json.dumps(out.summary(), indent=1) + "\n")
        return out

    def stratified(
        self,
        circuit: stim.Circuit | None = None,
        decoder: Any = None,
        *,
        shots: int = 100_000,
        confidence: float | str = "0.999",
        seed: int | None = None,
        guard: bool | None = None,
        tested: int = 1000,
        visible: bool = True,
        second_kernel: bool = False,
        tell: Callable[[str], None] = lean.say,
    ) -> Certificate:
        """Combine this proof with a sample of runs that have many faults, for a limit close to the
        logical error rate.

        The proof says that a decoder within the contract corrects all combinations of few faults,
        and this does not depend on how likely they are. So the decoder only runs on patterns with
        more faults, where it fails often, see :mod:`scalerqec.certify.strata`. The result has a
        ``limit`` with a ``confidence`` instead of a proved bound: the theorem says that the logical
        error rate is at most ``limit``, or that something has happened in the samples that had at
        most the probability ``1 - confidence``. The files are written to the same directory.

        Args:
            circuit: The operations of the certified circuit with any other noise, weaker or
                stronger, as long as it has no fault that is impossible there. By default the
                certified circuit itself.
            decoder: As for :func:`certify`. It is made for the circuit for which the decoder of the
                certificate was made, and it must keep the same contract. By default PyMatching, and
                BP+OSD for certificates of the cluster route.
            shots: How often the decoder runs.
            confidence: The probability that the limit is not too low.
            seed: For the random patterns.
            guard: Replace answers outside the contract. By default only for certificates of the
                cluster route.
            tested: Test the contract on so many syndromes for which the decoder was wrong, and on
                as many others.
            visible: Leave out the faults that flip no detector and no observable before anything is
                drawn. On average, this lowers the limit, most of all if the decoder hardly ever
                fails. The limit still is about the whole circuit.
            second_kernel: Also check the proof with an independent kernel.
            tell: Gets short messages about the progress.

        Raises:
            Unsupported: if the circuits have other differences, or if this certificate does not
                come from the chain or the cluster route.
            ContractBroken: if the decoder left the contract on a sampled syndrome.
        """
        from .strata import stratified  # which needs this module

        options: dict[str, Any] = dict(
            shots=shots, confidence=confidence, seed=seed, guard=guard, tested=tested
        )
        return stratified(
            self,
            circuit,
            decoder,
            **options,
            visible=visible,
            second_kernel=second_kernel,
            tell=tell,
        )

    def cross_check(
        self,
        decoder: Any = None,
        *,
        guard: bool | None = None,
        methods: Iterable[str] | None = None,
        seconds: float = 60,
        seed: int = 0,
        workers: int = 1,
    ) -> CrossCheck:
        """Measure the logical error rate with the methods of :mod:`scalerqec.rare`, and compare
        each result with the proved ends.

        The circuit is the one in the directory of the certificate, and the decoder has the weights
        of the certificate. The methods share no code with the proof: they simulate the circuit and
        run the decoder. So this finds a theorem that is about something else than what was meant.
        It proves nothing, and it cannot see an error that leaves the rate between the ends.

        Args:
            decoder: What to measure, as for :func:`certify`. By default the decoder that the
                theorem is about: the listed answers in the exact route, PyMatching in the chain
                route, and BP+OSD with the guard in the cluster route. For another decoder only the
                lower end is a theorem without a further condition; the upper end is one about
                decoders that keep the contract.
            guard: Replace answers outside the contract. By default only in the cluster route.
            methods: Names of methods, as for :func:`scalerqec.rare.cross_check`. By default all
                that can say something about this circuit.
            seconds: The time for all methods together.
            seed: For the random numbers.
            workers: How many processes.

        Returns:
            A :class:`~scalerqec.certify.measured.CrossCheck`. ``print`` shows what is proved,
            tested and assumed, and ``summary()`` gives plain data.

        Raises:
            Contradiction: if a result is outside the proved interval by more than chance explains
                in one per cent of such checks, or if the methods contradict each other. The
                exception has the comparison as ``result``.
            ValueError: if no method gives a result.
        """
        from .measured import cross_check  # which needs this module

        return cross_check(
            self,
            decoder,
            guard=guard,
            methods=methods,
            seconds=seconds,
            seed=seed,
            workers=workers,
        )

    def drawn(
        self,
        draws: int = 10_000,
        confidence: float | str = "0.999",
        seed: int | None = None,
        *,
        circuit: stim.Circuit | None = None,
        second_kernel: bool = False,
        decoder: Any = None,
        specification: str | None = "least",
        **options: Any,
    ) -> Certificate:
        """Find limits for the logical error rate from both sides, for all decoders within the
        contract at once.

        The certificate is used to draw patterns of faults among which failures are not rare, see
        :mod:`scalerqec.certify.drawn`. So the limits are close, however small the rate is: 10,000
        draws bring them within about 2.4 % of it if the bound of the certificate is 1.5 times too
        large, and within about 10 % if it is 10 times too large. No decoder is needed. The files
        are written to the same directory. The draws need all chains, so a certificate of the route
        ``"fewest"`` first gets one of the route ``"chain"`` in the folder ``chain``, and the files
        are written there.

        **One decoder.** The limits for all decoders within the contract can be far apart: if the
        least size of a logical operator is even, most failures are ties, on which some of these
        decoders fail and others do not. For one decoder within the contract there is one event,
        "the draw is accepted and this decoder is wrong", and its rate is the bound times the
        probability of this event (up to the probability of very many faults in the cluster route).
        So its limits are close. In the chain route pass the ``decoder``. In the cluster route the
        ``specification`` names a decoder that the judge of the draws computes itself: ``"least"``
        is ``Graph.least`` of the Lean library, which answers with the least observables of a
        lightest explanation, and the theorem ``least_limits`` is about it. Each decoder of
        ``decoder`` gets a lower limit there, which holds with or without a contract.

        **What is proved.** The rate lies between the limits, or the numbers of failures among the
        draws lie in a tail of their law, which the theorem defines. And a program that reports such
        limits reports wrong ones with a probability of at most ``1 - confidence``. Lean cannot
        check that the draws were independent and had this law, nor that they were judged correctly,
        nor that the program that judged them computes the decoder of the theorem. All this is up to
        the program that made them. The confidence is also lost if somebody repeats the draws until
        the limits please. And it is that of a single call: several calls, for instance for the
        points of a curve, are all right together only with a smaller probability.

        Args:
            draws: How many draws to make.
            confidence: The probability that both limits hold.
            seed: For the random numbers. Without one, a random seed is taken. The notes tell the
                seed in any case, so that the draws can be repeated.
            circuit: The certified circuit with weaker noise, as for :meth:`weaker`. Then the limits
                are for its rate, while the decoder keeps its weights. So one certificate can give
                the limits for a whole curve.
            second_kernel: Also check the proof with an independent kernel.
            decoder: In the chain route a decoder as for :func:`certify`, whose mistakes on the
                accepted draws are counted; it sees the detection events of the pattern at the
                detectors of the part, and none elsewhere. In the cluster route a name or a list of
                names of ``lightest.PROPOSERS``, or functions by their names, as for
                :class:`scalerqec.certify.drawn_cluster.Sampler`.
            specification: Only in the cluster route: ``"least"``, ``"first"`` or nothing, see
                :data:`scalerqec.certify.drawn_cluster.SPECIFICATIONS`.
            options: Only in the cluster route: ``top``, ``threads``, ``limit``, ``states`` and
                ``memory`` of :func:`scalerqec.certify.drawn_cluster.limits_from_draws`.

        Raises:
            Unsupported: if this certificate comes neither from the chain route nor from the cluster
                route, or if the circuit has other differences.
        """
        if self.route == "cluster":
            from .drawn_cluster import limits_from_draws as from_list

            if circuit is not None:
                raise Unsupported("draws for weaker noise need a certificate from the chain route")
            decoders = [decoder] if isinstance(decoder, str) else decoder or ()
            return from_list(
                self,
                draws,
                confidence,
                seed,
                second_kernel,
                specification=specification,
                decoders=decoders,
                **options,
            )
        from .drawn import limits_from_draws  # it needs this module

        if options:
            raise TypeError(f"unknown arguments for the chain route: {', '.join(options)}")
        return limits_from_draws(self, draws, confidence, seed, circuit, second_kernel, decoder)


def write(folder: Path, name: str, text: str) -> None:
    """Write a text file as UTF-8, with the same line ends on every system."""
    (folder / name).write_text(text, encoding="utf8", newline="\n")


@contextmanager
def new_files(folder: Path, stem: str) -> Iterator[str]:
    """A name ``stem1``, ``stem2``, ... with which no file in the folder begins. If an error ends
    the work with it, all files of this name are removed, so that nobody takes the numbers in them
    for a result.
    """

    def files(name: str) -> list[Path]:
        return [
            p
            for p in folder.iterdir()
            if p.name.startswith(name) and not p.name[len(name) :][:1].isdigit()
        ]

    k = 1
    while True:
        name = f"{stem}{k}"
        if not files(name):
            try:  # another process may look for a name, too
                (folder / f"{name}.txt").touch(exist_ok=False)
                break
            except FileExistsError:
                pass
        k += 1
    try:
        yield name
    except BaseException:
        for path in files(name):
            path.unlink(missing_ok=True)
        raise


PART_MEGABYTES = int(os.environ.get("SCALERQEC_LEAN_PART", "500"))
"""Memory in megabytes for one Lean process that checks a part of a large certificate, beyond the
0.5 GB with which it starts and what it reads of the parts before it. With 500, the processes for a
surface code of distance 25 stay below 1.2 GB. More memory means fewer parts, and so less time.
"""
PART_SECONDS = 300


def compile_in_parts(
    folder: Path, module: str, imports: str, command: str, after: str, megabytes: float
) -> lean.Output:
    """Have Lean run ``command``, which loads a certificate whose tables have about ``megabytes``,
    and then ``after``.

    A small certificate is checked by the file ``module.lean`` alone. For a large one, a single
    process would need several times the size of the tables. The command is then given a limit for
    memory and time: it does as many of its steps as fit and says whether steps are left. So
    ``modulePart1.lean``, ``modulePart2.lean``, ... are compiled one after the other, each importing
    the one before, and ``module.lean`` imports the last one: there the command finds all steps done
    and proves the theorems.

    ``after`` writes the circuit and the graph of the statement to a file, which takes memory too.
    They are defined once a part has come to the stretches of the circuit, so
    ``moduleStatement.lean`` runs ``after`` on that part: it need not read all the parts after it.
    """
    for old in list(folder.glob(f"{module}Part*")) + list(folder.glob(f"{module}Statement*")):
        old.unlink()
    seconds, last, stated = 0.0, "", False
    # a single process needs about eight times the size of the tables
    if 8 * megabytes > PART_MEGABYTES:
        for k in range(1, 1000):
            last = f"import {module}Part{k}\n"
            before = f"import {module}Part{k - 1}\n" if k > 1 else ""
            write(
                folder,
                f"{module}Part{k}.lean",
                f"{before}{imports}{HEADER}{command} {PART_MEGABYTES} {PART_SECONDS}\n",
            )
            result = lean.compile_file(folder, f"{module}Part{k}")
            seconds += result.seconds
            said = [m for m in result.messages if m.startswith("certificate part: ")]
            if not said:
                raise lean.LeanError(
                    f"{module}Part{k}.lean does not say whether the certificate is complete"
                )
            if not stated and re.search(r"steps began at .*\bstretches \d", said[0]):
                write(
                    folder, f"{module}Statement.lean", f"{last}{imports}{HEADER}{NO_LIMIT}{after}"
                )
                seconds += lean.compile_file(folder, f"{module}Statement").seconds
                stated = True
            if said[0].startswith("certificate part: complete"):
                break
        else:
            # one more process would have to do all the rest at once, with several times the memory
            raise lean.LeanError(
                f"the certificate is not complete after 999 parts of {PART_MEGABYTES} megabytes; "
                "set SCALERQEC_LEAN_PART to a larger number, so that a part does more"
            )
    write(folder, f"{module}.lean", f"{last}{imports}{HEADER}{command}\n{'' if stated else after}")
    result = lean.compile_file(folder, module)
    return lean.Output(result.messages, seconds + result.seconds)


def bounds_in(messages: list[str], start: str) -> tuple[int, int, int]:
    """The numbers in the message of a loader, ``between a/ten and b/ten``."""
    for m in messages:
        found = re.match(re.escape(start) + r".*?(\d+)/(\d+)(?: and (\d+)/\d+)?", m)
        if found:
            a, ten, b = found.groups()
            return int(a), int(b or a), int(ten)
    raise lean.LeanError(f"no message that begins with {start!r}")


def same_numbers(folder: Path, read: str, meant: str) -> None:
    """Compare what Lean read, line by line, with what it was meant to read."""
    a, b = ((folder / name).read_text().split("\n") for name in (read, meant))
    if [x.lstrip("0") for x in a] != [x.lstrip("0") for x in b]:
        raise lean.LeanError(f"the theorem is about something else than {meant}")


def finish(
    folder: Path,
    out: Certificate,
    text: str,
    program: Program,
    graph: list[Edge] | None,
    look: list[int] | None,
    second: bool,
    name: str = "",
    kind: str = "matching graph",
) -> None:
    """Restate the theorems in a file of their own, and check what they are about. The file says it,
    too. ``kind`` is the name of the graph in :data:`WHAT`.
    """
    statement = folder / f"{name}statement.txt"
    wrong = lean.differences(statement, program, graph, look)
    if wrong:
        raise lean.LeanError("the theorem is about another circuit: " + "; ".join(wrong[:3]))
    own, stated = lean.fingerprints(program, graph), lean.stated_fingerprints(statement)
    if any(stated.get(k) != mark for k, mark in own.items()):
        raise lean.LeanError(f"the fingerprints in the theorem are {stated} instead of {own}")
    out.fingerprints = {kind if k == "graph" else k: mark for k, mark in own.items()}
    if graph is None and "run.graph" in text:
        # the graph of the first proof in this folder, which was compared then
        before = folder / "summary.json"
        data = json.loads(before.read_text(encoding="utf8")) if before.exists() else {}
        earlier = {k: mark for k, mark in data.get("fingerprints", {}).items() if k != "circuit"}
        out.fingerprints |= earlier or {"earlier graph": "not compared again"}
    about = ABOUT.format(things=out.things, lines="\n".join(f"* {x}" for x in out.compared))
    printed = "".join(f"#print axioms {c.theorem}\n" for c in out.claims)
    imports = f"import {name}Proof\nimport DecoderProof.Cuts\nimport DecoderProof.Certified\nimport LerProof.OneBasis\nimport LerProof.Answers\n"
    write(
        folder,
        f"{name}Claim.lean",
        f"{imports}{about}open DecoderProof LerProof LerProof.Exact\n\n{text}\n{printed}",
    )
    result = lean.compile_file(folder, f"{name}Claim")
    out.seconds["claim"] = result.seconds
    used = set().union(*(lean.axioms_of(result.messages, c.theorem) for c in out.claims))
    if not used <= lean.AXIOMS:
        raise lean.LeanError(f"the proof uses other axioms: {sorted(used - lean.AXIOMS)}")
    out.axioms = sorted(used)
    if second:
        start = time.time()
        out.second_kernel = lean.second_kernel(
            folder, f"{name}Claim", *(c.theorem for c in out.claims)
        )
        out.seconds["second kernel"] = time.time() - start


def listed(numbers: list[int]) -> str:
    """``0-3, 7, 9`` for ``[0, 1, 2, 3, 7, 9]``."""
    parts: list[list[int]] = []
    for x in numbers:
        if parts and x == parts[-1][-1] + 1:
            parts[-1][1:] = [x]
        else:
            parts.append([x])
    return ", ".join("-".join(map(str, p)) for p in parts)


def contract_text(tolerance: int, other: bool = False, own: str = "") -> tuple[str, str]:
    """The contract in words and in Lean. ``other`` means that the weights belong to another
    circuit, and otherwise ``own`` can name the circuit.
    """
    text = "Every decoder that answers with a correction of minimum weight on PyMatching's graph"
    if other or own:
        text += f" for {'weights.stim' if other else own}"
    if tolerance:
        return text + f", up to {tolerance} units", f"MinWeight run.graph D {tolerance}"
    return text, "MinWeight run.graph D"
