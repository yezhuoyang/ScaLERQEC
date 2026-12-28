"""Both ends of a logical error rate, and the steps that lead to them.

:func:`error_rate` answers for a noisy circuit, a decoder and perhaps a claim. The package has records
of theorems that Lean has checked, so for these circuits the answer is there at once, without Lean.

An end holds for a class of decoders, and the classes are never mixed:

* ``"matching"``: the program :func:`scalerqec.decoders.matching` itself;
* ``"matching on one basis"``: the same program, which is given only the checks that see the
  observable;
* ``"lightest"``: every decoder that always answers with a correction of minimum weight on the
  matching graph of this circuit;
* ``"one basis"``: every decoder that reads only the checks that see the observable;
* ``"every"``: any decoder at all.

The program of ``matching`` checks a proposal, and it has no answer, ``c = ⊥``, if the check does not hold. That
has never been seen, and that it cannot happen is not proved. So the upper end of this program is one
for ``ℙ[c ≠ ⊥ ∧ …]``, and a lower end is one for ``ℙ[c = ⊥ ∨ …]``. The rest of the event comes from the
circuit, such as ``m[0] ⊕ m[3] ⊕ m[6] ⊕ c ≠ 0``: see :attr:`RateBounds.differs`.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Context, Decimal
from fractions import Fraction
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import stim

from ..inputs import _read
from ..language.lean import builds
from . import lean, quantum
from .model import Program, Unsupported, effects, error_model, matching_graph, read_circuit

if TYPE_CHECKING:
    from .certificate import Certificate

RECORDS = Path(__file__).with_name("records.json")
"""The theorems that Lean has checked before, by the fingerprints of their circuits."""

PROGRAM, GIVEN, LIGHTEST, BASIS, EVERY = (
    "matching",
    "matching on one basis",
    "lightest",
    "one basis",
    "every",
)
CLASSES = {
    PROGRAM: "matching",
    GIVEN: "matching that gets the checks of one basis",
    LIGHTEST: "every decoder that always finds a lightest correction",
    BASIS: "every decoder that reads only the checks of one basis",
    EVERY: "every decoder",
}
"""The classes of decoders in words."""

THEOREMS = {
    "matching_bound": LIGHTEST,
    "program_bound": PROGRAM,
    "one_basis_bound": GIVEN,
    "walks_strip_bound": BASIS,
    "walks_every_bound": EVERY,
    "floor_strip_bound": BASIS,
    "floor_bound": EVERY,
}
"""The class of decoders that each theorem is about."""

FRAMES = "errors move through the gates as Pauli frames, and the circuit file means what Stim means"
Faults = tuple[tuple[tuple[int, ...], tuple[int, ...], Fraction], ...]
Sampled = tuple[float, float, float]


@dataclass(frozen=True)
class End:
    """One end of the rate.

    Attributes:
        value: The bound, as an exact fraction.
        status: ``"proved"`` if Lean has checked it, or ``"search only"``.
        decoders: The class of decoders for which it holds, a key of :data:`CLASSES`.
        event: What the value is the probability of, such as ``"m[0] ⊕ m[3] ⊕ m[6] ⊕ c ≠ 0"``, with ``c = ⊥
            ∨`` before it for a lower end, and ``c ≠ ⊥ ∧`` for the upper end of a program that may give
            no answer.
        statement: The theorem as a formula.
        source: ``"record"`` if it comes with the package, or ``"checked now"``.
        seconds: How long Lean needed, if this is known.
    """

    value: Fraction
    status: str
    decoders: str
    event: str
    statement: str
    source: str
    seconds: float | None = None


@dataclass(frozen=True)
class Step:
    """One step of the derivation.

    Attributes:
        number: Its number, from 1 on.
        formula: What it states.
        rule: The rule that gives it.
        because: The numbers of the steps that the rule needs.
        says: The same in one short sentence.
        status: ``"proved"``, ``"tested"``, ``"assumed"`` or ``"search only"``.
    """

    number: int
    formula: str
    rule: str
    because: tuple[int, ...]
    says: str
    status: str


@dataclass(frozen=True)
class RateBounds:
    """What is known about the logical error rate of a decoder for a circuit.

    Attributes:
        differs: The event that the answer ``c`` of the decoder is not what the errors did to the
            logical value: which results of the circuit make this value, and what it is without
            errors.
        names: What the letters in it mean, with the basis of the results.
        upper: The smallest upper end that holds for this decoder, or None.
        lower: The largest lower end that holds for this decoder, or None.
        claim: ``"proved"``, ``"refuted"`` or ``"open"``. It is refuted only by a theorem.
        why: Why it is open, or "".
        ends: All ends that are known for this circuit, also those for other classes of decoders.
        steps: The derivation, at most five steps.
        assumed: What the theorems do not prove.
        tested: What was compared, and is not proved.
        sampled: The rate of PyMatching from samples, as value, lower and upper limit of the 95 %
            interval, or None. It is no part of a proof. If an end contradicts it, there is an error.
        rows: The noise of the circuit in the theorems: for each noisy operation its faults, of which
            at most one occurs, with their detectors, observables and probabilities. Faults that flip
            nothing are left out.
    """

    differs: str
    names: str
    upper: End | None
    lower: End | None
    claim: str
    why: str
    ends: tuple[End, ...]
    steps: tuple[Step, ...]
    assumed: tuple[str, ...]
    tested: tuple[str, ...]
    sampled: Sampled | None
    rows: tuple[Faults, ...]

    def summary(self) -> dict[str, Any]:
        """The same as plain data, without the rows. Fractions are texts."""

        def plain(x: Any) -> Any:
            if isinstance(x, dict):
                return {k: plain(v) for k, v in x.items() if k != "rows"}
            if isinstance(x, (list, tuple)):
                return [plain(v) for v in x]
            return str(x) if isinstance(x, Fraction) else x

        return plain(asdict(self))

    def __str__(self) -> str:
        lines = []
        for sign, end in (("≥", self.lower), ("≤", self.upper)):
            if end:
                lines.append(
                    f"ℙ[{end.event}] {sign} {digits(end.value, sign)}   {end.status}, for {CLASSES[end.decoders]}"
                )
        lines.append(self.names if lines else "no end is known: check=True looks for one")
        return "\n".join(lines)


def digits(value: Fraction, sign: str) -> str:
    """A bound with four digits. It is rounded away from the rate, so that it stays true."""
    context = Context(4, ROUND_FLOOR if sign == "≥" else ROUND_CEILING)
    return f"{context.divide(Decimal(value.numerator), Decimal(value.denominator)):.3e}"


_BASES = {"M": "Z", "MZ": "Z", "MR": "Z", "MRZ": "Z", "MX": "X", "MRX": "X", "MY": "Y", "MRY": "Y"}


def _differs(circuit: stim.Circuit) -> tuple[str, str]:
    """The event ``differs`` of :class:`RateBounds`, and what its letters mean."""
    results: list[tuple[int, str] | None] = []  # the qubit and the basis, or None for a product
    sums: dict[int, list[int]] = {}
    for ins in circuit.flattened():
        if ins.name in _BASES:
            results += [(t.value, _BASES[ins.name]) for t in ins.targets_copy()]
        elif ins.name == "OBSERVABLE_INCLUDE":
            chosen = sums.setdefault(int(ins.gate_args_copy()[0]), [])
            for t in ins.targets_copy():
                chosen.append(len(results) + t.value)
        else:
            results += [None] * stim.Circuit(str(ins)).num_measurements
    sample = circuit.reference_sample()
    last = {r[0]: i for i, r in enumerate(results) if r}
    parts, bases, numbered = [], set(), False
    for k, chosen in sorted(sums.items()):
        found = [results[i] for i in chosen]
        if all(r and last[r[0]] == i for r, i in zip(found, chosen, strict=True)):
            names = [f"m[{i}]" for i in sorted(r[0] for r in found if r)]
            bases |= {r[1] for r in found if r}
        else:
            names, numbered = [f"r[{i}]" for i in chosen], True
        answer = "c" if len(sums) == 1 else f"c[{k}]"
        value = int(sum(bool(sample[i]) for i in chosen) % 2)
        parts.append(" ⊕ ".join([*names, answer]) + f" ≠ {value}")
    says = "c is the answer of the decoder, and ⊥ if it has none"
    if numbered:
        says = "r[k] is result number k of the circuit, from 0 on; " + says
    if bases:
        says = (
            f"m[i] is the last result of qubit i, measured in {' or '.join(sorted(bases))}; {says}"
        )
    return " ∨ ".join(parts), says


def one_observable(circuit: stim.Circuit, observable: int) -> stim.Circuit:
    """The circuit with one logical question: this observable alone, with the number 0."""
    if not 0 <= observable < circuit.num_observables:
        raise ValueError(
            f"the circuit has {circuit.num_observables} observables, so none has the number {observable}"
        )
    out = stim.Circuit()
    for ins in circuit.flattened():
        if ins.name != "OBSERVABLE_INCLUDE":
            out.append(ins)
        elif int(ins.gate_args_copy()[0]) == observable:
            out.append("OBSERVABLE_INCLUDE", ins.targets_copy(), 0)
    return out


def fault_rows(circuit: stim.Circuit) -> tuple[Faults, ...]:
    """The noise of a circuit as the theorems see it, see :class:`RateBounds`."""
    program = read_circuit(circuit)
    return _rows(program)


def _rows(program: Program) -> tuple[Faults, ...]:
    detectors, count = len(program.detectors), len(program.detectors) + len(program.observables)
    flat = list(effects(program, [1 << i for i in range(count)]))[::-1]
    out, at = [], 0
    for op in program.ops:
        if op[0] != "noise":
            continue
        # backwards, the faults of an operation come in their own order
        size = len(op[1])
        faults = flat[at : at + size][::-1]
        at += size
        row = []
        for p, flipped in faults:
            if p and flipped:
                bits = [i for i in range(flipped.bit_length()) if flipped >> i & 1]
                ds = tuple(i for i in bits if i < detectors)
                row.append((ds, tuple(i - detectors for i in bits if i >= detectors), p))
        out.append(tuple(row))
    return tuple(out)


# ------------------------------------------------------------------------------------- records


@cache
def _records() -> dict[str, Any]:
    if not RECORDS.exists():
        return {}
    return json.loads(RECORDS.read_text(encoding="utf8")).get("circuits", {})


def _statement(differs: str, sign: str, value: Fraction, decoders: str) -> str:
    who = {
        PROGRAM: "matching",
        GIVEN: "matching on one basis",
        LIGHTEST: "∀ D ⊨ lightest",
        BASIS: "∀ D reading one basis",
        EVERY: "∀ D",
    }[decoders]
    return f"{who}: ℙ[{_event(differs, sign, decoders)}] {sign} {value}"


def _event(differs: str, sign: str, decoders: str) -> str:
    if sign == "≥":
        return f"c = ⊥ ∨ {differs}"
    if decoders not in (PROGRAM, GIVEN):
        return differs
    return f"c ≠ ⊥ ∧ ({differs})" if "∨" in differs else f"c ≠ ⊥ ∧ {differs}"


def _end(
    differs: str, sign: str, value: Fraction, decoders: str, source: str, seconds: float | None
) -> tuple[str, End]:
    said, event = _statement(differs, sign, value, decoders), _event(differs, sign, decoders)
    return sign, End(value, "proved", decoders, event, said, source, seconds)


def _recorded(program: Program, differs: str) -> tuple[list[tuple[str, End]], Sampled | None]:
    """The recorded ends for a circuit, each with its sign, and the sampled rate."""
    found = _records().get(lean.fingerprints(program)["circuit"], {})
    ends = [
        _end(differs, r["sign"], Fraction(r["value"]), r["decoders"], "record", r.get("seconds"))
        for r in found.get("ends", ())
    ]
    s = found.get("sampled")
    return ends, (s["value"], s["low"], s["high"]) if s else None


def _compare(ends: Iterable[tuple[str, Fraction]], sampled: Sampled | None) -> None:
    """Stop if two ends of one circuit, or an end and the sampled rate, exclude each other. The
    classes may differ: matching on one basis is in all of them.
    """
    ends = list(ends)
    lower = max((v for sign, v in ends if sign == "≥"), default=None)
    upper = min((v for sign, v in ends if sign == "≤"), default=None)
    said = []
    if lower is not None and upper is not None and lower > upper:
        said.append(
            f"the lower end {digits(lower, '≥')} is above the upper end {digits(upper, '≤')}"
        )
    if sampled:
        rate, low, high = sampled
        interval = f"the sampled rate {rate:.3e} with the 95 % interval [{low:.3e}, {high:.3e}]"
        if lower is not None and lower > high:
            said.append(f"the lower end {digits(lower, '≥')} is above {interval}")
        if upper is not None and upper < low:
            said.append(f"the upper end {digits(upper, '≤')} is below {interval}")
    if said:
        from .measured import Contradiction

        raise Contradiction(
            "; ".join(said) + ". Both cannot hold for this circuit. Use none of these numbers, and "
            "please report the circuit at https://github.com/yezhuoyang/ScaLERQEC/issues"
        )


# --------------------------------------------------------------------------------- the decoder


@dataclass(frozen=True)
class _Known:
    """What is known about a decoder: its name, the classes that it is proved to be in, those that it
    is only tested to be in, and why it has no other upper end.
    """

    name: str
    proved: tuple[str, ...] = (EVERY,)
    tested: tuple[str, ...] = ()
    why: str = ""


def _known(decoder: Any) -> _Known:
    name = decoder if isinstance(decoder, str) else getattr(decoder, "name", "")
    name = str(name or type(decoder).__name__).lower().replace(" ", "_")
    if name in ("matching", "certified_matching"):
        return _Known("matching", (PROGRAM, EVERY), (LIGHTEST, BASIS))
    if name == "matching_on_one_basis":
        return _Known(name.replace("_", " "), (GIVEN, BASIS, EVERY), (LIGHTEST,))
    if name == "pymatching":
        return _Known(
            name,
            tested=(LIGHTEST, BASIS),
            why="that PyMatching answers with a lightest correction is tested, not proved: `matching` has the proof",
        )
    return _Known(
        name,
        why=f"{name} does not promise a lightest correction, and the upper ends need this promise",
    )


# ------------------------------------------------------------------------------ the derivation


def _steps(
    program: Program, known: _Known, upper: End | None, lower: End | None
) -> tuple[Step, ...]:
    rows: list[tuple[str, str, tuple[int, ...], str, str]] = []

    def add(formula: str, rule: str, because: Iterable[int], says: str, status: str) -> int:
        rows.append((formula, rule, tuple(because), says, status))
        return len(rows)

    noisy = sum(op[0] == "noise" for op in program.ops)
    end = upper or lower
    if end is None:
        return ()
    circuit = add(
        f"C : {len(program.ops)} operations, {noisy} of them noisy, {len(program.detectors)} detectors",
        "H-noise",
        (),
        "The circuit with its noise. Errors move through it as Pauli frames.",
        "assumed",
    )
    if lower:
        reader = "a decoder that reads one basis" if lower.decoders == BASIS else "any decoder"
        add(
            f"ℙ[{lower.event}] ≥ {lower.value}",
            "H-twins",
            (circuit,),
            f"Two sets of errors look the same to {reader}, and need different answers: for one of them, c is another one. "
            "The less likely ones of such twins, no error counted twice, have at least this probability.",
            lower.status,
        )
    if upper:
        graph = add(
            "G = graph(C)",
            "H-noise",
            (circuit,),
            "Every fault of the circuit flips what some edges of the matching graph G flip.",
            upper.status,
        )
        proved = known.name != "pymatching"
        chain = add(
            f"{upper.event} ⇒ a chain of G joins the two sides, and its errors weigh at least half of it",
            "H-promise",
            (graph,),
            f"{known.name} ⊨ lightest: each of its answers belongs to a correction of minimum weight on G.",
            upper.status if proved else "tested",
        )
        add(
            f"ℙ[{upper.event}] ≤ {upper.value}",
            "H-sum",
            (chain,),
            "The probabilities of all such chains add up to at most this.",
            upper.status,
        )
    return tuple(Step(i, *row) for i, row in enumerate(rows, 1))


# ------------------------------------------------------------------------------------ the call


def _best(ends: list[tuple[str, End]], sign: str, classes: Iterable[str]) -> End | None:
    found = [e for s, e in ends if s == sign and e.decoders in classes and e.status == "proved"]
    if not found:
        return None
    # of equal ends, the one for more decoders
    order = (EVERY, BASIS, LIGHTEST, PROGRAM, GIVEN)
    best = min if sign == "≤" else max
    value = best(e.value for e in found)
    return min((e for e in found if e.value == value), key=lambda e: order.index(e.decoders))


def _verdict(
    known: _Known,
    upper: End | None,
    lower: End | None,
    at_most: Fraction | None,
    at_least: Fraction | None,
) -> tuple[str, str]:
    """The claim, and why it is open."""
    if at_most is None and at_least is None:
        return "open", "there is no claim"
    if at_most is not None and lower and lower.value > at_most:
        return "refuted", ""
    if at_least is not None and upper and upper.value < at_least:
        return "refuted", ""
    why = []
    if at_most is not None and (upper is None or upper.value > at_most):
        if upper is None:
            why.append(known.why or "there is no proved upper end for this circuit")
        else:
            why.append(f"the best proved upper end is {digits(upper.value, '≤')}")
    if at_least is not None and (lower is None or lower.value < at_least):
        if lower is None:
            why.append("there is no proved lower end for this circuit and decoder")
        else:
            why.append(f"the best proved lower end is {digits(lower.value, '≥')}")
    return ("open", "; ".join(why)) if why else ("proved", "")


def error_rate(
    circuit: Any,
    decoder: Any = "matching",
    *,
    at_most: Fraction | str | None = None,
    at_least: Fraction | str | None = None,
    observable: int | None = None,
    check: bool = False,
    directory: str | Path | None = None,
    tell: Callable[[str], None] = lean.say,
) -> RateBounds:
    """Both ends of the logical error rate of a decoder, as far as they are proved.

    Args:
        circuit: A noisy Stim circuit with detectors and observables, or its file or text.
        decoder: ``"matching"``, or another decoder that :func:`scalerqec.logical_error_rate` takes,
            or ``"matching on one basis"``, which has the closest ends: see :data:`CLASSES`.
        at_most: A claim, as an exact fraction: the rate is at most this. For ``matching`` this is
            the probability that it has an answer, and another one than the errors ask for: see
            :attr:`End.event`.
        at_least: A claim: the rate is at least this.
        observable: Which observable the question is about, if the circuit has several, such as the
            values of two blocks and the outcome of a lattice surgery. Each one has its own ends.
        check: Look for what the records do not have, and let Lean check it. This takes from a minute
            to hours. The first time, the library has to be compiled, which takes about ten
            minutes; a message says so before it starts.
        directory: Where the files for Lean are kept, by default in the home directory. A second call
            goes on with them.
        tell: Gets messages about the progress.

    Raises:
        Unsupported: if the circuit has instructions that the theorems do not cover.
        LeanError: with ``check``, if Lean is missing or refuses a proof.
        Contradiction: if a lower end is above an upper end of the same circuit, or if an end
            excludes the sampled rate. With ``check`` the rate is sampled for some seconds, and a
            lower end is compared before Lean starts.
    """
    circuit = circuit if isinstance(circuit, stim.Circuit) else _read(circuit)
    if observable is not None:
        circuit = one_observable(circuit, observable)
    many = circuit.num_observables
    most, least = (None if x is None else Fraction(x) for x in (at_most, at_least))
    program, known = read_circuit(circuit), _known(decoder)
    differs, names = _differs(circuit)
    ends, sampled = _recorded(program, differs)
    _compare(((s, e.value) for s, e in ends), sampled)
    tested: list[str] = []

    def answer() -> tuple[End | None, End | None, str, str]:
        upper, lower = _best(ends, "≤", known.proved), _best(ends, "≥", known.proved)
        claim, why = _verdict(known, upper, lower, most, least)
        if many > 1 and claim == "open":
            why = (
                f"the theorems are about one observable: choose it with observable=0 to {many - 1}"
            )
        return upper, lower, claim, why

    upper, lower, claim, why = answer()
    if check and claim == "open" and many == 1:
        from . import certify  # which says what to install if numba is missing

        folder = (
            Path(directory)
            if directory
            else builds().parent / "rates" / lean.fingerprints(program)["circuit"][:12]
        )
        folder.mkdir(parents=True, exist_ok=True)
        sampled = sampled or _sample(circuit)
        both = most is None and least is None
        if (both or (most is not None and (upper is None or upper.value > most))) and LIGHTEST in (
            *known.proved,
            *known.tested,
        ):
            ends += _check_upper(certify, circuit, differs, folder, tested, tell)
            _compare(((s, e.value) for s, e in ends), sampled)

        def compare(found: Fraction) -> None:
            _compare([*((s, e.value) for s, e in ends), ("≥", found)], sampled)

        if both or (least is not None and (lower is None or lower.value < least)):
            basis = BASIS in known.proved
            ends += _check_lower(circuit, differs, basis, folder, tested, tell, compare)
        upper, lower, claim, why = answer()
    if known.name == "pymatching" and (e := _best(ends, "≤", (LIGHTEST,))):
        tested.append("PyMatching answers with a lightest correction")
        upper = upper or e
    return RateBounds(
        differs,
        names,
        upper,
        lower,
        claim,
        why,
        tuple(e for _, e in ends),
        _steps(program, known, upper, lower),
        (FRAMES,),
        tuple(tested),
        sampled,
        _rows(program),
    )


def _sample(circuit: stim.Circuit) -> Sampled:
    """The rate of PyMatching, by another method than the proofs."""
    from ..auto import logical_error_rate

    found = logical_error_rate(circuit, decoder="pymatching", seconds=10, rel_err=0.03)
    return found.ler, found.low, found.high


def _check_upper(
    certify: Callable[..., Certificate],
    circuit: stim.Circuit,
    differs: str,
    folder: Path,
    tested: list[str],
    tell: Callable[[str], None],
) -> list[tuple[str, End]]:
    try:
        found = certify(circuit, "matching", route="fewest", directory=folder, shots=0, tell=tell)
    except Unsupported as e:
        tested.append(f"no upper end was found: {e}")
        return []
    out = []
    for claim in found.claims:
        kind = THEOREMS.get(claim.theorem)
        if kind and claim.upper is not None:
            spent = sum(found.seconds.get(k, 0) for k in ("proof", "claim"))
            out.append(_end(differs, "≤", claim.upper, kind, "checked now", round(spent, 1)))
    return out


def _check_lower(
    circuit: stim.Circuit,
    differs: str,
    basis: bool,
    folder: Path,
    tested: list[str],
    tell: Callable[[str], None],
    compare: Callable[[Fraction], None],
) -> list[tuple[str, End]]:
    import time

    from . import floor
    from .walks import best_walks, find_walks, prove_walks

    kind, start = BASIS if basis else EVERY, time.time()
    try:
        tell(f"looking for a lower end for {CLASSES[kind]}")
        try:
            # pairs that look the same to all detectors make the certificate of a larger code too large
            small = circuit.num_detectors < 100
            walks = best_walks(circuit) if basis else find_walks(circuit, every=True, shared=small)
        except Unsupported:  # no memory of a rotated surface code
            keep = floor.strip_detectors(circuit) if basis else None
            found = floor.best(circuit, keep=keep)
            compare(found.bound)
            value = floor.prove(folder / "floor", circuit, found, keep=keep)
        else:
            compare(walks.bound)
            start = time.time()
            value = prove_walks(folder / ("strip" if basis else "every"), circuit, walks)
    except Unsupported as e:
        tested.append(f"no lower end was found: {e}")
        return []
    return [_end(differs, "≥", value, kind, "checked now", round(time.time() - start, 1))]


def record_quantum(
    circuit: stim.Circuit,
    name: str,
    *,
    imports: list[str],
    seconds: float,
    day: str,
    file: Path = RECORDS,
) -> None:
    """Add to the records that Lean has just accepted the theorem of :func:`scalerqec.certify.quantum.prove` for this circuit."""
    data = json.loads(file.read_text(encoding="utf8")) if file.exists() else {}
    data.setdefault("lean", lean._version().split(":")[-1])
    entry = data.setdefault("circuits", {}).setdefault(
        lean.fingerprints(read_circuit(circuit))["circuit"], {"name": name, "ends": []}
    )
    entry["quantum"] = dict(
        theorem=quantum.THEOREM,
        seconds=round(seconds),
        day=day,
        imports=imports,
        rules=lean.rules_of(imports),
    )
    _write(data, file)


def _write(data: dict[str, Any], file: Path) -> None:
    file.write_text(
        json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf8", newline="\n"
    )
    _records.cache_clear()


def record(
    circuit: stim.Circuit,
    name: str,
    sign: str,
    value: Fraction,
    decoders: str,
    *,
    theorem: str,
    imports: list[str],
    seconds: float,
    day: str,
    file: Path = RECORDS,
) -> None:
    """Add a theorem that Lean has just checked to the records of the package. ``imports`` are the
    modules of the library that its files use.
    """
    if decoders not in CLASSES or sign not in ("≤", "≥"):
        raise ValueError("a record needs a class of decoders and one of the signs ≤ and ≥")
    data = json.loads(file.read_text(encoding="utf8")) if file.exists() else {}
    data.setdefault("lean", lean._version().split(":")[-1])
    entry = data.setdefault("circuits", {}).setdefault(
        lean.fingerprints(read_circuit(circuit))["circuit"], {"name": name, "ends": []}
    )
    entry["ends"] = [
        e
        for e in entry["ends"]
        if (e["sign"], e["decoders"], e["theorem"]) != (sign, decoders, theorem)
    ]
    entry["ends"].append(
        dict(
            sign=sign,
            value=str(value),
            decoders=decoders,
            theorem=theorem,
            seconds=round(seconds),
            day=day,
            imports=imports,
            rules=lean.rules_of(imports),
        )
    )
    if sign == "≤":
        graph = matching_graph(error_model(circuit)[0])
        entry["graph"] = lean.fingerprints(read_circuit(circuit), graph)["graph"]
    _write(data, file)
