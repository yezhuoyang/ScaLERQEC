"""The curves and tables of a study as claims, with the results of run.py. So every study has a page without more work.

Each published number becomes a claim such as ``ℙ[fail] = 0.2651 (0.2648 to 0.2654) for d = 3 by paper [2204.13834, Fig. 5]``.
Its interval of 95 % is that of the paper, or follows from the number of failures. If it was read from a drawing, the error of
reading is in it, too. A curve or table as a whole gets a word by the rules of compare.py, which is much sharper than those of
its single numbers.
"""

from __future__ import annotations

import ast
import functools
import inspect
import json
import math
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import stim
from compare import HERE, WRITTEN, Item, Study, errors_of, labels, written
from rows import Case, Group, Row, source
from run import lines, results_of
from scipy.special import gammaincinv

from scalerqec import SD6NoiseModel
from scalerqec.claims.syntax import Claim, Error, Interval, Quantity, Values, number
from scalerqec.claims.words import SURE, judged, surely
from scalerqec.inputs import experiment
from scalerqec.language.expressions import Expression, Name
from scalerqec.logicalq import Trial
from scalerqec.places import Places, used_qubits
from scalerqec.rare.estimate import Share

Z95 = 1.959964
OLD = "2026-12-26 or before"  # results without a date
ERRORS = "The errors in the paper"
DRAWN = 300  # qubits: more are only dots in a picture
TEXTS = (str, bool, list)
MEASURING = ("rel_err", "seconds", "workers", "seed", "shots", "failures")


@dataclass(frozen=True)
class Named(Quantity):
    """A number with a name of its own: ``per_round(ℙ[fail])``, or the name of the table."""

    def __str__(self) -> str:
        return self.of


def rows(study: Study, code: Callable[..., Any] | None = None) -> list[Row]:
    """Every published number of a study that was measured.

    Args:
        study: Its items name the curves and tables.
        code: Gives the code for those of the labels that it has as arguments, for a picture.
    """
    file = results_of(study)
    now = [study, code, file.stat().st_mtime_ns if file.exists() else 0]
    if _last[:3] != now:
        _last[:] = [*now, _all(study, code)]
    return _last[3]


_last: list[Any] = []  # a page asks for the same rows many times


def _all(study: Study, code: Callable[..., Any] | None) -> list[Row]:
    published, found = study.published(), []
    for item in study.items:
        known = {json.dumps(x["labels"], sort_keys=True): x for x in lines(study, item)}
        for point in published[item.name]["points"]:
            if line := known.get(json.dumps(labels(point), sort_keys=True)):
                found.append((item, point, line))
    tail, made = SURE / (2 * max(len(found), 1)), []
    for item in study.items:
        some = [(point, line) for x, point, line in found if x is item]
        if some:
            made += _rows(study, item, published[item.name], some, tail, code)
    return made


def _rows(
    study: Study,
    item: Item,
    paper: dict[str, Any],
    found: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    tail: float,
    code: Callable[..., Any] | None,
) -> Iterator[Row]:
    all_ = [labels(point) for point, _ in found]
    common = _common(all_)
    order = _order(all_, common)
    of, groups = _quantity(item, [point for point, _ in found]), {}
    head, why = _program(item), item.why
    share = bool(item.build) or of.sign == "ℙ"
    for point, line in sorted(found, key=lambda x: order(labels(x[0]))):
        known = labels(point)
        name = _text({key: x for key, x in known.items() if key in common})
        if name not in groups:
            groups[name] = Group(
                name,
                f"{name} ≔ {head}" if name else head,
                lambda: _facts(study, item, paper),
                lambda: _source(item),
                why,
                written(study, item),
            )
        claim, ours = _claim(study, item, of, paper, point, share), line["ours"]
        value = Share(ours["value"], ours["low"], ours["high"])
        case = Case(
            found=value,
            numbers=_text(known),
            program=head,
            how=ours["how"],
            seconds=ours["seconds"],
            seed=line.get("seed"),
            when=f"{line.get('when', OLD)}, ScaLERQEC {line['versions']['scalerqec']}",
            code=code_of(code, known),
        )
        yield Row(
            group=groups[name],
            claim=claim,
            outcome=judged(claim, value, tail),
            cases=[case],
            point=point,
            curve=item.name,
            label=_text({key: x for key, x in known.items() if key not in common}),
        )


def theirs(point: dict[str, Any]) -> Share | None:
    """A published number with its interval of 95 %. None if nobody knows its error."""
    value, low, high = point["value"], point.get("low"), point.get("high")
    if point.get("failures") is not None and point.get("shots"):
        k = point["failures"]
        if not k:
            return Share(0.0, 0.0, gammaincinv(1, 0.975) / point["shots"])
        low, high = (value * gammaincinv(k + more, x) / k for more, x in ((0, 0.025), (1, 0.975)))
    reading = Z95 * (point.get("reading") or 0.0)
    low, high = value if low is None else low, value if high is None else high
    if low == high and not reading:
        return None
    down = math.exp(-math.hypot(math.log(value / low), reading)) if low > 0 else 0.0
    return Share(value, value * down, value * math.exp(math.hypot(math.log(high / value), reading)))


def _claim(
    study: Study,
    item: Item,
    of: Quantity,
    paper: dict[str, Any],
    point: dict[str, Any],
    share: bool,
) -> Claim:
    value, known = theirs(point), labels(point)
    source = f"{study.paper}, {_short(paper['source'])}{', errors assumed' * (not paper['said'])}"
    claim: dict[str, Any] = dict(by="paper", source=source)
    claim["over"] = tuple(Values(key, (_expression(x),)) for key, x in known.items())
    if item.tolerance:
        claim["within"] = Error(number(f"{100 * item.tolerance:g}"), percent=True)
    if value is not None and not value:
        return Claim(of, high=_expression(surely(value, SURE / 2, share=share)[1], 2), **claim)
    if value is None:
        return Claim(of, value=_expression(point["value"], 9), **claim)
    # so many digits that the last one is 1 % of the interval
    n = 2 + math.ceil(math.log10(float(value) / (value.high - value.low)) + 0.5)
    ends = (_expression(x, max(n, 2)) for x in (value.low, value.high))
    return Claim(of, value=_expression(point["value"], 9), error=Interval(*ends), **claim)


def _expression(x: Any, digits: int = 0) -> Expression:
    """A label or a number as an expression."""
    if isinstance(x, TEXTS):
        return Name({True: "yes", False: "no"}.get(x, x) if not isinstance(x, list) else str(x))
    return number(f"{x:.{digits}g}" if digits else repr(x))


def _text(known: dict[str, Any]) -> str:
    """The labels as people write them: ``d = 5, p = 0.003981``. A rate that was read from a drawing can have 17 digits."""
    some = {key: float(f"{x:.4g}") if isinstance(x, float) else x for key, x in known.items()}
    return ", ".join(f"{key} = {_expression(x)}" for key, x in some.items())


def _common(all_: Sequence[dict[str, Any]]) -> set[str]:
    """The labels that several numbers have in common, so that they are written once above them."""
    if len(all_) == 1:
        return set()
    keys = dict.fromkeys(key for x in all_ for key in x)
    same = {key for key in keys if len({json.dumps(x.get(key)) for x in all_}) == 1}
    texts = {key for key in keys if any(isinstance(x.get(key), TEXTS) for x in all_)}
    number_of = len({json.dumps([x.get(key) for key in keys if key in texts]) for x in all_})
    return same | texts if 2 * number_of <= len(all_) else same


def _order(all_: Sequence[dict[str, Any]], common: set[str]) -> Callable[[dict[str, Any]], Any]:
    """Those with common labels stay together. Numbers are sorted, and texts stay in the order of the paper."""
    keys = sorted(dict.fromkeys(key for x in all_ for key in x), key=lambda key: key not in common)
    seen = {key: [x.get(key) for x in all_] for key in keys}
    texts = {
        key for key, some in seen.items() if any(x is None or isinstance(x, TEXTS) for x in some)
    }
    return lambda known: [
        seen[key].index(known.get(key)) if key in texts else known[key] for key in keys
    ]


def _short(where: str) -> str:
    """The first sentence, such as "Fig. 5, read from the drawing"."""
    return re.split(r"(?:\. |; |: )(?=\D)", where.strip())[0].rstrip(".")


def _quantity(item: Item, points: Sequence[dict[str, Any]]) -> Quantity:
    """What the numbers are. A mean can be larger than 1."""
    if item.build is None:
        return Named("𝔼" if any(x["value"] > 1 for x in points) else "ℙ", item.says or item.name)
    if item.convert is None:
        return Quantity("ℙ", "fail")
    name = getattr(item.convert, "__name__", "<lambda>")
    return Named("ℙ", f"{'converted' if name == '<lambda>' else name}(ℙ[fail])")


# The programs


def _program(item: Item) -> str:
    """``build(d, p)  |  pymatching``."""
    parts = [_called(item.build or item.measure)]
    if item.build:
        parts.append(
            "ScaLERQEC chooses the decoder" if item.decoder is None else _called(item.decoder)
        )
    parts += [", ".join(f"{key} = {x}" for key, x in item.options.items())] * bool(item.options)
    return "  |  ".join(parts)


def _called(of: Any) -> str:
    if isinstance(of, str):
        return of
    if isinstance(of, type):
        return of.__name__
    bound = isinstance(of, functools.partial)
    if not bound and not hasattr(of, "__name__"):
        return type(of).__name__
    if not bound and of.__name__ == "<lambda>":
        return ast.unparse(_unnamed(of).body)
    names = [getattr(x, "__name__", str(x)) for x in of.args] if bound else []
    names += [
        name
        for name, x in inspect.signature(of).parameters.items()
        if name not in MEASURING and x.kind is not x.VAR_KEYWORD
    ]
    return f"{(of.func if bound else of).__name__}({', '.join(names)})"


def _unnamed(of: Any) -> ast.Lambda:
    """A function without a name, as it is written in its file."""
    first, names = of.__code__.co_firstlineno, [*inspect.signature(of).parameters]
    tree = ast.parse(Path(of.__code__.co_filename).read_text(encoding="utf-8"))
    return next(
        x
        for x in ast.walk(tree)
        if isinstance(x, ast.Lambda) and x.lineno == first and [y.arg for y in x.args.args] == names
    )


def _facts(study: Study, item: Item, paper: dict[str, Any]) -> list[list[str]]:
    facts = [["for", ""], ["Published in", paper["source"]], ["Its errors", errors_of(paper)]]
    for title, of in (
        ("The circuit", item.build or item.of),
        ("Measured by", item.measure),
        ("The decoder", item.decoder),
    ):
        if text := _doc(of):
            facts.append([title, text])
    facts.append(["How it is written", WRITTEN[written(study, item)]])
    return [*facts, ["A difference", item.why]] if item.why else facts


def _doc(of: Any) -> str:
    """The first paragraph of what its author says about it."""
    of = of.func if isinstance(of, functools.partial) else of
    if of is None or isinstance(of, str):
        return ""
    text = (inspect.getdoc(of) if hasattr(of, "__name__") else inspect.getdoc(type(of))) or ""
    return " ".join(text.split("\n\n")[0].split())


def _source(item: Item) -> str:
    """The source of what the script defines."""
    parts = []
    for of in (item.build, item.of, item.measure, item.convert, item.decoder):
        of = of.func if isinstance(of, functools.partial) else of
        if of is None or isinstance(of, str):
            continue
        of = of if hasattr(of, "__name__") else type(of)
        file = inspect.getsourcefile(of)
        if file and Path(file).resolve().parent == HERE.resolve():
            parts.append(of)
    return source(*parts) if parts else ""


def code_of(code: Callable[..., Any] | None, known: dict[str, Any]) -> Any:
    """The name of the code and what gives it. None if nobody says it, or if this number has not all that it needs."""
    needs = {} if code is None else inspect.signature(code).parameters
    if code is None or any(x not in known and y.default is y.empty for x, y in needs.items()):
        return None
    wanted = {x: known[x] for x in needs if x in known}
    return str(wanted), functools.partial(code, **wanted)


def picture(source: Any, title: str) -> dict[str, Any]:
    """The qubits of a code or of a circuit where they are, what they do, and which of them interact."""
    circuit = source if isinstance(source, stim.Circuit) else source.memory(2)
    noise = SD6NoiseModel(0.001) if circuit == circuit.without_noise() else None
    places = Places(experiment(circuit, noise=noise))
    qubits = [
        dict(id=q, x=round(float(x), 3), y=round(float(y), 3), role=role)
        for q, (role, (x, y)) in enumerate(zip(places.roles, places.positions))
        if role != "unused"
    ]
    return dict(title=title, qubits=qubits, links=[list(map(int, pair)) for pair in places.links])


def smallest(study: Study) -> dict[str, Any] | None:
    """A picture of the first circuit of a paper that is not too large for one, at its smallest distance. Of items with the
    same labels, the smallest one comes first. None if none of them has data qubits and gates between qubits, or if they
    need a package that is not here. What the study gives as `drawn` comes before all of them.
    """
    if study.drawn:
        title, make = study.drawn
        return picture(make(), title)

    def size(known: dict[str, Any]) -> int:
        return sum(n for n in known.values() if isinstance(n, int))

    published = study.published() if study.items else {}
    least = [
        (item, min(map(labels, published[item.name]["points"]), key=size))
        for item in study.items
        if item.build is not None
    ]
    names = [[*known] for _, known in least]
    out = list[
        list[Any]
    ]()  # labels, perhaps with the only function that they are meant for: larger ones are not tried
    for item, known in sorted(least, key=lambda x: (names.index([*x[1]]), size(x[1]))):
        if [*known] in out or [item.build, *known] in out:
            continue
        try:
            made, _ = item.experiment(known)
            few = not isinstance(made, Trial) or len(made.program.cases[0].qubits) <= DRAWN
            circuit = item.circuit(known) if few else None
        except ImportError:
            continue
        if not few:
            out.append([*known])
        elif not isinstance(circuit, stim.Circuit):
            out.append([item.build, *known])
        elif used_qubits(circuit) <= DRAWN:
            shown = picture(circuit, f"{item.name}: a circuit for {_text(known)}")
            if shown["links"] and any(q["role"] == "data" for q in shown["qubits"]):
                return shown
    return None


def errors(study: Study) -> list[str]:
    """What the errors in the paper are, whether the paper says it, and what else is in the intervals here."""
    published, kinds = study.published() if study.items else {}, dict[str, list[str]]()
    for item in study.items:
        kinds.setdefault(errors_of(published[item.name]), []).append(item.name)
    several = len(kinds) > 1
    parts = [f"{together(names) if several else ERRORS}: {x}" for x, names in kinds.items()]
    points = [
        x
        for item in published.values()
        if not item["errors"].startswith("none")
        for x in item["points"]
    ]
    read = [x for x in points if x.get("reading")]
    bare = [x for x in points if theirs(x) is None]
    more = ["Here they are intervals of 95 %."] if len(bare) < len(points) else []
    if read:
        was = "was" if len(read) == 1 else "were"
        more.append(
            f"{_of(read, points).capitalize()} {was} read from a drawing or rounded in a text: the interval contains this error."
        )
    if bare:
        more.append(f"For {_of(bare, points)} no error is known: only ours is counted.")
    return [
        *[f"{ERRORS}:"] * several,
        *(f"- {x}" if several else x for x in parts),
        *[" ".join(x) for x in (more, [study.errors]) if x and x[0]],
    ]


def together(names: Sequence[str]) -> str:
    """The names of some curves and tables, if a line is about all of them."""
    return f"{names[0]}, and {len(names) - 1} others" if len(names) > 4 else "; ".join(names)


def _of(some: Sequence[Any], all_: Sequence[Any]) -> str:
    if len(some) == len(all_):
        return "all numbers" if len(all_) > 1 else "the number"
    return f"{len(some)} of {len(all_)} numbers"
