"""What is proved already, to use it again: decoders, codes, programs, noise models, error rates and rules.

Look here before you write a decoder or a proof of your own::

    from scalerqec import proved

    proved.find("matching decoder for a surface code")
    proved.find("steane", kind="code")
    print(proved.of("Blossom"))

Each entry has the statement as Lean has checked it, for which sizes it holds, and the Python that gives it. The statements about
published papers come with the package, too (``proved.json``). Their proofs are not kept: Lean finds them again from the file that
the entry names.
"""

from __future__ import annotations

import ast
import inspect
import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from difflib import get_close_matches
from fractions import Fraction
from functools import cache
from importlib import import_module
from pathlib import Path
from typing import Any

from . import decoders
from ._drawn import Drawn
from .language import hoare
from .language.shown import Text

KINDS = ("decoder", "code", "program", "noise", "rate", "curve", "paper", "form", "rule")
"""What an entry can be. ``rate`` is an error rate of one circuit, ``curve`` of a family for every p, ``paper`` a theorem about
published numbers, and ``form`` a general form of theorem, with which a case of your own is proved."""
PAPERS = Path(__file__).with_name("proved.json")
"""The theorems about published papers. ``reproductions/catalogue.py`` writes this file from the records."""
SOURCE = "https://github.com/yezhuoyang/ScaLERQEC/blob/main/"
_SAME = {
    "mwpm": "minimum weight matching",
    "pymatching": "minimum weight matching",
    "bposd": "bp osd ordered statistics",
    "steane": "color 3",
    "bb": "bicycle",
    "gross": "bicycle 144 12 12",
    "qldpc": "bicycle product",
    "ldpc": "bicycle product",
    "rotated": "surface",
    "bell": "bellpairs",
    "threshold": "every p",
    "postselection": "post selection",
    "postselected": "post selection",
    "msd": "distillation",
}
"""Other words for the same thing."""
_SMALL = (
    "a all an and any are as at be by can everything for from have how i in is it me my of on one or that the there this to use want what "
    "which with proof proofs prove proved theorem theorems lean please find logical"
)
_COMMON = frozenset(_SMALL.split())
_WANTED = {
    "decoder": "decoder",
    "decoders": "decoder",
    "pymatching": "decoder",
    "mwpm": "decoder",
    "code": "code",
    "codes": "code",
    "rule": "rule",
    "rules": "rule",
    "round": "program",
    "noise": "noise",
    "model": "noise",
    "models": "noise",
    "circuit": "program",
    "own": "form",
    "form": "form",
    "extraction": "program",
    "rate": "rate curve paper",
    "rates": "rate curve paper",
}
"""Words that say what is wanted, more than what it is about."""
_FIRST = {"paper": 0.8, "program": 0.9}
"""What the library has comes first, if it fits as well as something from a paper."""


@dataclass(frozen=True)
class Entry(Drawn):
    """Something that is proved. `diagram` draws a decoder, a code, a program or a noise model.

    Attributes:
        kind: One of `KINDS`.
        name: Its name.
        about: What it is, in a sentence.
        says: The statement that Lean has checked.
        covers: For which sizes, circuits or numbers it holds.
        use: The Python that gives it, or the file that has it.
        status: Which Lean has checked it, and when.
    """

    kind: str
    name: str
    about: str
    says: str
    covers: str
    use: str
    status: str = ""

    @property
    def text(self) -> Text:
        """All of it."""
        rows = [
            ("holds for", self.covers),
            ("use", self.use),
            ("checked", self.status),
        ]
        lines = [f"{self.kind} {self.name}: {self.about}", "", self.says, ""]
        lines += [f"{name:9}  {what}" for name, what in rows if what]
        return Text("\n".join(lines))

    def __str__(self) -> str:
        return str(self.text)

    def _repr_html_(self) -> str:
        return self.text._repr_html_()

    def load(self) -> Any:
        """The decoder, code, program or noise model itself.

        Raises:
            ValueError: If the entry is a statement about something else, or stands in a file of the repository. `use` names it.
        """
        kinds = "decoder", "code", "program", "noise"
        if self.kind not in kinds or not self.use.startswith("from "):
            raise ValueError(
                f"{self.name} ({self.kind}) can't be loaded by its name. See {self.use}"
            )
        names, of = dict[str, Any](), None

        def value(node: ast.expr) -> Any:
            match node:
                case ast.Name(name):
                    return names[name]
                case ast.Attribute(inner, name):
                    return getattr(value(inner), name)
                case ast.Call(function, args):
                    return value(function)(*map(ast.literal_eval, args))
            raise ValueError(f"{self.use} is no Python that gives {self.name}")

        for line in ast.parse(self.use).body:
            if isinstance(line, ast.ImportFrom):
                (name,) = (x.name for x in line.names)
                names[name] = of = getattr(import_module(f"{line.module}"), name)
            elif isinstance(line, ast.Expr):
                of = value(line.value)
        return of

    def to_dict(self) -> dict[str, str]:
        """The same for JSON."""
        return {name: str(getattr(self, name)) for name in self.__dataclass_fields__}


class Found(Sequence[Entry]):
    """Entries, the most suitable one first. ``print`` shows a line for each, and one for several about the same.

    Attributes:
        unknown: The words that no entry has.
    """

    def __init__(self, entries: Iterable[Entry], unknown: Iterable[str] = ()) -> None:
        self._entries, self.unknown = tuple(entries), tuple(unknown)

    def __getitem__(self, i: Any) -> Any:
        return Found(self._entries[i]) if isinstance(i, slice) else self._entries[i]

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def text(self) -> Text:
        """A line for each entry, and one for several about the same."""
        nothing = [f"Nothing here is about {' or '.join(map(repr, self.unknown))}."] * bool(
            self.unknown
        )
        if not self._entries:
            return Text("\n".join(nothing or ["Nothing like this is proved yet."]))
        same = dict[tuple[str, str, str], list[str]]()
        for x in self._entries:
            same.setdefault((x.kind, x.about, x.use), []).append(x.name)
        lines = []
        for (kind, about, use), names in same.items():
            lines += [
                f"{kind} {', '.join(names)}",
                f"    {about}",
                *([f"    {use}"] if use else []),
            ]
        return Text(
            "\n".join([*lines, "", *nothing, "print(proved.of(name)) shows the statement."])
        )

    def __repr__(self) -> str:
        return str(self.text)


def find(what: str = "", kind: str | None = None, most: int = 8) -> Found:
    """What is proved that has to do with these words.

    Args:
        what: Words, such as ``"union find"``, ``"[[72,12,6]]"`` or ``"surface code every p"``. Without them, all entries.
        kind: Only entries of this kind, one of `KINDS`.
        most: At most so many different lines, if there are words.
    """
    if kind is not None and kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}, not {kind!r}")
    entries = [x for x in every() if kind in (None, x.kind)]
    words = [w for w in dict.fromkeys(_words(what)) if w not in _COMMON]
    if not words:
        return Found(entries)
    wanted = {k for w in words for k in _WANTED.get(w, "").split()}
    unknown = [
        w
        for w in _plain(what).split()
        if set(_words(w)) - _COMMON and not any(map(_known, _words(w)))
    ]
    scores = [
        sum(_rare(w) * _fit(w, x) for w in words if w not in _WANTED)
        * _FIRST.get(x.kind, 1.0)
        * (1.5 if x.kind in wanted else 1.0)
        * (
            1 - 0.01 * len(_bags(x)[0] - set(words))
        )  # of two that fit, the one with the simpler name
        for x in entries
    ]
    if not any(scores):
        return Found([x for x in entries if x.kind in wanted] if not unknown else (), unknown)
    best = max(scores)
    good = sorted((-s, i) for i, s in enumerate(scores) if s > best / 2)
    found, abouts = list[Entry](), set[str]()
    for x in (entries[i] for _, i in good):
        if x.about in abouts or len(abouts) < most:
            abouts.add(x.about)
            found.append(x)
    return Found(found, unknown)


def of(name: str) -> Entry:
    """The entry with this name."""
    same = [x for x in every() if x.name == name] or [
        x for x in every() if x.name.lower() == name.lower()
    ]
    if same:
        return same[0]
    near = get_close_matches(name, [x.name for x in every()], n=3)
    more = f" Perhaps {' or '.join(near)}?" if near else ""
    raise KeyError(f"nothing with the name {name!r} is proved yet.{more}")


@cache
def every() -> tuple[Entry, ...]:
    """All entries."""
    return (
        *_decoders(),
        *_library(),
        *_noises(),
        *_curves(),
        *_rates(),
        *_papers(),
        *_forms(),
        *_rules(),
    )


def _plain(text: str) -> str:
    """Small letters and digits, without the signs above letters."""
    text = text.replace("⟦", "[[").replace("⟧", "]]")
    return re.sub("union[ -]find", "unionfind", unicodedata.normalize("NFKD", text).lower())


def _words(text: str) -> list[str]:
    """The words of a text, those with capital letters inside also in parts: UnionFind is union and find."""
    parted = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    words = re.findall(r"[a-z]+|\d+(?:\.\d+)?", _plain(parted))
    words += re.findall(r"[a-z]+", _plain(text)) if parted != text else []
    return [w for word in words for w in [word, *_SAME.get(word, "").split()]]


@cache
def _bags(entry: Entry) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    return (
        frozenset(_words(entry.name)),
        frozenset(_words(f"{entry.about} {entry.covers}")),
        frozenset(_words(entry.says)),
    )


def _fit(word: str, entry: Entry) -> float:
    """How well a word fits: in the name best, then in the sentence about it, then in the statement."""
    for bag, worth in zip(_bags(entry), (3.0, 2.0, 0.5)):
        if word in bag:
            return worth
        if len(word) > 3 and any(
            x.startswith(word) or word.startswith(x) for x in bag if len(x) > 3
        ):
            return worth * 0.7
    return 0.0


@cache
def _seen() -> Counter[str]:
    """In how many entries each word is."""
    return Counter(w for x in every() for w in frozenset().union(*_bags(x)))


def _rare(word: str) -> float:
    """How much a word says: more if few entries have it."""
    return math.log((1 + len(every())) / (1 + _seen()[word]))


def _known(word: str) -> bool:
    """Whether an entry has this word, or a longer or shorter form of it."""
    return any(_fit(word, x) for x in every())


def _first(text: str | None) -> str:
    """The first sentence of a comment."""
    line = " ".join((text or "").split("\n\n")[0].replace("``", "").replace("-- ", "").split())
    line = re.sub(r":? ?written/\w+\.decoder", "", re.sub(r":\w+:`~?([^`]*)`", r"\1", line))
    return line.split(". ")[0].rstrip(".")


def _day(record: Any) -> str:
    lean, day = record.get("lean", ""), record.get("day", "")
    return f"Lean {lean.lstrip('v')}" + (f", {day}" if day else "")


_DECODERS = {
    "blossom": "every graph whose errors flip one or two detectors. There is an answer if at most 64 fired, or 1024 with most=1024",
    "union_find": "every graph whose errors flip one or two detectors",
    "matching": "every circuit that suits matching: each answer is checked by the proved program",
    "two_passes": "every circuit whose errors Stim splits into parts for matching",
    "search": "every circuit, also if an error flips many detectors",
    "fewest": "every graph, also if an error flips many detectors; there is an answer for a few errors",
    "elimination": "every graph, also if an error flips many detectors",
    "one_turn": "every graph, also if an error flips many detectors",
    "one_turn_sweep": "every graph, also if an error flips many detectors",
    "bp_osd": "every graph. Only that it ends is proved, not how good its answer is",
    "lightest": "every graph with few detectors: the table has 2^detectors rows",
    "likeliest": "every graph with few detectors: the table has 2^(detectors + observables) rows",
}


def _decoders() -> list[Entry]:
    """The decoders with a specification, from their functions."""
    status = _day(
        json.loads(Path(__file__).with_name("written").joinpath("proofs.json").read_text("utf-8"))
    )
    found = []
    for name, covers in _DECODERS.items():
        make = getattr(decoders, name)
        made = make()
        says = "\n".join(["⊨ " + str(made.promises[0]), *(f"  {p}" for p in made.promises[1:])])
        about = _first(inspect.getdoc(make))
        found.append(
            Entry(
                "decoder",
                made.name,
                about,
                says,
                covers,
                f"from scalerqec import decoders; decoders.{name}()",
                status,
            )
        )
    return found


_CODES = {
    "Surface": "the rotated surface code of distance d",
    "SurfaceRectangle": "the rotated surface code on a rows and b columns",
    "StabilityPatch": "a patch without a logical qubit, for stability experiments",
    "XZZX": "the rotated surface code with checks XZZX",
    "Toric": "the toric code of distance d, with two logical qubits",
    "ToricRectangle": "the toric code on a times b places",
    "Planar": "the unrotated surface code of distance d",
    "PlanarRectangle": "the unrotated surface code on a rows and b columns",
    "Color": "the triangular color code 6.6.6. Color(3) is the seven-qubit code of Steane",
    "Iceberg": "2m logical qubits with distance 2, for error detection",
    "Qubits": "k qubits without a check, for the outer place of Outer ∘ Inner",
    "ParityY": "one check, Y on all qubits, for the outer place of Outer ∘ Inner",
    "SurfacePatches": "k blocks of the rotated surface code side by side",
    "YokedSurface": "surface code patches with two yokes, a concatenated code of distance 2d",
    "YokedSurfaceY": "surface code patches with one yoke of Ȳ",
}


def _library() -> list[Entry]:
    """The codes and rounds that every program can use, with the sizes whose proofs are recorded."""
    from .logicalq import Code, _recorded, library, rounds  # noqa: F401  rounds adds the rounds to the library

    records = json.loads(Path(library.__file__).with_name("proofs.json").read_text("utf-8"))
    sizes, day = _recorded._families(records["names"]), _day(records)
    found = []
    for name, what in library.LIBRARY.items():
        code = isinstance(what, Code)
        some = f"the sizes {_recorded._sizes(sizes[name])}" if name in sizes else ""
        covers = some and f"{some} without Lean here, and every other size when Lean has checked it"
        if not code:
            of = re.sub(r"Round(?:H|CZ)?$", "", name)
            how = {"H": ", with H and CZ", "CZ": ", with CZ alone"}.get(
                name.partition("Round")[2], ""
            )
            about = f"a round of all checks{how}: {_CODES[of]}"
        else:
            about = _CODES[name]
        module = "logicalq" if code else "logicalq.rounds"
        use = f"from scalerqec.{module} import {name}"
        kind = "code" if code else "program"
        found.append(
            Entry(
                kind,
                name,
                about,
                str(what.spec),
                covers or "each size when Lean has checked it",
                use,
                day,
            )
        )
    return found


def _noises() -> list[Entry]:
    """The noise models that many papers share."""
    from .logicalq import library, noises

    records = json.loads(Path(library.__file__).with_name("proofs.json").read_text("utf-8"))
    found = []
    for name in noises.__all__:
        model = getattr(noises, name)
        found.append(
            Entry(
                "noise",
                name,
                (model.__doc__ or "").rstrip("."),
                str(model).partition(" ≔")[0],
                f"every circuit, and {model.proof.status.partition('every circuit and ')[2].partition(' recorded')[0]}",
                f"from scalerqec.logicalq.noises import {name}",
                _day(records),
            )
        )
    return found


def _curves() -> list[Entry]:
    """The memories with one theorem for every p."""
    from .certify import _curves as curves
    from .certify import every_surface_memory
    from .QEC import noisemodel

    found = []
    for (d, weights), x in curves._records().items():
        call = (
            f"surface_memory({d})"
            if weights == "uneven"
            else f"surface_memory({d}, weights={weights!r})"
        )
        found.append(
            Entry(
                "curve",
                call,
                f"both ends of the error rate of the rotated surface code with distance {d} under circuit noise SD6, for every p",
                str(x),
                f"every p up to {x.limit}, and 1 to {curves.MOST_ROUNDS} rounds",
                f"from scalerqec.certify import surface_memory; {call}.at(1e-4, rounds={d})",
                f"Lean {x.lean}, {x.day}",
            )
        )
    for model in ("", "SI1000NoiseModel"):
        every = every_surface_memory(*([getattr(noisemodel, model)] if model else []))
        name = f"every_surface_memory({model})"
        found.append(
            Entry(
                "curve",
                name,
                f"both ends of the error rate of the rotated surface code under circuit noise {every.noise.name}, one theorem for every distance",
                str(every),
                f"every odd distance, every number of rounds, and every p up to {every.limit}",
                f"from scalerqec.certify import every_surface_memory; {f'from scalerqec import {model}; ' if model else ''}{name}.at(1e-4, distance=25)",
                f"Lean {every.lean}, {every.day}",
            )
        )
    return found


def _rates() -> list[Entry]:
    """The circuits with a recorded error rate."""
    from .certify import _rates as rates

    records = json.loads(Path(rates.__file__).with_name("records.json").read_text("utf-8"))
    found = []
    for of in records["circuits"].values():
        what, ends = of["about"], of["ends"]
        says = "\n".join(
            f"ℙ[ the sign of {what['operator']} is another one than the decoder says ] {end['sign']} "
            f"{rates.digits(Fraction(end['value']), end['sign'])} for the decoders: {end['decoders']}"
            for end in ends
        )
        found.append(
            Entry(
                "rate",
                of["name"],
                f"the error rate of {what['operator']}, noise {what['noise']}: {what['circuit']}",
                says,
                "this circuit",
                "from scalerqec.certify import error_rate; error_rate(circuit, decoder)",
                _day({"lean": records["lean"], "day": max(end["day"] for end in ends)}),
            )
        )
    return found


def _papers() -> list[Entry]:
    """The theorems about published numbers, the programs of these papers, and the bicycle codes, whose text takes long to write."""
    return [
        Entry(
            x["kind"],
            x["name"],
            x["about"],
            x["says"],
            x["covers"],
            x["use"].replace("reproductions/", f"{SOURCE}reproductions/"),
            _day(x),
        )
        for x in json.loads(PAPERS.read_text("utf-8"))
    ]


def _forms() -> list[Entry]:
    """The general forms of theorems."""
    from .claims.schemes import FORMS

    return [Entry("form", name, *what) for name, what in FORMS.items()]


def _rules() -> list[Entry]:
    """The rules of the logic."""
    from .logicalq import _code_view

    found = []
    for rule in (*hoare.RULES, *_code_view.RULES):
        use = f'from scalerqec.language import hoare; hoare.TABLE["{rule.name}"]'
        languages = {
            "LogicalQ": "programs with qubits",
            "DecoderIR": "decoders",
            "ℙ": "error rates",
        }
        covers = " and ".join(languages[k] for k in rule.kinds)
        in_table = rule.name in hoare.TABLE
        covers = covers if in_table else "codes"
        found.append(
            Entry("rule", rule.name, _first(rule.says), rule.text, covers, use if in_table else "")
        )
    return found


__all__ = ["KINDS", "Entry", "Found", "every", "find", "of"]
