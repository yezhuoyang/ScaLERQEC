"""What all general forms of theorems have, so that a new one is a single class.

A form is a statement about a program with noise. It finds its own numbers and writes them for Lean, and Lean finds them again. It has

* `name`, `spec` (the statement as people read it) and `what` it is about, such as ``ℙ[ c ≠ L ]``,
* both ends, `low` and `high`, and `decoders`: for which ones it holds,
* `lean`: the program, the noise, the decoder and the rate as a text for Lean, with a theorem `name`,
* `link`, one of the texts below: how the proof of the code is joined to it.

`whole` puts all layers into one file. Its last theorem says that the code meets its specification, that the program meets its own, and `claims`.

A theorem about every p is an `EveryP`. It can have theorems about single values of p in the same file, and each of them is an `AtP`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from typing import Any, ClassVar

from ...logicalq import Code
from ..derived import Read, read_back

HOLDS = "Stated.assertion.Holds"
"""Where the statement of a form stands in a link."""

ONE_PROGRAM = """
namespace LogicalQ.Paper
/-- The program is about the code above. -/
theorem same_code : rows = Checked.code1 := rfl
/-- **All layers**: the code meets its specification, and the program on this code has its own, and the rate. -/
theorem layers : (listed.words _ = Checked.code1.words ∧ ∀ c ∈ spec, code.Has c) ∧ Checked.program.Meets Checked.spec ∧ Stated.assertion.Holds :=
  ⟨⟨same_code ▸ rows_right, meets⟩, Checked.meets, Stated.NAME⟩
#print axioms layers
end LogicalQ.Paper
"""

MEMORY = """
namespace LogicalQ.Paper
/-- The three parts of the memory, its start, its round and its end, are about the code above. -/
theorem same_code : rows = Checked.Start.code1 ∧ rows = Checked.Round.code1 ∧ rows = Checked.End.code1 := ⟨rfl, rfl, rfl⟩
/-- **All layers**: the code meets its specification, and the memory on this code has its own for every number of rounds, and the rate. -/
theorem layers : (listed.words _ = Checked.Round.code1.words ∧ ∀ c ∈ spec, code.Has c) ∧
    (∀ n, 0 < n → (Checked.memory.program n).Meets (Checked.memory.spec n)) ∧ Stated.assertion.Holds :=
  ⟨⟨same_code.2.1 ▸ rows_right, meets⟩, Checked.meets, Stated.NAME⟩
#print axioms layers
end LogicalQ.Paper
"""

THEN_CHECKS = """
namespace LogicalQ.Paper
/-- Both programs are about the code above. -/
theorem same_code : rows = Checked.«first».code1 ∧ rows = Checked.«last».code1 := ⟨rfl, rfl⟩
/-- **All layers**: the code meets its specification, the program and the perfect checks have their own, and both numbers: how often a shot is kept, and the rate. -/
theorem layers : (listed.words _ = Checked.«first».code1.words ∧ ∀ c ∈ spec, code.Has c) ∧ Checked.«first».program.Meets Checked.«first».spec ∧
    Checked.«last».program.Meets Checked.«last».spec ∧ Stated.assertion.Holds :=
  ⟨⟨same_code.1 ▸ rows_right, meets⟩, Checked.«first».meets, Checked.«last».meets, Stated.NAME⟩
#print axioms layers
end LogicalQ.Paper
"""


class Form:
    """A general form of theorem. The module says what a new one has to have."""

    name: str
    p: Any
    searches: ClassVar[bool] = False
    """Whether the file needs a search, and the statement does not. See `record_text`."""
    upper: ClassVar[bool] = True
    """Whether there is an upper end. If not, `high` is 1."""
    joint: ClassVar[str] = " ∧ "
    """What stands between two of the `claims`."""

    @property
    def file(self) -> str:
        """The name of its record."""
        return self.name

    @property
    def large(self) -> bool:
        """Whether Lean checks the file in parts, see `parts.py`. One run would need too much memory."""
        return False

    @property
    def small_parts(self) -> bool:
        """Whether the rate is cut into parts, too, and not only what other theorems can use."""
        return True

    @property
    def spec(self) -> str:
        """The statement as people read it. Lean compares this text with the one that it writes itself."""
        raise NotImplementedError

    @property
    def what(self) -> str:
        """What both ends are about."""
        return "ℙ[E]"

    @property
    def decoders(self) -> str:
        """The decoders that it is about, in words. Empty if there is none."""
        return ""

    @property
    def low(self) -> Fraction:
        """The lower end."""
        raise NotImplementedError

    @property
    def high(self) -> Fraction:
        """The upper end."""
        raise NotImplementedError

    @property
    def printed(self) -> tuple[Fraction, Fraction]:
        """Both ends in the unit of the paper."""
        return self.low, self.high

    @property
    def often(self) -> tuple[Fraction, Fraction] | None:
        """Both ends of how often a shot is kept, if only some shots count."""
        return None

    @property
    def how(self) -> str:
        """How the two numbers follow, in words."""
        return f"at p = {self.p}"

    @property
    def formula(self) -> str:
        """The statement in one line, without its parts."""
        low, high = map(float, self.printed)
        return f"{low:.6e} ≤ {self.what} ≤ {high:.6e} at p = {self.p}"

    # The file

    @property
    def lean(self) -> str:
        """The program, the noise, the decoder and the rate for Lean."""
        raise NotImplementedError

    @property
    def derived(self) -> str:
        """The part of `lean` with the derivation, which a page shows."""
        return self.lean

    @property
    def read(self) -> Read:
        """The derivation line by line. The strings are those that Lean compares with what it prints."""
        return read_back(self.derived)

    @property
    def spelled(self) -> Sequence[str]:
        """What the names in the statement mean, line by line, if the file does not say it."""
        return ()

    @property
    def after(self) -> Sequence[str]:
        """What follows from the theorem by arithmetic, line by line."""
        return ()

    @property
    def link(self) -> str:
        """The last part of the file: `ONE_PROGRAM`, `MEMORY`, or `THEN_CHECKS`."""
        return ONE_PROGRAM

    @property
    def more(self) -> str:
        """Theorems after `lean`."""
        return ""

    @property
    def others(self) -> Sequence[Code]:
        """The other codes of the program, such as those of its ancillas."""
        return ()

    @property
    def needs(self) -> Sequence[str]:
        """Modules that the file imports, and that neither the proof of the code nor `lean` names."""
        return ()

    @property
    def files(self) -> Mapping[str, str]:
        """Files with tables that Lean reads, by their names."""
        return {}

    @property
    def claims(self) -> list[str]:
        """The statements of the last theorem about the rate, for Lean."""
        return [HOLDS]

    @property
    def proofs(self) -> list[str]:
        """The names of the proofs of `claims`."""
        return [f"Stated.{self.name}"]

    def whole(self, code: Code) -> str:
        """The file for Lean with all layers. `code` is the code of the statement, and `others` has more of them."""
        return self._with(code, self.lean + self.more, self.files)

    def record_text(self, code: Code) -> str:
        """What a record of Lean's answer is about: the whole file. A form that needs a long search for its tables has only the programs and the statements here, with all
        numbers in them. So nothing is searched when a record is read.
        """
        return self.whole(code)

    def _with(self, code: Code, theorem: str, files: Mapping[str, str]) -> str:
        link = self.link.replace(HOLDS, self.joint.join(self.claims))
        link = link.replace("Stated.NAME", ", ".join(self.proofs))
        return joined(code, theorem, link, self.needs, files, self.others)


class EveryP(Form):
    """One theorem about every p up to `top`, and theorems about single values of p in the same file."""

    joint = " ∧\n    "
    published: Any
    """The values of p that get a theorem with numbers: by the names of these theorems, unless `points` is written anew."""
    at_one: ClassVar[type[Any]]
    """The class of these theorems."""
    least: Fraction = Fraction(0)
    """The smallest p."""

    @cached_property
    def points(self) -> Mapping[Fraction, AtP]:
        """The theorems with numbers, by the value of p."""
        return {p: self.at_one(name, self, p) for name, p in self.published.items()}

    def single(self, p: Fraction) -> AtP:
        """What this theorem says for one p, as numbers.

        Raises:
            ValueError: If it is not about this p.
        """
        if not (0 < p and self.least <= p <= self.top):
            raise ValueError(
                f"the theorem is about {self.least} ≤ p ≤ {self.top}, and not about {p}"
            )
        return self.points.get(p) or self.at_one("here", self, p)

    @property
    def singles(self) -> list[str]:
        """The theorems about single values of p for Lean, line by line."""
        return [line for one in self.points.values() for line in one.rows]

    @property
    def top(self) -> Fraction:
        """The largest p."""
        found: Fraction = self.p
        return found

    @property
    def formula(self) -> str:
        """What it says for the largest p, in one line. A form whose formulas in p are short writes them here."""
        return self.single(self.top).formula

    @property
    def claim(self) -> str:
        """The statement about every p, for Lean."""
        return HOLDS

    @property
    def claims(self) -> list[str]:
        """The statement about every p, and those about the single ones."""
        return [self.claim, *(x for one in self.points.values() for x in one.claims)]

    @property
    def proofs(self) -> list[str]:
        """Their names."""
        return [f"Stated.{self.name}", *(x for one in self.points.values() for x in one.proofs)]


@dataclass(frozen=True)
class AtP(Form):
    """A theorem about one p, with numbers as its ends. It follows from the one about every p, and stands in the same file.

    Attributes:
        name: The name of the theorem.
        of: The theorem about every p.
        p: This value.
    """

    name: str
    of: Any
    p: Fraction

    @property
    def rows(self) -> list[str]:
        """The theorem for Lean, line by line. `EveryP.singles` joins them."""
        raise NotImplementedError

    @cached_property
    def ends(self) -> tuple[Fraction, Fraction]:
        """Both ends, rounded outward."""
        raise NotImplementedError

    @property
    def low(self) -> Fraction:
        """The lower end."""
        return self.ends[0]

    @property
    def high(self) -> Fraction:
        """The upper end."""
        return self.ends[1]

    @property
    def what(self) -> str:
        """What both ends are about."""
        return str(self.of.what)

    @property
    def decoders(self) -> str:
        """The decoders that it is about."""
        return str(self.of.decoders)

    @property
    def large(self) -> bool:
        """Whether Lean checks the file in parts."""
        return bool(self.of.large)

    @property
    def small_parts(self) -> bool:
        """Whether the rate is cut into parts, too."""
        return self.of.small_parts

    @property
    def how(self) -> str:
        """How the two numbers follow, in words."""
        return f"at p = {self.p}, from the theorem for all p ≤ {self.of.top}"

    @property
    def claims(self) -> list[str]:
        """The statement, and with another unit a second one."""
        return [f"Stated.at_{self.name}.Holds"]

    @property
    def lean(self) -> str:
        """The file of the theorem about every p, which has this one, too."""
        return str(self.of.lean)

    def whole(self, code: Code) -> str:
        """The same file with all layers."""
        return str(self.of.whole(code))

    def record_text(self, code: Code) -> str:
        """The same record."""
        return str(self.of.record_text(code))


def space(code: Code) -> str:
    """The name of another code of a statement: the word before its numbers."""
    return code.sheet.name.partition("(")[0]


def joined(
    code: Code,
    theorem: str,
    link: str,
    needs: Sequence[str] = (),
    files: Mapping[str, str] = {},
    others: Sequence[Code] = (),
) -> str:
    """One text for Lean: the imports, the proof of the code, the theorem, what joins them, and the tables that Lean reads. The proofs of other codes stand behind the first one."""
    if not others and "def code2 " in theorem:
        raise ValueError("this theorem is about several codes")
    layers = []
    for x in (code, *others):
        text = str(x.proof.lean)
        more = "" if x is code else f".{space(x)}"
        for word in ("namespace", "end"):
            text = text.replace(f"{word} LogicalQ.Checked", f"{word} LogicalQ.Paper{more}")
        layers.append(text)
    # a code whose operators are given by a table has another name for them
    (words,) = re.findall(r"^theorem rows_right : (.+) \d+ = rows\.words", layers[0], re.MULTILINE)
    link = link.replace("(listed.words _ =", f"({words} _ =")
    imports = {f"import {x}" for x in needs}
    for text in (*layers, theorem):
        imports |= {*re.findall(r"^import .+$", text, re.MULTILINE)}
    *layers, theorem = (
        re.sub(r"^import .+\n", "", text, flags=re.MULTILINE) for text in (*layers, theorem)
    )
    tables = "".join(f"-- file {name}\n{text}" for name, text in files.items())
    return "\n".join(sorted(imports)) + "\n" + "".join(layers) + theorem + link + tables
