"""One file for Lean with all layers of a proved number: the code, the program, the decoder, the noise, the rate, and the links between them.

The file of a theorem has the program with its specification, the decoder and the noise, and the theorem is about these by name. It has only the operators of the
code. That the code is ⟦n, k, d⟧ with this X̄ and Z̄ has a proof of its own, and here a theorem says that both are about the same operators.
"""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Protocol, TypeAlias, runtime_checkable

from ...logicalq import Code
from ..theorems import Theorem
from .curved import At, Curved
from .kept import Kept
from .kept_exactly import KeptExactly
from .near import Near
from .ranged import Ranged, RangedAt
from .rated import KeptAt, Rated
from .share import Often, Point
from .ties import Ties
from .walked import Walked


@runtime_checkable
class Own(Protocol):
    """A statement that writes its whole file itself."""

    @property
    def name(self) -> str:
        """The name of the theorem."""

    def whole(self, code: Code) -> str:
        """The file for Lean with all layers."""


Stated: TypeAlias = (
    Theorem
    | Near
    | At
    | RangedAt
    | Often
    | Point
    | Ties
    | Kept
    | KeptAt
    | KeptExactly
    | Own
    | Code
)
"""Every kind of statement."""

LINK = """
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

CHECKED = """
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

UNIT = """
namespace LogicalQ.Paper
/-- **The unit of the paper**: it prints 1 − ((1 + (1 − 2·P)^(1/«rounds»))/2)^«copies» for the probability P of a failure in «rounds» rounds, the rate at which any of «copies» copies fails
in one round. The formula is increasing, so both ends of P give both ends of this number. -/
def InUnit : Prop := ∀ P : ℝ, «low» ≤ P → P ≤ «high» →
  «a» ≤ 1 - ((1 + (1 - 2 * P) ^ (1 / «rounds» : ℝ)) / 2) ^ «copies» ∧ 1 - ((1 + (1 - 2 * P) ^ (1 / «rounds» : ℝ)) / 2) ^ «copies» ≤ «b»
theorem unit : InUnit := fun P low high => by
  have pos : (0 : ℝ) ≤ 1 - 2 * P := by linarith [(by norm_num : («high» : ℝ) ≤ 1 / 2)]
  obtain ⟨t, t₀, root, is⟩ : ∃ t : ℝ, 0 ≤ t ∧ t ^ «rounds» = 1 - 2 * P ∧ (1 - 2 * P) ^ (1 / «rounds» : ℝ) = t :=
    ⟨_, Real.rpow_nonneg pos _, by rw [← Real.rpow_natCast, ← Real.rpow_mul pos]; norm_num, rfl⟩
  rw [is]
  have small : t ≤ 1 - 2 * «less» := le_of_pow_le_pow_left₀ (n := «rounds») (by norm_num) (by norm_num) (root.trans_le (by norm_num; linarith))
  have large : 1 - 2 * «more» ≤ t := le_of_pow_le_pow_left₀ (n := «rounds») (by norm_num) t₀ (le_of_le_of_eq (by norm_num; linarith) root.symm)
  have up := pow_le_pow_left₀ (by linarith) (by linarith : (1 + t) / 2 ≤ 1 - «less») «copies»
  have down := pow_le_pow_left₀ (by norm_num) (by linarith : 1 - «more» ≤ (1 + t) / 2) «copies»
  norm_num at up down ⊢
  constructor <;> linarith
end LogicalQ.Paper
"""


def _unit(of: Near) -> str:
    """The theorem about the unit of the paper."""
    text = UNIT
    values: dict[str, Fraction | int] = {
        "low": of.low,
        "high": of.high,
        "a": of.printed[0],
        "b": of.printed[1],
        "less": of.round_[0],
        "more": of.round_[1],
        "rounds": of.rounds,
        "copies": of.copies or 1,
    }
    for name, value in values.items():
        text = text.replace(f"«{name}»", _fraction(value))
    return text


def _fraction(x: Fraction | int) -> str:
    return str(x) if x == int(x) else f"({x})".replace("/", " / ")


def linked(link: str, theorem: str, name: str) -> str:
    """The last theorem, for this one. A file can have several about the same assertion: one about the rate, one about the rate for every such decoder, and each other one
    for so many errors. Then all of them stand in it.
    """
    kinds = r"^theorem (\w+) : assertion\.(HoldsForFewest \d+|HoldsGiven \w+) :="
    found = re.findall(kinds, theorem, re.MULTILINE)
    if not found:
        return link.replace("NAME", name)
    says = [
        f"Stated.assertion.{says.replace('HoldsGiven ', 'HoldsGiven Stated.')}" for _, says in found
    ]
    names = [f"Stated.{one}" for one, _ in found]
    if re.search(rf"^theorem {name} : assertion\.Holds :=", theorem, re.MULTILINE):
        says, names = ["Stated.assertion.Holds", *says], [f"Stated.{name}", *names]
    link = link.replace("Stated.assertion.Holds", " ∧ ".join(says))
    return link.replace("Stated.NAME", ", ".join(names))


def whole(of: Stated, code: Code) -> str:
    """The text for Lean. `code` is the only code of the theorem."""
    if isinstance(of, (At, RangedAt, Point, KeptAt)):
        return whole(of.of, code)
    if isinstance(of, Code):
        return str(of.proof.lean)
    if isinstance(of, Own):
        return of.whole(code)
    if isinstance(of, Kept):
        theorem, link = of.lean, CHECKED
        for name, head in zip(("first", "last"), of.heads, strict=True):
            link = link.replace(f"«{name}»", head)
        if isinstance(of, Rated):
            # the theorem for every p, and those for the published ones
            some = list(of.points.values())
            says = ["Stated.assertion.Holds", *(x for one in some for x in one.says)]
            names = [f"Stated.{of.name}", *(x for one in some for x in one.names)]
            link = link.replace("Stated.assertion.Holds", " ∧\n    ".join(says))
            link = link.replace("Stated.NAME", ", ".join(names))
            theorem += of.more
    else:
        theorem, link = (
            (of.lean, MEMORY)
            if isinstance(of, Near)
            else (
                of.lean if isinstance(of, (Ties, KeptExactly, Often)) else str(of.proof.lean),
                LINK,
            )
        )
    if isinstance(of, Near):
        link = link.replace("Stated.assertion.Holds", of.claim)
    if isinstance(of, KeptExactly) and of.figure:
        link = link.replace(
            "Stated.assertion.Holds :=", "Stated.assertion.Holds ∧ Stated.Density :="
        )
        link = link.replace("Stated.NAME⟩", "Stated.NAME, Stated.density⟩")
    if isinstance(of, Often):
        # the theorem for every p, and those for the published ones
        names = [one.name for one in of.points.values()]
        says = ["Stated.assertion.Holds", *(f"Stated.at_{name}.Holds" for name in names)]
        link = link.replace("Stated.assertion.Holds", " ∧ ".join(says))
        link = link.replace("Stated.NAME", ", ".join(f"Stated.{x}" for x in ("NAME", *names)))
    if isinstance(of, Ranged):
        # the theorem for every p, and those for the published ones
        ranged = list(of.points.values())
        says = [of.claim, *(x for one in ranged for x in one.says)]
        names = [f"Stated.{of.name}", *(x for one in ranged for x in one.names)]
        link = link.replace(of.claim, " ∧\n    ".join(says))
        link = link.replace("Stated.NAME", ", ".join(names))
    layer, unit = str(code.proof.lean), ""
    if isinstance(of, Curved):
        # the theorem for every p, and those for the published ones
        points = list(of.points.values())
        says = ["Stated.assertion.HoldsForRange Stated.assertion.range"]
        says += [x for one in points for x in one.says]
        names = [f"Stated.{of.name}", *(x for one in points for x in one.names)]
        link = link.replace("Stated.assertion.Holds", " ∧\n    ".join(says))
        link = link.replace("Stated.NAME", ", ".join(names))
        theorem += of.more
        if of.copies is not None:
            layer = "import LogicalQ.PerRound\n" + layer
    elif isinstance(of, Near) and of.copies is not None:
        layer = "import Mathlib.Analysis.SpecialFunctions.Pow.Real\n" + layer
        unit = _unit(of)
        link = link.replace("Stated.assertion.Holds :=", "Stated.assertion.Holds ∧ InUnit :=")
        link = link.replace("Stated.NAME⟩", "Stated.NAME, unit⟩")
    if "def code2 " in theorem:
        raise ValueError("this theorem is about several codes")
    imports = sorted(
        {x for text in (layer, theorem) for x in re.findall(r"^import .+$", text, re.MULTILINE)}
    )
    layer, theorem = (
        re.sub(r"^import .+\n", "", text, flags=re.MULTILINE) for text in (layer, theorem)
    )
    for word in ("namespace", "end"):
        layer = layer.replace(f"{word} LogicalQ.Checked", f"{word} LogicalQ.Paper")
    more = of.more if isinstance(of, Walked) else ""
    return (
        "\n".join(imports) + "\n" + layer + theorem + unit + linked(link, theorem, of.name) + more
    )
