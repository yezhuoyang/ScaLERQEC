"""What Lean proves about decoders from a text, and about BP+OSD, which is one program with tables too.

:func:`source` is the text for a decoder, for every graph, and :class:`CircuitProof` is about the decoder for one circuit. The
theorems are in ``Tabled.lean`` and ``Settled.lean``:

* the machine code stops for every syndrome with the answer of the program, and for decoders from a text it is known after how
  many instructions;
* the text of a decoder means this program, and Lean prints the text again;
* the promises about the answer ``c`` hold for every graph, if the text has the invariants for them;
* Lean's kernel can run the program, about 40,000 instructions in a second. So the answers for some syndromes are theorems, also those
  for all sets of few errors of one circuit. This is how a promise without a derivation is checked. It is no proof about the program.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from functools import cached_property

import numpy as np

from . import decoder_ir as ir
from . import decoder_names as names
from . import decoder_proof, decoder_tree
from . import decoder_tree as tree
from .certified import CompiledBpOsd, CompiledDecoder, digest
from .corrects import Corrects, is_list
from .decoder_language import WrittenDecoder, WrittenProgram, power
from .decoder_library import LIBRARY
from .decoder_tree import Value, parts
from .language.shown import Text
from .promised import count, packed, try_few
from .promises import AFTER, BEFORE, Promise
from .specified import EACH_GRAPH, AboutDecoders

KERNEL_STEPS = 5_000_000
"""How many instructions the kernel runs at most. It needs about two minutes for them."""
_PART = 300_000  # instructions in one theorem
_MOST_SETS = 2_000_000  # sets of errors that the engine tries
_MANY = 4000  # words in a table that is written as one list
_PIECE = 500  # numbers or edges in one list
_LARGE = 5000  # edges of a graph for which the tables are not written out
_HEAD = """import DecoderProof.Settled
import DecoderProof.Meant
import DecoderProof.LoadQuick
set_option autoImplicit false
set_option Elab.async false
set_option maxRecDepth 100000
open DecoderProof DecoderProof.IR DecoderProof.Load
"""
LARGE = 300
"""With more edges than this, the lists ``g.near[d]`` stand in the text if a condition speaks of them, and Lean checks them
(``TablesQuick.lean``) and does not search for them. They also stand there if there are more words than `_MANY` in the memory."""
RAN = "Checked by running the program for each of them, in Lean's kernel: this is no proof about the program"
"""What is said about a promise that has no derivation, for one circuit."""
Claims = dict[str, str]
"""What theorems say, in words, by their names."""


def answers(decoder: CompiledDecoder, det: np.ndarray) -> tuple[list[int], np.ndarray]:
    """What the C++ engine finds for packed syndromes: the answers as numbers, where ``2^32`` is
    none, and how many instructions each one takes.
    """
    found, verdict, steps = decoder._run(det, 1)
    rows = (int.from_bytes(row.tobytes(), "little") for row in found)
    return [ir.SIZE if none else row for row, none in zip(rows, verdict, strict=True)], steps


# ---------------------------------------------------------------- the program in Lean


def _stops(steps: str, theorem: str, before: str, L: str = "program") -> str:
    """The statement that a program stops, with a bound ``steps`` or without one."""
    return (
        f"theorem {theorem} {before}(s : Nat) :\n"
        f"    ∃ {'' if steps else 'k '}c, Machine.run {L}.whole.words ({L}.image s).length {steps or 'k'} "
        f"(Machine.boot ({L}.image s)) = some c ∧\n"
        f"      (c.reg 1 = 1 ∧ {L}.decoder s = some (c.reg 24) ∨ c.reg 1 = 0 ∧ {L}.decoder s = none)"
    )


def source(written: WrittenDecoder) -> str:
    """What Lean checks about the program of a decoder from a text, for every graph."""
    return _whole(*_every_graph(written))


def _whole(text: str, claims: Claims) -> str:
    """The text for Lean. At its end stand the axioms of each theorem."""
    more = (
        "import DecoderProof.UnionFind\n"
        if "corrects_half" in claims and "gives_lightest" not in claims
        else ""
    )
    more += (
        "import DecoderProof.Corrected\n"
        if "corrects_errors" in claims or "  conditions written" in text
        else ""
    )
    more += "import DecoderProof.Blossom\n" if "gives_lightest" in claims else ""
    more += "import DecoderProof.Uniform\n" if "program_alike" in text else ""
    more += "import DecoderProof.Sized\n" if "Named.sized_of" in text else ""
    more += "import DecoderProof.TablesQuick\n" if "theorem nears_right" in text else ""
    more += "".join(
        f"import DecoderProof.{x.lean}\n" for x in LIBRARY if f"Named.{x.lean}.text" in text
    )
    return "\n".join([f"{more}{_HEAD}{text}", *(f"#print axioms {c}" for c in claims), ""])


def _every_graph(written: WrittenDecoder) -> tuple[str, Claims]:
    """The program of a decoder from a text, and what is true for every graph."""
    pace = written.pace
    words = f"{written.name}, compiled to RV32IM, stops for every graph and every syndrome"
    limit = f"{pace.turn} * two tables {written.TURNS} + {pace.first}"
    paces = sum((4 * n + mark) << 32 * h for h, (n, mark) in enumerate(pace.list))
    said = (
        f"{words}, with the answer of the program or without one if it has none. The limit for the "
        f"steps is {pace.turn} for each turn of its loops, and {pace.first} others"
    )
    explained, more = _explained(written)
    corrected, right = _corrected(written)
    derived, certain = _derived(written)
    matched, best = _matched(written)
    shipped, others = _by_hand(written)
    named = f"def text : Named.Cmd :=\n{names.lean(written.named)}"
    if written.derivation is not None:
        named = f"def text : Named.Proof :=\n{decoder_proof.lean(written.derivation)}"
    of = ".cmd" * (written.derivation is not None)
    text = f"""
/-- The text of {written.name}, node by node. -/
def written : Named.Meant.Decoder := {decoder_tree.lean(written.tree)}

-- This is the text.
#guard written.text = "{written.tree}"

/-- The program {written.name} with a number for each name, and with the invariants of its loops if something is proved with them. -/
{named}

/-- The places for its names: what the cells at the start of the memory are for, the arrays, and the variables. -/
def plan : Named.Plan := {names.lean_plan(written.plan)}

/-- It is what the text means. -/
theorem text_named : written.named = some (text{of}.plain, plan.arrays) := by decide +kernel

/-- The program {written.name} in DecoderIR. -/
def source : Stmt :=
{ir.lean(written.ir)}

/-- It is the program with names, with these places. -/
theorem source_named : Named.Compiles plan text{of} 0 source := by constructor <;> decide +kernel

/-- The program with a memory. The first two numbers in it say how many turns its loops may take together. -/
def with_tables (tables : List Nat) (detectors : Nat) : Tabled :=
  ⟨source, {written.addresses}, {written.TURNS}, {written.TOTAL}, tables, detectors⟩

theorem source_sound (tables : List Nat) (detectors : Nat) : (with_tables tables detectors).sound = true := by
  have h : (with_tables [] 0).sound = true := by decide +kernel
  exact h

/-- How many instructions follow each one, up to the end or the next turn, and what is known there about the turns that are left. -/
def paces : Paces := 0x{paces:x}

theorem paces_right : paces.paced {pace.turn} ((with_tables [] 0).whole.instructions.drop 2) 2 = true := by
  decide +kernel

/-- {said}. -/
{_stops(f"({limit})", "program_always", "(tables : List Nat) (detectors : Nat) (h : (with_tables tables detectors).sized = true) ", "(with_tables tables detectors)")} :=
  Tabled.in_time (source_sound tables detectors) h paces {pace.turn} paces_right (by decide +kernel) rfl s

/-- `total`, and the limit for the steps, in the words of `Promises.lean`. -/
theorem promises (tables : List Nat) (detectors : Nat) (h : (with_tables tables detectors).sized = true) :
    (with_tables tables detectors).promising.Total detectors ∧ (with_tables tables detectors).Stops ({limit}) :=
  ⟨Tabled.always (source_sound tables detectors) h detectors, fun s => (program_always tables detectors h s).imp fun _ c => c.1⟩

/-- This is its machine code. The compiler is proved. -/
theorem machine : (with_tables [] 0).whole.words = [{", ".join(map(str, written.code.tolist()))}] := by decide +kernel
{explained}{corrected}{derived}{shipped}{matched}"""
    return text, {
        "text_named": f"the text of {written.name} means the program that is proved here",
        "source_named": f"the names in {written.name} have registers and addresses, and the program does the same with them",
        "program_always": said,
        "promises": f"{written.name} ⊨ total, with this limit, as `Promises.lean` defines it",
        "machine": f"the machine code of {written.name} is what the proved compiler makes",
        **more,
        **right,
        **certain,
        **others,
        **best,
    }


def _by_hand(written: WrittenDecoder) -> tuple[str, Claims]:
    """The promises of a program whose derivation is in the library, for every graph."""
    proved = {p: x for p in written.promises if (x := written.theorem(p)) is not None}
    if written.by_hand is None or not proved:
        return "", {}
    program = written.by_hand.term
    tables = "(with_tables (Named.tables plan B turns) B.detectors)"
    text = f"""
/-- This is the program of `DecoderProof/{written.by_hand.lean}.lean`: `source` is what becomes of it. There its derivation is, with the rules of Hoare logic. -/
theorem same_source : Named.Compiles plan {program}.cmd 0 source := by constructor <;> decide +kernel

/-- How many turns the limits of its loops allow together. -/
def most : Named.Size := ({program}.cmd.turning).getD (.num 0)

theorem same_turns : {program}.cmd.turning = some most := by decide +kernel
"""
    claims = {}
    for p, x in proved.items():
        name, said = f"proved_{p.name}", f"{written.name} ⊨ {p}, for every graph"
        head = f"theorem {name} {{B : Named.Board}} [B.Good] {{turns : Nat}}"
        if not p.errors:
            text += f"""
/-- {said}. -/
{head} (h : {tables}.sized = true) :
    {tables}.promising.{x.says} :=
  {x.name} same_source {x.premises} (source_sound _ _) h
"""
        else:
            says, part = _parts(written, p)
            place = written.promises.index(p)
            text += f"""{says}
/-- {said}, if its loops may take as many turns as they need. -/
{head} (enough : most.val B ≤ turns) (h : {tables}.sized = true) :
    {tables}.promising.{x.says} B.graph (written.corrected {place} B) := by
  intro T few
  exact {x.name} same_source {x.premises} same_turns enough (source_sound _ _) h T (condition_{p.name}.1 few){part}
"""
        claims[name] = said
    return text, claims


def _parts(written: WrittenDecoder, p: Promise) -> tuple[str, str]:
    """The condition of a promise about errors, as one about the errors and one about the graph. And which of the two parts
    is what a theorem needs, as ".1", ".2" or "" for both.
    """
    errors, fits = _condition(Corrects(p, written.graph_name))
    text = f"""
/-- What the condition of this promise says about the errors, and what about the graph. -/
def Errors_{p.name} ({"B" if "B." in errors else "_"} : Named.Board) ({"T" if " T" in errors else "_"} : Choice) : Prop := {errors}
def Fits_{p.name} ({"B" if "B." in fits else "_"} : Named.Board) : Prop := {fits}
instance {{B : Named.Board}} : Decidable (Fits_{p.name} B) := by unfold Fits_{p.name}; infer_instance

/-- This is the condition in the text, node by node: see `Value.holds` in `Meant.lean`. -/
theorem condition_{p.name} {{B : Named.Board}} {{T : Choice}} : written.corrected {written.promises.index(p)} B T ↔ Errors_{p.name} B T ∧ Fits_{p.name} B := by
  conditions written Errors_{p.name} Fits_{p.name}
"""
    return text, ".2" if errors == "True" else ".1" if fits == "True" else ""


def _explained(written: WrittenDecoder) -> tuple[str, Claims]:
    """The proof of ``explains`` for every graph, if the text has one."""
    if written.derivation is None:
        return "", {}
    promise = next(p for p in written.promises if p.name == "explains" and not p.assumed)
    said = f"{written.name} ⊨ {promise}, for every graph, as `Promises.lean` defines it"
    text = f"""
/-- What a part of the derivation leaves alone is not read after it. -/
theorem text_framed : text.framed (some [.var 0]) = true := by decide +kernel

/-- Each invariant is true at the start of its loop, stays true in every turn, and is enough at the end. -/
theorem text_right (B : Named.Board) [B.Good] (s : Nat) (_ : s < 2 ^ B.detectors) :
    text.needs B false (Named.start s) (Named.Explained B s) ∧ text.pre B false (Named.start s) (Named.Explained B s) (Named.start s) := by
  turns text
  all_goals settle {written.correction}

/-- {said}. -/
theorem explains {{B : Named.Board}} [B.Good] {{turns : Nat}} (h : (with_tables (Named.tables plan B turns) B.detectors).sized = true) :
    (with_tables (Named.tables plan B turns) B.detectors).promising.Explains B.graph B.detectors :=
  Named.explains source_named text_framed text_right (source_sound _ _) h
"""
    return text, {"explains": said}


def _corrected(written: WrittenDecoder) -> tuple[str, Claims]:
    """The proof of ``∀ T, 2·weight(T) < g.distance: { s = ∂T } ↦ { c = L(T) }`` for every graph, if there is one."""
    if written.half is None:
        return "", {}
    assert written.promised is not None
    said = f"{written.name} ⊨ {written.half}, for every graph"
    place = written.promises.index(written.half)
    tables = "(with_tables (Named.tables plan B (limit B)) B.detectors)"
    text = f"""
/-- How many turns its loops may take for a graph: what their limits allow together, but not more than the promised steps do. -/
def limit : Named.Board → Nat :=
  Named.limit
    {names.lean_size(written.turning)}
    (some {names.lean_size(written.promised)}) {written.pace.turn} {written.pace.first}

/-- What the condition of this promise says. It is read from the text, node by node: see `Value.holds` in `Meant.lean`. -/
theorem corrected {{B : Named.Board}} {{T : Choice}} : written.corrected {place} B T ↔ Named.UnionFind.Few B T := by
  simp only [Named.Meant.Decoder.corrected, written, List.getElem?_cons_succ, List.getElem?_cons_zero, Named.Meant.Value.holds, Named.Meant.Value.number?]
  simp [Named.UnionFind.Few, Named.Meant.property, Named.Size.val, and_assoc]

/-- {said}. -/
theorem corrects_half {{B : Named.Board}} [B.Good] (h : {tables}.sized = true) :
    {tables}.promising.Right B.graph (written.corrected {place} B) := by
  have compiled := source_named
  rw [show text.cmd = Named.UnionFind.cmd by decide +kernel] at compiled
  exact fun T few => Named.UnionFind.corrects compiled (by decide) (by decide) (by decide) (source_sound _ _) h T (corrected.1 few)
"""
    return text, {"corrects_half": said}


def _matched(written: WrittenDecoder) -> tuple[str, Claims]:
    """For the program of ``blossom()``: every answer is a lightest one, and when there is an answer."""
    if not written.limits:
        return "", {}
    name, (most, long) = written.name, written.limits
    claims = {
        "gives_lightest": f"{name} ⊨ lightest, for every graph whose edges have at most two detectors, as `Promises.lean` defines it",
        "gives_answer": f"{name} has an answer if at most {most} detectors fired and the errors that happened weigh less than {power(long)} together, if "
        "its loops may take as many turns as their limits allow",
        "corrects_half": f"in this case the answer of {name} is right if the errors weigh less than half of the distance",
    }
    tables = "(with_tables (Named.tables plan B turns) B.detectors)"
    given = (
        "[B.Good] {turns : Nat} (pairs : B.Pairs)",
        f"(h : {tables}.sized = true)",
    )
    enough = "(enough : most.val B ≤ turns)"
    usual = most == 64  # `Blossom.lean` has these limits
    limits = f"""
/-- What the program has room for: at most {most} nodes, and paths that are shorter than {power(long)}. -/
instance limits : Named.Limits := ⟨{most}, {long}, by decide, by decide, by decide, by decide⟩
"""
    text = f"""{limits * (not usual)}
/-- The program with names is the one in `BlossomText.lean`, and two of its arrays stand in the memory where the proof looks for them. -/
theorem planned : Named.Blossom.Planned plan source := by
  have compiled := source_named
  rw [show text.cmd = Named.Blossom.cmd by decide +kernel] at compiled
  exact ⟨compiled, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel⟩

/-- How many turns the limits of its loops allow together. -/
def most : Named.Size := (Named.Blossom.cmd.turning).getD (.num 0)

theorem same_turns : Named.Blossom.cmd.turning = some most := by decide +kernel

/-- {claims["gives_lightest"]}. -/
theorem gives_lightest {{B : Named.Board}} {given[0]} {given[1]} :
    {tables}.promising.Lightest B.graph B.detectors :=
  Named.Blossom.lightest planned pairs (source_sound _ _) h

/-- {claims["gives_answer"]}. -/
theorem gives_answer {{B : Named.Board}} {given[0]} {enough} {given[1]} :
    {tables}.promising.Answered B.graph (Named.Blossom.Few B) :=
  Named.Blossom.answered planned pairs same_turns enough (source_sound _ _) h

/-- {claims["corrects_half"]}. -/
theorem corrects_half {{B : Named.Board}} {given[0]} {enough} {given[1]} :
    {tables}.promising.Right B.graph fun T => B.graph.BelowDistance (2 * B.graph.weight T) ∧ Named.Blossom.Few B T :=
  Named.Blossom.corrects planned pairs same_turns enough (source_sound _ _) h
"""
    if written.derivation is None and written.right is None:
        text = text.replace("text.cmd", "text")
    for p in written.promises:
        if p.errors and written.matches(p):
            says, part = _parts(written, p)
            what, proof = {
                "answers": ("Answered", "gives_answer pairs enough h"),
                "corrects": ("Right", "corrects_half pairs enough h"),
            }[p.name]
            name = f"proved_{p.name}"
            claims[name] = (
                f"{written.name} ⊨ {p}, for every graph whose edges have at most two detectors, if its loops may take as many turns "
                "as they need"
            )
            text += f"""{says}
/-- {claims[name]}. -/
theorem {name} {{B : Named.Board}} {given[0]} {enough} {given[1]} :
    {tables}.promising.{what} B.graph (written.corrected {written.promises.index(p)} B) :=
  fun T few => {proof} T (condition_{p.name}.1 few){part}
"""
    return text, claims


def _condition(which: Corrects) -> tuple[str, str]:
    """The condition ``φ`` in ``∀ T, φ: …`` for Lean: what it says of the errors ``T``, and what of the graph ``B``."""
    numbers = {
        "edges": "B.graph.length",
        "detectors": "B.detectors",
        "observables": "B.observables",
    }

    def number(e: Value, names: dict[str, str]) -> str:
        if isinstance(e, tree.Number):
            return str(e.value)
        if isinstance(e, tree.Name):
            return names[e.text]
        if isinstance(e, tree.Power):
            return f"{number(e.of, names)} ^ {e.to}"
        if isinstance(e, tree.Binary):
            a, b = number(e.left, names), number(e.right, names)
            if e.sign == "=":
                return f"(if {a} = {b} then 1 else 0)"
            return f"({a} {'*' if e.sign == '·' else e.sign} {b})"
        if isinstance(e, tree.Item):
            return f"(T {number(e.at, names)}).toNat"
        if isinstance(e, tree.Weight):
            return "B.graph.weight T"
        if isinstance(e, tree.Length):
            if isinstance(e.of, tree.Flipped):
                return "B.fired T"
            return (
                "B.graph.count T"
                if isinstance(e.of, tree.Name)
                else f"{numbered(e.of, names)}.length"
            )
        assert isinstance(e, tree.Field)
        return numbers[e.what] if e.at is None else numbered(e, names)

    def numbered(e: Value, names: dict[str, str]) -> str:
        """An entry of a table, or a list."""
        if isinstance(e, tree.Braces):
            return f"[{', '.join(number(x, names) for x in e.of)}]"
        assert isinstance(e, tree.Field) and e.at is not None
        return f"(B.{e.what} {number(e.at, names)})"

    def says(e: Value, names: dict[str, str]) -> str:
        if isinstance(e, tree.Big):
            assert isinstance(e.over, tree.Below)
            x = f"x{len(names)}"
            first, end = number(e.over.first, names), number(e.over.end, names)
            within = {**names, e.over.name: x}
            start = "" if first == "0" else f"{first} ≤ {x} → "
            return f"(∀ {x} < {end}, {start}{' ∧ '.join(says(p, within) for p in parts(e.of))})"
        assert isinstance(e, tree.Binary)
        if is_list(e.left):
            same = f"{numbered(e.left, names)} ≐ {numbered(e.right, names)}"
            return same if e.sign == "=" else f"¬ {same}"
        if e.right == tree.Field(which.graph, "distance"):
            return f"B.graph.BelowDistance ({number(e.left, names)})"
        return f"{number(e.left, names)} {e.sign} {number(e.right, names)}"

    about = which.about
    errors = [says(p, {}) for p in parts(which.promise.number) if p not in about]
    return " ∧ ".join(errors) or "True", " ∧ ".join(says(p, {}) for p in about) or "True"


def _derived(written: WrittenDecoder) -> tuple[str, Claims]:
    """The proof of ``∀ T, φ: { s = ∂T } ↦ { c = L(T) }`` for every graph, if the invariants speak of the errors ``T``."""
    if written.right is None:
        return "", {}
    which = next(w for w in written.corrects if w.promise == written.certain)
    said = f"{written.name} ⊨ {which.promise}, for every graph"
    place = written.promises.index(which.promise)
    errors, fits = _condition(which)
    needed = decoder_proof.turns(written.named)
    takes = (
        "0"
        if needed is None
        else f"({names.lean_fact(needed)} : Named.Term).val B (Named.start 0) (Named.start 0)"
    )
    tables = "(with_tables (Named.tables plan B turns) B.detectors)"
    text = f"""
/-- The program {written.name} with the invariants for {which.promise.errors}, the errors that have happened. -/
def errors_text : Named.Proof :=
{decoder_proof.lean(written.right)}

/-- It is the same program: `source` is what becomes of it. -/
theorem errors_source : Named.Compiles plan errors_text.cmd 0 source := by constructor <;> decide +kernel

/-- What the promise says about the errors, and what about the graph. -/
def Errors (B : Named.Board) (T : Choice) : Prop := {errors}
def Fits (B : Named.Board) : Prop := {fits}
instance {{B : Named.Board}} : Decidable (Fits B) := by unfold Fits; infer_instance

/-- This is the condition in the text, node by node: see `Value.holds` in `Meant.lean`. -/
theorem condition {{B : Named.Board}} {{T : Choice}} : written.corrected {place} B T ↔ Errors B T ∧ Fits B := by
  conditions written Errors Fits

/-- How many turns the loops take. -/
def needed (B : Named.Board) : Nat := {takes}

set_option maxHeartbeats 4000000 in
/-- **The derivation**: each invariant is true at the start of its loop, stays true in every turn, and is enough at the end. -/
theorem errors_right (B : Named.Board) [B.Good] (T : Choice) (turns : Nat) (few : Errors B T) (fits : Fits B) (left : needed B ≤ turns)
    (word : turns < IR.size) :
    errors_text.needs B true (Named.given (B.graph.syndrome T) T turns) (fun σ => σ.var 0 = B.graph.observables T) ∧
    errors_text.pre B true (Named.given (B.graph.syndrome T) T turns) (fun σ => σ.var 0 = B.graph.observables T) (Named.start (B.graph.syndrome T) turns) := by
  unfold Errors at few
  unfold Fits at fits
  unfold needed at left
  derived errors_text B T few fits left

/-- {said}, if its loops may take as many turns as they need. -/
theorem corrects_errors {{B : Named.Board}} [B.Good] {{turns : Nat}} (left : needed B ≤ turns) (word : needed B < IR.size)
    (h : {tables}.sized = true) :
    {tables}.promising.Right B.graph (written.corrected {place} B) :=
  Named.corrected errors_source (by decide +kernel) (by decide +kernel)
    (fun B _ T turns few left word => errors_right B T turns (condition.1 few).1 (condition.1 few).2 left word) left word (source_sound _ _) h
"""
    return text, {"corrects_errors": said}


def _about(program: WrittenProgram) -> tuple[str, Claims]:
    """The tables of a decoder from a text are those of its graph, and so what is proved for every graph
    is true for this one.
    """
    g, name = program.graph, program.written.name
    turns = program.written.turns(g)
    claims, text = {}, ""
    shipped = [p for p in program.written.promises if program.written.theorem(p) is not None]
    long = len(g.edges) <= _LARGE and len(program._tables) > _MANY
    asks = len(g.edges) > LARGE and any(p.errors for p in shipped)
    proved = program.written.derivation is not None or program.written.right is not None
    if len(g.edges) <= _LARGE:
        said = f"the tables of {name} are those of the graph with these {len(g.edges)} edges"
        claims["program_tables"] = said
    if len(g.edges) <= _LARGE and not long:
        text = f"""{_board(g)}
/-- {said}. -/
theorem program_tables : (program : Tabled) = with_tables (Named.tables plan board {turns}) board.detectors := by
  have same : Named.tables plan board {turns} = (program : Tabled).tables := by decide +kernel
  rw [same]; rfl
"""
        if proved or shipped or program.written.matched:
            text += _GOOD
    quick = "rw [Named.Size.val_quick nears_right nears_size]; "
    need = fits = ""
    if asks:
        need = quick
        fits = "try simp only [Named.Board.near_is nears_right]; "
        text += "" if long else _nears(g)
    if program.written.derivation is not None:
        said = f"every answer of {name} for this circuit belongs to a set of these edges that flips the detectors that fired"
        claims["program_explains"] = said
        text += f"""
/-- {said}. -/
theorem program_explains : (program : Tabled).promising.Explains board.graph board.detectors := by
  have sized := program_sized
  rw [program_tables] at sized ⊢
  exact explains sized
"""
    half = program.written.half
    if half is not None and not Corrects(half, program.written.graph_name).false(g):
        said = f"{name} ⊨ {half}, for the {len(g.edges)} edges of this circuit"
        claims["program_corrects_half"] = said
        text += f"""
/-- {said}. -/
theorem program_corrects_half : (program : Tabled).promising.Right board.graph fun T => board.graph.BelowDistance (2 * board.graph.weight T) := by
  have sized := program_sized
  rw [program_tables, show {turns} = limit board by decide +kernel] at sized ⊢
  exact fun T far => corrects_half sized T (corrected.2 (Named.UnionFind.few_of far (by decide +kernel) (by decide +kernel)))
"""
    if program.written.matched:
        said = f"every answer of {name} for this circuit belongs to a lightest set of these edges with this syndrome"
        claims["program_lightest"] = said
        text += f"""
theorem program_pairs : board.Pairs := Named.Blossom.pairs (by decide +kernel)

/-- {said}. -/
theorem program_lightest : (program : Tabled).promising.Lightest board.graph board.detectors := by
  have sized := program_sized
  rw [program_tables] at sized ⊢
  exact gives_lightest program_pairs sized
"""
    if program.written.matched and program.written.enough(g):
        most, reach = program.written.limits or (0, 0)
        said = f"{name} has an answer for this circuit if at most {most} detectors fired and the errors weigh less than {power(reach)} together"
        below = "in this case its answer is right if the errors in this circuit weigh less than half of the distance"
        claims |= {"program_answers": said, "program_corrects_half": below}
        direct = "rw [Named.Size.val_direct]; " if len(g.edges) > _LARGE else ""
        text += f"""
theorem program_enough : most.val board ≤ {turns} := by {direct or quick * long}decide +kernel

/-- {said}. -/
theorem program_answers : (program : Tabled).promising.Answered board.graph (Named.Blossom.Few board) := by
  have sized := program_sized
  rw [program_tables] at sized ⊢
  exact gives_answer program_pairs program_enough sized

/-- {below}. -/
theorem program_corrects_half : (program : Tabled).promising.Right board.graph fun T =>
    board.graph.BelowDistance (2 * board.graph.weight T) ∧ Named.Blossom.Few board T := by
  have sized := program_sized
  rw [program_tables] at sized ⊢
  exact corrects_half program_pairs program_enough sized
"""
    if (alike := program.written.alike(g)) is not None:
        w, k = alike
        said = f"no other set of errors with this syndrome has fewer errors than the one behind an answer of {name}, since each of the {len(g.edges)} edges weighs {w}"
        few = f"{name} has an answer for this circuit after at most {k} errors"
        claims |= {"program_fewest": said, "program_few": few}
        text += f"""
theorem program_alike : board.graph.Uniform {w} := by decide +kernel

/-- {said}. -/
theorem program_fewest : (program : Tabled).promising.Fewest board.graph board.detectors :=
  program_lightest.fewest program_alike (by decide)

/-- {few}. -/
theorem program_few : (program : Tabled).promising.Answered board.graph fun T => board.graph.count T ≤ {k} :=
  program_answers.mono fun _ => Named.Blossom.few_of_count (by decide +kernel) program_alike (by decide) (by decide)
"""
    for p in shipped:
        x = program.written.theorem(p)
        assert x is not None
        name, said = (
            f"program_{p.name}",
            f"{program.written.name} ⊨ {p}, for the {len(g.edges)} edges of this circuit",
        )
        if not p.errors:
            says, proof = x.says.replace("B.", "board."), f"proved_{p.name} sized"
            says = says.replace("B.graph.length", "board.graph.length")
        elif not program.written.enough(g) or Corrects(p, program.written.graph_name).false(g):
            continue
        else:
            says = f"{x.says} board.graph (Errors_{p.name} board)"
            about = f"unfold Fits_{p.name}; {fits}" if fits else ""
            proof = f"fun T few => proved_{p.name} (by {need}decide +kernel) sized T (condition_{p.name}.2 ⟨few, by {about}decide +kernel⟩)"
        claims[name] = said
        text += f"""
/-- {said}. -/
theorem {name} : (program : Tabled).promising.{says} := by
  have sized := program_sized
  rw [program_tables] at sized ⊢
  exact {proof}
"""
        if p.name == "first":
            said = f"so no other set of errors with this syndrome has fewer errors than the one behind an answer of {program.written.name}"
            claims["program_fewest"] = said
            text += f"""
/-- {said}. -/
theorem program_fewest : (program : Tabled).promising.Fewest board.graph board.detectors := program_first.fewest
"""
    certain = program.written.certain
    if program.written.right is None or certain is None:
        return text, claims
    which = Corrects(certain, program.written.graph_name)
    if not which.false(g) and program.written.enough(g):
        few, about = which.few, "; ".join(map(str, which.about))
        fits = (
            f"this graph is as {name} asks for: {about}" if about else f"{name} takes every graph"
        )
        said = f"{name} ⊨ {certain.shown(few)}, for the {len(g.edges)} edges of this circuit"
        claims |= {"program_fits": fits, "program_corrects": said}
        text += f"""
/-- A fact about the graph, not about the program: {fits}. -/
theorem program_fits : Fits board := by decide +kernel

/-- {said}. -/
theorem program_corrects : (program : Tabled).promising.Right board.graph (Errors board) := by
  have sized := program_sized
  rw [program_tables] at sized ⊢
  exact fun T few => corrects_errors (by decide +kernel) (by decide +kernel) sized T (condition.2 ⟨few, program_fits⟩)
"""
    return text, claims


def _pieces(name: str, kind: str, items: Sequence[object], last: str = "[]") -> tuple[str, str]:
    """A long list for Lean: definitions of its parts, and the list with all of them and the ``last``. Lean cannot read it in one piece."""
    parts = [items[i : i + _PIECE] for i in range(0, len(items), _PIECE)]
    text = "".join(
        f"\ndef {name}_{i} : List {kind} := [{', '.join(map(str, part))}]"
        for i, part in enumerate(parts)
    )
    return text, "".join(f"{name}_{i} ++ (" for i in range(len(parts))) + last + ")" * len(parts)


_GOOD = """
instance : board.Good := ⟨by decide +kernel, by decide +kernel⟩
"""


def _board(g: names.Graph) -> str:
    """``board``: the graph."""
    parts, edges = "", names.lean_edges(g)
    all_ = f"[{', '.join(edges)}]"
    if len(edges) > _PIECE:
        parts, all_ = _pieces("edges", "Edge", edges)
    return f"""{parts}
/-- The graph: for each edge its weight, its detectors and its observables, and how many of them there are. -/
def board : Named.Board := ⟨{all_}, {g.detectors}, {g.observables}⟩
"""


def _nears(g: names.Graph) -> str:
    """``nears``: the lists of the edges at each detector. Lean checks them, which is faster than a search for them."""
    near: list[list[int]] = [[] for _ in range(g.detectors)]
    for e, (ends, _, _) in enumerate(g.edges):
        for d in ends:
            near[d].append(e)
    return f"""
/-- The edges at each detector. -/
def nears : List (List Nat) := [{", ".join(map(str, near))}]

theorem nears_right : board.nearOk nears = true := by decide +kernel
theorem nears_size : nears.length = board.detectors := by decide +kernel
"""


def _loaded(program: WrittenProgram) -> str:
    """``program``: the decoder with its tables for this circuit. A long row of zeros, for the arrays, is not written out. For a
    large graph the tables are those that the theorems are about, as a function of the graph.
    """
    g, detectors = program.graph, program.graph.detectors
    turns = program.written.turns(g)
    if len(g.edges) > _LARGE:
        return f"""{_board(g)}{_GOOD}
/-- The program with the tables of this graph. -/
def program : Tabled := with_tables (Named.tables plan board {turns}) board.detectors

theorem program_tables : (program : Tabled) = with_tables (Named.tables plan board {turns}) board.detectors := rfl

theorem program_sized : program.sized = true := Named.sized_of (M := plan) (p := source) (by decide +kernel) Named.Board.Good.inside
"""
    words = program._tables.tolist()
    used = len(words) - next((n for n, w in enumerate(reversed(words)) if w), len(words))
    text, all_, zeros = "", str(words), f"List.replicate {len(words) - used} 0"
    if len(words) > _MANY:
        text, all_ = _pieces("words", "Nat", words[:used])
        return f"""{text}{_board(g)}{_GOOD}{_nears(g)}
/-- The numbers in the memory, up to the last one that is not 0. -/
def words : List Nat := {all_}

/-- The program with the tables for this circuit. -/
def program : Tabled := with_tables (words ++ {zeros}) {detectors}

/-- These are the tables of the graph. -/
theorem program_tables : (program : Tabled) = with_tables (Named.tables plan board {turns}) board.detectors := by
  have same : Named.tables plan board {turns} = words ++ {zeros} :=
    Named.tables_quick nears_right nears_size (by decide +kernel)
  rw [same]; rfl

theorem program_sized : program.sized = true := by
  rw [program_tables]; exact Named.sized_of (M := plan) (p := source) (by decide +kernel) Named.Board.Good.inside
"""
    if len(words) - used >= _PIECE:
        text, all_ = _pieces("words", "Nat", words[:used], zeros)
        all_ = f"({all_})"
    return f"""{text}
/-- The program with the tables for this circuit. -/
def program : Tabled := with_tables {all_} {detectors}

theorem program_sized : program.sized = true := by decide +kernel
"""


def _one_circuit(decoder: CompiledDecoder) -> tuple[str, Claims]:
    """The decoder for one circuit as ``program`` in Lean, with what is proved about its machine code for every syndrome."""
    if isinstance(decoder, CompiledBpOsd):
        said = (
            "BP+OSD, compiled to RV32IM, stops for every syndrome, with the answer of the program or "
            "without one if it has none"
        )
        text = f"""
/-- BP+OSD for this circuit: the whole numbers with which it computes. -/
def bposd : BpOsd.Model := {decoder.model.text()}

/-- BP+OSD as a program in DecoderIR, with its tables. -/
def program : Tabled := bposd.loaded

theorem program_sound : program.sound = true := bposd.sound

theorem program_sized : program.sized = true := by decide +kernel

/-- {said}. -/
{_stops("", "program_runs", "")} :=
  Tabled.runs program_sound program_sized s
"""
        claims = {"program_runs": said}
    elif isinstance(decoder, WrittenProgram):
        written, g = decoder.written, decoder.graph
        text, claims = _every_graph(written)
        most = written.steps(g)
        said = f"{written.name} for this circuit stops after at most {most} instructions for every syndrome"
        text += f"""{_loaded(decoder)}
theorem program_sound : program.sound = true := source_sound _ _

/-- {said}. -/
{_stops(str(most), "program_in_time", "")} :=
  Tabled.in_time program_sound program_sized paces {written.pace.turn} paces_right (by decide +kernel) (by decide +kernel) s
"""
        claims["program_in_time"] = said
        about, more = _about(decoder)
        text, claims = text + about, {**claims, **more}
    else:
        raise TypeError(f"{decoder.name} is no program that Lean knows")
    return text, claims


def _answers(decoder: CompiledDecoder, rows: Sequence[tuple[int, int]], steps: np.ndarray) -> str:
    """The kernel runs ``program``, and this proves ``answers_right``: for each pair of a syndrome and a number in ``answers``, the
    program gives this number, where ``2^32`` means that it has no answer.

    Args:
        decoder: The decoder.
        rows: The pairs.
        steps: How many instructions each of them takes.
    """
    text, code = "", "BpOsd.code"
    if not isinstance(decoder, CompiledBpOsd):
        text, code = "\nquick_code program_code : program.whole\n", "program_code"
    tables = decoder._tables.astype("<u4").tobytes()
    text += f"""
/-- The tables as one number, as the kernel uses them. -/
def program_memory : Nat := 0x{int.from_bytes(bytes(8) + tables, "little"):x}

theorem program_memory_right : Nat.beq (Nat.shiftLeft (pack program.tables) 64) program_memory = true := by
  decide +kernel
"""
    part = (np.cumsum(steps) - steps) // _PART
    ends = [*np.flatnonzero(np.diff(part, prepend=-1)).tolist(), len(rows)]
    for k, (start, end) in enumerate(itertools.pairwise(ends)):
        some = ", ".join(f"({s}, {a})" for s, a in rows[start:end])
        text += f"""
def answers_{k} : List (Nat × Nat) := [{some}]

theorem answers_{k}_right : ∀ r ∈ answers_{k}, program.decoder r.1 = Tabled.reading r.2 :=
  Tabled.answers program_sound program_sized {code}_eq program_memory_right (K := {64 + 32 * len(decoder._tables)})
    (by decide +kernel) (by decide +kernel) (by decide +kernel)
"""
    lists, proof = "[]", "nofun"
    for k in reversed(range(len(ends) - 1)):
        lists = f"answers_{k} ++ ({lists})"
        proof = f"List.forall_mem_append.2 ⟨answers_{k}_right, {proof}⟩"
    return f"""{text}
/-- Syndromes, and what the program answers. -/
abbrev answers : List (Nat × Nat) := {lists}

theorem answers_right : ∀ r ∈ answers, program.decoder r.1 = Tabled.reading r.2 :=
  {proof}
"""


class CircuitProof(AboutDecoders):
    """What is proved about a decoder for one circuit: ``decoder(model).proof``.

    * All that is proved for every graph is in it, and that the tables in the memory are those of the graph with these edges. For a
      graph with more than 5,000 edges a note says that this is not proved.
    * ``∀ T, φ: { s = ∂T } ↦ { c = L(T) }`` holds for this graph, if its invariants prove it for every graph: the kernel decides whether this graph is
      as the condition asks. This is a fact about a table, not about the program.
    * without such invariants it is only checked by running the program: the kernel does it for all these sets ``T``, if
      ``kernel_steps`` instructions are enough. Otherwise the C++ engine does it, and a note says so.

    That these edges are the errors of the circuit is computed by Stim, not proved: they are listed in the text for Lean.

    Attributes:
        of: The program with its tables.
        kernel_steps: See above. The kernel runs about 40,000 instructions in a second.
        notes: What is not proved, and why.
    """

    closed = "this is about one program with its tables, and nothing is left open"
    _numbers = " for this circuit"

    def __init__(self, of: CompiledDecoder, kernel_steps: int = KERNEL_STEPS) -> None:
        self.of, self.kernel_steps = of, kernel_steps
        self.notes: list[str] = []

    @cached_property
    def _found(self) -> tuple[str, Claims]:
        """The text without its first and last lines, and what the theorems say.

        Raises:
            PromiseBroken: if the decoder returns something else than ``L(T)`` for one of these sets.
        """
        text, claims = _one_circuit(self.of)
        if isinstance(self.of, WrittenProgram) and len(self.of.graph.edges) > _LARGE:
            self.notes.append(
                "that the tables which run are those of this graph. Lean takes them as a function of the graph, because "
                f"it has more than {_LARGE:,} edges. For smaller ones this is proved, too"
            )
        if isinstance(self.of, WrittenProgram) and (few := self._few(self.of)):
            text, claims = text + few[0], {**claims, **few[1]}
        return text, claims

    @property
    def most(self) -> int | None:
        """The largest number ``t`` for which the promise with a proof says ``∀ T, |T| ≤ t: { s = ∂T } ↦ { c = L(T) }`` for this
        circuit. None if there is no such number.
        """
        if not isinstance(self.of, WrittenProgram) or "program_corrects" not in self.claims:
            return None
        promise = self.of.written.certain
        assert promise is not None
        return Corrects(promise, self.of.written.graph_name).most(self.of.graph)

    @property
    def claims(self) -> Claims:
        """What the theorems say, in words, by their names."""
        return self._found[1]

    @cached_property
    def lean(self) -> Text:
        """What Lean checks: these lines, and nothing else."""
        return Text(_whole(*self._found))

    @property
    def theorems(self) -> int:
        """How many theorems are in this text."""
        return len(self.claims)

    @property
    def gap(self) -> str:
        """Nothing: a promise that is not proved for this circuit is in `notes`."""
        return ""

    def _few(self, built: WrittenProgram) -> tuple[str, Claims] | None:
        """The kernel runs the program for all errors ``T`` of a promise that has no derivation. None if there is no such promise,
        or if it is too much for the kernel. Then `notes` says what is known instead.
        """
        edges = built.graph.edges
        tried = [w for w in built.written.corrects if built.written.way(w.promise) == EACH_GRAPH]
        most = max(
            (w.most(built.graph) or 0 for w in tried if not (w.times or w.fixed)), default=-1
        )
        if most < 0:
            return None
        promise = f"∀ T, |T| ≤ {most}: {BEFORE} ↦ {AFTER}"
        sets = count(len(edges), most)
        if sets > _MOST_SETS:
            self.notes.append(
                f"{promise} is neither proved nor tested: there are {sets} sets of edges"
            )
            return None
        rows = try_few(built.name, built.graph, most, built.attempt)
        steps = answers(built, packed((d for d, _ in rows), built.graph.detectors))[1]
        if (total := int(steps.sum())) > self.kernel_steps:
            self.notes.append(
                f"{promise} is tested, not proved: the C++ engine ran the program for all {sets} sets of edges. Lean's kernel "
                f"can do the same with {total} instructions: CircuitProof(decoder, kernel_steps={total})"
            )
            return None
        said = f"{built.name} ⊨ {promise}, for all {sets} such sets of the {len(edges)} edges of this circuit. {RAN}"
        errors = ", ".join(f"({sum(1 << d for d in ends)}, {flips})" for ends, flips, _ in edges)
        text = f"""{_answers(built, rows, steps)}
/-- The edges: which detectors and which observables each one flips, as bits. -/
def edges : List (Nat × Nat) := [{errors}]

/-- {said}. -/
theorem program_tried : program.corrects edges {most} :=
  Tabled.corrects_of answers_right (by decide +kernel) (by decide +kernel)
"""
        return text, {"program_tried": said}

    @property
    def text(self) -> str:
        """What is proved, one line for each theorem, and what is not."""
        lines = [f"{self.of.name}   {self.status}", ""]
        lines += [f"  {name}: {said}" for name, said in self.claims.items()]
        lines += [f"  Not proved: {note}" for note in self.notes]
        return "\n".join(
            [
                *lines,
                "",
                f"The machine code has the SHA-256 {digest(self.of.code)}. .lean is the text for Lean",
            ]
        )
