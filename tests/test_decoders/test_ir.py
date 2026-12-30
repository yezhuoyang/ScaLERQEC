"""DecoderIR in Python is DecoderIR in Lean: the text, the checks, the compiler and the meaning."""

import random

import numpy as np
import pytest

from scalerqec import decoder_ir as ir
from scalerqec import riscv
from scalerqec.certified import machine_code
from tests.test_decoders.in_lean import compiled

NUMBERS = [0, 1, 2, 31, 32, 511, 512, 2047, 2048, 2049, 4095, 4096, 65535, 65536, 2**31, 2**32 - 1]


def expression(r: random.Random, depth: int) -> ir.Exp:
    kind = r.random()
    if depth == 0 or kind < 0.3:
        number = r.choice([*NUMBERS, r.randrange(2**32)])
        return ir.Var(r.randrange(21)) if r.random() < 0.5 else ir.Num(number)
    if kind < 0.5:
        return ir.At(expression(r, depth - 1))
    parts = (expression(r, depth - 1) for _ in range(2))
    return ir.Op(r.choice(list(ir.OPERATIONS)), *parts)


def block(r: random.Random, depth: int, size: int) -> ir.Block:
    out: list[ir.Stmt] = []
    for _ in range(r.randrange(size + 1)):
        kind = r.random()
        if kind < 0.35:
            out.append(ir.Set(r.randrange(21), expression(r, 3)))
        elif kind < 0.6:
            out.append(ir.Store(expression(r, 3), expression(r, 3)))
        elif kind < 0.7 or depth == 0:
            out.append(ir.Check(expression(r, 3)))
        elif kind < 0.85:
            both = (block(r, depth - 1, size) for _ in range(2))
            out.append(ir.If(expression(r, 2), *both))
        else:
            out.append(ir.Loop(expression(r, 2), block(r, depth - 1, size)))
    return tuple(out)


def some_programs() -> list[ir.Block]:
    """The last one is so long that its jumps need two instructions."""
    r = random.Random(5)
    return [block(r, 3, n) for n in (1, 2, 3, 4, 5, 6) * 3] + [block(r, 2, 40)]


def deep_programs() -> list[ir.Block]:
    """Values that need about as many registers as there are, for all places of a value."""
    out: list[ir.Block] = []
    for last in ir.Var(1), ir.Num(0), ir.Num(4096), ir.At(ir.Var(1)):
        for depth in 6, 7, 8, 9:
            e: ir.Exp = last
            for _ in range(depth):
                e = ir.Op("xor", ir.Var(0), e)
            for s in (
                ir.Set(ir.ANSWER, e),
                ir.Store(ir.Num(9), e),
                ir.Store(ir.Op("and", e, ir.Num(7)), ir.Num(1)),
                ir.If(e, (ir.Set(ir.ANSWER, ir.Num(1)),), ()),
            ):
                out.append((ir.Set(0, ir.Num(12345)), ir.Set(1, ir.Num(9)), s))
    return out


def machine_words(p: ir.Block) -> list[int] | None:
    """The machine code, or None if a value is too deep."""
    try:
        return ir.compile_program(p).tolist()
    except ValueError as error:
        assert "too deep" in str(error)
        return None


def execute(p: ir.Block, memory: list[int], turns: int) -> int | None:
    """What a program means: its answer, or None. After so many turns there is none."""
    x, left = [0] * ir.VARIABLES, turns

    def value(e: ir.Exp) -> int:
        if isinstance(e, ir.Num):
            return e.value
        if isinstance(e, ir.Var):
            return x[e.number]
        if isinstance(e, ir.At):
            place = value(e.address)
            if place >= len(memory):
                raise StopIteration
            return memory[place]
        return ir.value(e.name, value(e.left), value(e.right))

    def run(q: ir.Block) -> None:
        nonlocal left
        for s in q:
            if isinstance(s, ir.Set):
                x[s.variable] = value(s.value)
            elif isinstance(s, ir.Store):
                place, word = value(s.address), value(s.value)
                if place >= len(memory):
                    raise StopIteration
                memory[place] = word
            elif isinstance(s, ir.If):
                run(s.then if value(s.condition) else s.other)
            elif isinstance(s, ir.Check):
                if not value(s.condition):
                    raise StopIteration
            else:
                while value(s.condition):
                    if not left:
                        raise StopIteration
                    left -= 1
                    run(s.body)

    try:
        run(p)
    except StopIteration:
        return None
    return x[ir.ANSWER]


def test_the_text():
    for p in some_programs():
        assert ir.parse(ir.show(p)) == p
    text = """x3 <- mem[x4 + 0x10] ;   -- the same in ASCII
      while x3 < 10 { mem[x3] <- (x3 * 2) xor 1 ; x3 <- x3 + 1 } ; check x3 ;"""
    assert "⊕" in ir.show(ir.parse(text)) and ir.parse(ir.show(ir.parse(text))) == ir.parse(text)


@pytest.mark.parametrize(
    "text, message",
    [
        ("x3 ← 1 + 2 * 3", "line 1, column 12: write parentheses"),
        ("x3 ← 1 ;\nx23 ← 2", "line 2, column 1: "),
        ("x3 ← 4294967296", "more than 32 bits"),
        ("while x1 { x1 ← 2", "there is the end of the text"),
        ("x3 ← 1 x4 ← 2", "expected"),
    ],
)
def test_errors_in_the_text(text, message):
    with pytest.raises(ValueError, match=message):
        ir.parse(text)


def test_the_machine_code_does_what_the_program_means():
    """With the checks of the sandbox, on the slow processor in Python."""
    r = random.Random(3)
    answered = 0
    for p in [block(r, 2, 4) for _ in range(150)]:
        safe = ir.sandbox(p, 8, 0, 2)
        code = ir.compile_program(safe)
        for turns in (0, 40):
            memory = [turns, 0, 40, *(r.choice(NUMBERS) for _ in range(37))]
            registers, steps = riscv.run(code, list(memory))
            expected = execute(p, memory, turns)
            assert registers[1] == (expected is not None)
            if expected is not None:
                answered += 1
                assert registers[24] == expected
            assert steps <= ir.pace(safe).steps(turns)
    assert answered > 60


@pytest.mark.parametrize("turns", [0, 1, 2, 2**32 - 1, 2**32, 2**32 + 1, 7 * 2**32, 2**64 - 1])
def test_a_turn_is_taken_from_two_words(turns):
    """A loop with one turn, and then the two words of what is left."""
    high, low = ir.Var(ir._HIGH), ir.Var(ir._LOW)
    once = ir.Loop(ir.Op("ltu", ir.Var(0), ir.Num(1)), (ir.Set(0, ir.Num(1)),))
    for word, expected in ((high, turns - 1 >> 32), (low, turns - 1 & 2**32 - 1)):
        safe = ir.sandbox((once, ir.Set(ir.ANSWER, word)), 3, 0, 2)
        memory = [turns & 2**32 - 1, turns >> 32, 3]
        registers, steps = riscv.run(ir.compile_program(safe), memory)
        assert registers[1] == (turns > 0)
        assert not turns or registers[24] == expected
        assert steps <= ir.pace(safe).steps(min(turns, 1))


def test_values_have_eight_registers():
    """The next register is the first variable, so a value that needs it has to be refused."""
    refused = 0
    for p in deep_programs():
        code, memory = machine_words(p), list(range(12))
        if code is None:
            refused += 1
            continue
        registers, _ = riscv.run(np.array(code, np.uint32), mine := list(memory))
        assert registers[24] == execute(p, memory, 1) and mine == memory
    # a variable can stand in depth 8, everything else in depth 7, and one less if it is to be stored
    assert refused == (1 + 2 + 1 + 1) + 3 * (2 + 3 + 2 + 2)


def test_lean_has_the_same_compiler(library, tmp_path):
    """The text, the program with its checks, and the machine code of both, for the proved decoders
    and for random programs. Lean refuses the same programs.
    """
    ours = some_programs() + deep_programs()
    texts = ["Matching", "TwoPass", "Search", "BpOsd"]
    names = ["Checker.program", "Checker.twice", "Searched.program", "BpOsd.program"]
    text = """import DecoderProof.Text
import DecoderProof.Correlated
import DecoderProof.Searched
import DecoderProof.BpOsd
open DecoderProof DecoderProof.IR
def put (name : String) (p : Stmt) : IO Unit := do
  let safe := p.sandbox 40 3 5
  let words (q : Stmt) := if q.fits then " ".intercalate (q.words.map toString) else "too far"
  IO.FS.writeFile name ("\\n=====\\n".intercalate [p.text, words p, safe.text, words safe])
"""
    for k, name in enumerate(names + [f"p{i}" for i in range(len(ours))]):
        if k >= len(names):
            text += f"def {name} : Stmt := {ir.lean(ours[k - len(names)])}\n"
        text += f'#eval put "{k}.txt" {name}\n'
    compiled(library, tmp_path, "Same", text)
    for k in range(len(names) + len(ours)):
        parts = (tmp_path / f"{k}.txt").read_text(encoding="utf-8").split("\n=====\n")
        p = ir.parse(parts[0]) if k < len(names) else ours[k - len(names)]
        safe = ir.sandbox(p, 40, 3, 5)
        assert [ir.show(p), ir.show(safe)] == [parts[0], parts[2]]
        for q, words in ((p, parts[1]), (safe, parts[3])):
            theirs = None if words == "too far" else [int(w) for w in words.split()]
            assert machine_words(q) == theirs
    for k, name in enumerate(texts):
        parts = (tmp_path / f"{k}.txt").read_text(encoding="utf-8").split("\n=====\n")
        assert np.array_equal(ir.compile_program(ir.parse(parts[0])), machine_code(name))
