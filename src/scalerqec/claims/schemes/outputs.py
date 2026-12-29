"""What a program gives, with its type: its commands, its block and its bits, and which measurement each bit is."""

from __future__ import annotations

from itertools import accumulate

from ...logicalq import Program
from ...logicalq._algebra import Sum, Word
from ...logicalq._meaning import Bits, Block, Command, Line, Measure, Plus, Prepare


def commands(program: Program, timed: bool = False) -> list[Command]:
    """The commands of a program without ``if``, one after the other."""
    case = program.cases[0]
    rows = case.timed if timed else case.rows
    if not all(isinstance(row, Line) for row in rows):
        raise ValueError(f"{program.definition.name} has an ``if``")
    return [c for row in rows if isinstance(row, Line) for c in row.commands]


def words(program: Program) -> list[Word]:
    """The operators of a program that only measures."""
    found = [c.word for c in commands(program) if isinstance(c, Measure)]
    if len(found) != len(commands(program)):
        raise ValueError(f"{program.definition.name} does more than measure")
    return found


def block(program: Program, name: str = "q") -> Block:
    """The block with this name that comes out."""
    found = program.cases[0].outputs[name]
    if not isinstance(found, Block):
        raise ValueError(f"{name} is no block of a code")
    return found


def bits(program: Program, name: str) -> Bits:
    """The bits with this name that come out."""
    found = program.cases[0].outputs[name]
    if not isinstance(found, Bits):
        raise ValueError(f"{name} are no bits")
    return found


def numbers(program: Program, name: str) -> list[int]:
    """Which measurement of the circuit each of these bits is."""
    return [x[-1] for x in parities(program, name)]


def parities(program: Program, name: str) -> list[list[int]]:
    """The measurements of the circuit whose sum each of these bits is."""
    # |0⟩ is a measurement and a correction, too, but its result has no name
    some = [c for c in commands(program, timed=True) if isinstance(c, (Measure, Prepare, Plus))]
    before = [0, *accumulate(isinstance(c, Measure) for c in some)]
    out = []
    for bit in bits(program, name):
        if not isinstance(bit, Sum):
            raise ValueError(f"a bit of {name} is no result")
        out.append([before[i] for i in range(bit.of.bit_length()) if bit.of >> i & 1])
    return out
