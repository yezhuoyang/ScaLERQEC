"""A second processor for the machine code of proved decoders.

The decoders run on the processor in the C++ engine (``QEPG/engine/riscv.cpp``), which is fast, but
only tested. This one is slow and short, and shares no code with the other one. It takes the fields
of an instruction apart as the RISC-V manual writes them. The method ``replay`` of the decoders
compares both.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

WORD = 0xFFFFFFFF

_BY_FUNCTION: dict[tuple[int, int], Callable[[int, int], int]] = {
    # (funct3, funct7) of the instructions with two registers
    (0, 0): lambda a, b: a + b,
    (0, 32): lambda a, b: a - b,
    (0, 1): lambda a, b: a * b,
    (1, 0): lambda a, b: a << (b % 32),
    (2, 0): lambda a, b: _signed(a, 32) < _signed(b, 32),
    (3, 0): lambda a, b: a < b,
    (4, 0): lambda a, b: a ^ b,
    (5, 0): lambda a, b: a >> (b % 32),
    (5, 32): lambda a, b: _signed(a, 32) >> (b % 32),
    (6, 0): lambda a, b: a | b,
    (7, 0): lambda a, b: a & b,
}


class Fault(RuntimeError):
    """The program left its memory or its code, or it has an instruction that it may not have."""


def _signed(value: int, bits: int) -> int:
    """The number that these bits mean in two's complement."""
    return value - (value >> (bits - 1) << bits)


def _bits(word: int, high: int, low: int) -> int:
    """The bits from ``high`` down to ``low``, as the manual writes ``word[high:low]``."""
    return word >> low & (1 << (high - low + 1)) - 1


def run(code: Iterable[int], memory: list[int], most: int = 10**9) -> tuple[list[int], int]:
    """Run RV32IM code from its first instruction until ``ebreak``.

    All registers are zero at the start. The code is apart from the memory, which holds whole words
    from the address zero on, and is changed in place.

    Args:
        code: The instructions, as 32-bit words.
        memory: The data memory, as 32-bit words.
        most: The largest number of instructions.

    Returns:
        The 32 registers at the end, and the number of instructions before ``ebreak``.

    Raises:
        Fault: if the program does something that the theorems about it exclude.
    """
    code = [int(w) for w in code]
    x, at = [0] * 32, 0

    def word_at(address: int) -> int:
        if address % 4 or address // 4 >= len(memory):
            raise Fault(f"there is no word at the address {address}")
        return address // 4

    for steps in range(most):
        if not 0 <= at < 4 * len(code) or at % 4:
            raise Fault(f"there is no instruction at the address {at}")
        w = code[at // 4]
        kind, target, function = _bits(w, 6, 0), _bits(w, 11, 7), _bits(w, 14, 12)
        first, second, seven = x[_bits(w, 19, 15)], x[_bits(w, 24, 20)], _bits(w, 31, 25)
        short = _signed(_bits(w, 31, 20), 12)
        result, following = None, at + 4
        if kind == 0b0110011 and (function, seven) in _BY_FUNCTION:
            result = _BY_FUNCTION[function, seven](first, second)
        elif kind == 0b0010011:
            shift = function in (1, 5)
            if (function, seven if shift else 0) not in _BY_FUNCTION:
                raise Fault(f"unknown instruction {w:08x}")
            other = _bits(w, 24, 20) if shift else short & WORD
            result = _BY_FUNCTION[function, seven if shift else 0](first, other)
        elif kind == 0b0110111:  # lui
            result = _bits(w, 31, 12) << 12
        elif kind == 0b0000011 and function == 2:  # lw
            result = memory[word_at(first + short & WORD)]
        elif kind == 0b0100011 and function == 2:  # sw
            offset = _signed(seven << 5 | target, 12)
            memory[word_at(first + offset & WORD)] = second
        elif kind == 0b1100011 and function == 0:  # beq
            offset = _bits(w, 31, 31) << 12 | _bits(w, 7, 7) << 11 | _bits(w, 30, 25) << 5
            if first == second:
                following = at + _signed(offset | _bits(w, 11, 8) << 1, 13)
        elif kind == 0b1101111 and target == 0:  # jal x0
            offset = _bits(w, 31, 31) << 20 | _bits(w, 19, 12) << 12 | _bits(w, 20, 20) << 11
            following = at + _signed(offset | _bits(w, 30, 21) << 1, 21)
        elif w == 0x00100073:  # ebreak
            return x, steps
        else:
            raise Fault(f"unknown instruction {w:08x}")
        if result is not None and target:
            x[target] = int(result) & WORD
        at = following
    raise Fault(f"the program has not stopped after {most} instructions")
