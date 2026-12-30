"""Tables of sets for Lean, where a set is a number with one bit for each edge or detector.

Lean's kernel is slow if many numbers of a table have the same last 64 bits, see ``LerProof/MaskOf.lean``. So the text has the places of the bits, as the digits of
one number, and `LerProof.maskOf` makes the set of them. This is also shorter: 2⁷⁰ is 71.
"""

from collections.abc import Iterable, Sequence

IMPORT = "LerProof.MaskOf"
"""The Lean module that a text with these tables imports."""
Row = Sequence[tuple[int, int]]


def coded(mask: int, base: int) -> int:
    """The places of the bits, each plus 1, as the digits of one number. The first one is the last digit."""
    code = 0
    while mask:
        place = mask.bit_length()
        if place >= base:
            raise ValueError(f"bit {place - 1} has no digit in base {base}")
        code, mask = code * base + place, mask ^ 1 << place - 1
    return code


def _sizes(masks: Iterable[int]) -> tuple[int, int]:
    """A base that has a digit for each place, and the largest number of bits in a set."""
    some = set(masks)
    return 1 << max(some, default=0).bit_length().bit_length(), max(
        map(int.bit_count, some), default=0
    )


def masks_of(rows: Sequence[Sequence[int]]) -> str:
    """A ``List (List ℕ)`` of sets."""
    base, most = _sizes(x for row in rows for x in row)
    return f"LerProof.masksOf {base} {most} {[[coded(x, base) for x in row] for row in rows]}"


def shares_of(rows: Sequence[Row]) -> str:
    """A ``List (List (ℕ × ℕ))`` of sets with a share for each, one row in a line."""
    base, most = _sizes(x for row in rows for x, _ in row)
    lines = ("[" + ", ".join(f"({coded(x, base)}, {k})" for x, k in row) + "]" for row in rows)
    return f"LerProof.sharesOf {base} {most} [\n  " + ",\n  ".join(lines) + "]"
