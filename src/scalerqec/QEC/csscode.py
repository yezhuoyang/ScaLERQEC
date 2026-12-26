"""CSS codes from two binary parity check matrices."""

from __future__ import annotations

from .qeccircuit import StabCode


class cssCode(StabCode):
    """A CSS code. Every check is a binary string of length ``n``, for example "1101"."""

    def set_C1(self, C1: list[str]) -> None:
        """Add an X check for every string."""
        self._add(C1, "X")

    def set_C2(self, C2: list[str]) -> None:
        """Add a Z check for every string."""
        self._add(C2, "Z")

    def _add(self, rows: list[str], kind: str) -> None:
        for row in rows:
            if set(row) - {"0", "1"}:
                raise ValueError(f"A check must be a string of 0 and 1, not {row!r}.")
            self.add_stab(row.replace("0", "I").replace("1", kind))
