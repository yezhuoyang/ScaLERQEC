"""What ``CALL`` can call: functions from bits to bits, as the list of all their values.

.. code-block:: python

    fix = Table.of(lambda a, b: (a and not b, a and b, b and not a), inputs=2, outputs=3)
    program = parse('''
        a, b = MZZ 0 1 1 2
        x, y, z = CALL fix a b
    ''')
    rules.check(program, functions={"fix": fix})

A function with more than 16 bits is refused for now: its table has too many values.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from itertools import product
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

MOST_INPUTS = 16


@dataclass(frozen=True)
class Table:
    """A function from bits to bits.

    Attributes:
        inputs: The number of bits that it takes, at most 16.
        outputs: The number of bits that it gives.
        values: The result for each of the 2^inputs arguments, as a number. The first bit is the lowest
            one, for the arguments as well as for the results: ``values[1]`` belongs to 1, 0, 0, ...
    """

    inputs: int
    outputs: int
    values: tuple[int, ...]

    def __post_init__(self) -> None:
        _possible(self.inputs, self.outputs)
        if len(self.values) != 2**self.inputs:
            raise ValueError(
                f"a table for {self.inputs} bits has {2**self.inputs} values, not {len(self.values)}"
            )
        if wrong := [v for v in self.values if not 0 <= v < 2**self.outputs]:
            raise ValueError(
                f"the value {wrong[0]} has more bits than the function gives, {self.outputs}"
            )

    @classmethod
    def of(cls, function: Callable[..., Any], inputs: int, outputs: int) -> Table:
        """The table of a Python function.

        Args:
            function: Takes `inputs` bools, and returns one bit, or several one after the other.
            inputs: The number of bits that it takes.
            outputs: The number of bits that it returns.

        Raises:
            ValueError: If there are more than 16 inputs, or if a result is not so many bits.
        """
        _possible(inputs, outputs)
        values = []
        for later_first in product((False, True), repeat=inputs):
            bits = later_first[::-1]
            result = function(*bits)
            found = [result] if np.ndim(result) == 0 else list(result)
            if len(found) != outputs or any(b not in (0, 1) for b in found):
                raise ValueError(
                    f"the function gives {result!r} for {tuple(map(int, bits))}, which is not "
                    f"{outputs} {'bit' if outputs == 1 else 'bits'}"
                )
            values.append(sum(1 << i for i, b in enumerate(found) if b))
        return cls(inputs, outputs, tuple(values))

    @cached_property
    def _rows(self) -> NDArray[np.bool_]:
        size = self.outputs // 8 + 1
        data = np.frombuffer(b"".join(v.to_bytes(size, "little") for v in self.values), np.uint8)
        bits = np.unpackbits(data.reshape(-1, size), axis=1, bitorder="little")
        return bits[:, : self.outputs].astype(bool)

    def __reduce__(
        self,
    ) -> tuple[Any, ...]:  # without `_rows`: a table is the same before and after it is used
        return Table, (self.inputs, self.outputs, self.values)

    def __call__(self, bits: ArrayLike) -> NDArray[np.bool_]:
        """The results for many shots: a row of bits for every row of `bits`."""
        rows = np.asarray(bits, bool)
        if rows.ndim != 2 or rows.shape[1] != self.inputs:
            raise ValueError(f"this table needs rows of {self.inputs} bits, not {rows.shape}")
        numbers = rows @ (1 << np.arange(self.inputs))
        return self._rows[numbers]


def _possible(inputs: int, outputs: int) -> None:
    if not 0 <= inputs <= MOST_INPUTS:
        raise ValueError(f"a table can have 0 to {MOST_INPUTS} bits as arguments, not {inputs}")
    if outputs < 1:
        raise ValueError(f"a function gives at least one bit, not {outputs}")
