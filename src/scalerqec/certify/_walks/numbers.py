"""Whole numbers that hold many small ones, in lanes of a fixed number of bits."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from functools import wraps
from typing import Any, TypeVar

_F = TypeVar("_F", bound=Callable[..., Any])


def up_div(a: int, b: int) -> int:
    """``a / b``, rounded up."""
    return -(-a // b)


def pack(width: int, values: Iterable[int]) -> int:
    """One number with ``width`` bits for each value, the first value in the lowest bits."""
    return sum(v << width * i for i, v in enumerate(values))


def fill(width: int, value: int, count: int) -> int:
    """The same value in each of ``count`` lanes."""
    return value * (((1 << width * count) - 1) // ((1 << width) - 1))


def lane(width: int, number: int, i: int) -> int:
    """The value in the lane ``i``."""
    return number >> width * i & (1 << width) - 1


def remembered(method: _F) -> _F:
    """A method that computes each value once and keeps it in its object."""
    name = f"_{method.__name__}_values"

    @wraps(method)
    def look(self: Any, *key: Any) -> Any:
        known = self.__dict__.setdefault(name, {})
        if key not in known:
            known[key] = method(self, *key)
        return known[key]

    return look  # type: ignore[return-value]


@contextmanager
def long_numbers() -> Iterator[None]:
    """Python refuses to print numbers with more than 4300 digits unless it is told to; the masses
    of slabs are longer.
    """
    limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(0)
    try:
        yield
    finally:
        sys.set_int_max_str_digits(limit)
