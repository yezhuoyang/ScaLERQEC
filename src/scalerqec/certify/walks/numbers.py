"""Whole numbers that hold many small ones, in lanes of a fixed number of bits."""

from __future__ import annotations

from collections.abc import Callable, Iterable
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
