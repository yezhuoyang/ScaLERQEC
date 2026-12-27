"""Decides whether values are the same on two paths or in two runs of a program.

The key of a value is its pickle, in which results are only counted: they are what differs from shot
to shot. If two keys are equal, the values are equal, and they also have the same objects in the same
places, so changing one of two equal lists cannot make a difference later. Values that cannot be
pickled have no key.
"""

from __future__ import annotations

import io
import pickle
import types
from typing import Any

from .program import FOREIGN, Bit, Dynamic, Machine
from .source import Places


class Hidden(TypeError):
    """There is no key for a value."""


class Keys:
    """Makes keys, and values from keys.

    Objects of other types than those of Python itself are treated as one of these says:

    * "state": by what is in them
    * "call": the same, and the value that is made from the key is always the same object
    * "taken": the same as "call", or by what object it is if it cannot be pickled
    * "outside": it is the same object, whatever is in it. From now on this is so for "state" and
      "call" too
    * "inside": by what is in them, always
    * "join": the same as "state". Functions can have results in them. There is no value from this key
    """

    def __init__(self) -> None:
        self.known: dict[int, Any] = {}  # objects that count as the same as long as they are one
        self.copies: dict[bytes, Any] = {}
        self.functions: list[Any] = []
        self.codes: dict[Any, int] = {}
        self.numbers: dict[Any, int] = {}  # of the functions
        self.open: list[Any] = []  # functions whose key is not finished

    def key(self, value: Any, bits: list[Bit] | None = None, how: str = "state") -> bytes:
        """The key of a value. `bits` takes the results in it, each of them once; without it there
        must be none.
        """
        file = io.BytesIO()
        try:
            _Writer(file, self, bits, how).dump(value)
        except (AttributeError, NotImplementedError, TypeError, pickle.PickleError) as error:
            raise Hidden(str(error)) from error
        return file.getvalue()

    def value(self, key: bytes, bits: list[Bit] | None = None, itself: Any = None) -> Any:
        """A value with this key and these results. Lists and other things that can change are new."""
        return _Reader(io.BytesIO(key), self, bits or [], itself).load()

    def fix(self, value: Any) -> Any:
        """Remembers an object."""
        self.known[id(value)] = value
        return _known, (id(value),)

    def copy(self, value: Any) -> Any:
        """Remembers one object for all that have the same in them."""
        key = self.key(value)
        if key not in self.copies:
            self.copies[key] = self.value(key)
        if self.copies[key] is value:  # there is only one, such as numpy.True_
            return NotImplemented
        return self.fix(self.copies[key])

    def function(self, value: Any) -> int:
        """The number of a function: of its code, and what it takes from the functions around it.

        What it takes is a variable, which can have changed when the function runs. So a copy is kept,
        with the values of now.
        """
        inner = value.function if isinstance(value, Dynamic) else value
        code: Any = self.code(inner)
        if code is None:  # an object that can be called
            code = self.key(inner, how="call")
        self.open.append(inner)
        try:
            taken = self.key(
                [contents(c) for c in getattr(inner, "__closure__", None) or ()], how="taken"
            )
            defaults = self.key(
                (getattr(inner, "__defaults__", None), getattr(inner, "__kwdefaults__", None))
            )
        finally:
            self.open.pop()
        settings = value.settings(-1, "", -1) if isinstance(value, Dynamic) else None
        key = code, taken, defaults, settings
        if key not in self.numbers:
            self.numbers[key] = len(self.functions)
            self.functions.append(self._with(value, inner, taken))
        return self.numbers[key]

    def code(self, function: Any) -> tuple[types.CodeType, int] | None:
        """The code of a function with its global variables: two texts can become the same code."""
        if (code := getattr(function, "__code__", None)) is None:
            return None
        self.fix(function.__globals__)
        return code, id(function.__globals__)

    def _with(self, value: Any, inner: Any, taken: bytes) -> Any:
        """A copy of a function that has its own variables from outside."""
        if not getattr(inner, "__closure__", None):
            return value
        cells = [types.CellType() for _ in inner.__closure__]
        copy = types.FunctionType(
            inner.__code__, inner.__globals__, inner.__name__, inner.__defaults__, tuple(cells)
        )
        copy.__kwdefaults__ = inner.__kwdefaults__
        if isinstance(value, Dynamic):
            copy = Dynamic(copy, value.most, value.then, value.wait)  # type: ignore[assignment]
        for cell, content in zip(cells, self.value(taken, itself=copy)):
            if content:
                cell.cell_contents = content[0]
        return copy


def contents(cell: types.CellType) -> list[Any]:
    """What a variable of another function contains: nothing if it has no value yet."""
    try:
        return [cell.cell_contents]
    except ValueError:
        return []


# What a key says about results, functions and objects. `_Reader` knows what they mean.


def _bit(number: int) -> Any: ...
def _machine() -> Any: ...
def _module(name: str) -> Any: ...
def _known(number: int) -> Any: ...
def _function(number: int) -> Any: ...
def _itself() -> Any: ...
def _nothing(value: Any, state: Any) -> None: ...


class Absent(Machine):
    """Stands for the machine in a function that a key was made of."""

    def _bit(self, value: Any) -> Bit:
        raise ValueError(
            "a function that runs pieces of a circuit is an argument here. It must get the machine as "
            "an argument of its own, and not from the function around it"
        )

    _run = _count = _bit  # type: ignore[assignment]


MEANINGS = (_bit, _machine, _module, _known, _function, _itself, _nothing)


class _Writer(pickle.Pickler):
    def __init__(self, file: io.BytesIO, keys: Keys, bits: list[Bit] | None, how: str):
        super().__init__(file, protocol=5)
        self.keys, self.bits, self.how = keys, bits, how

    def reducer_override(self, value: Any) -> Any:  # for all but numbers, text, lists and the like
        keys = self.keys
        if any(value is x for x in MEANINGS):
            return NotImplemented
        if isinstance(value, Bit):
            if self.bits is None:
                raise ValueError(FOREIGN)
            self.bits.append(value)
            return _bit, (len(self.bits) - 1,)
        if isinstance(value, Machine):
            return _machine, ()
        if isinstance(value, Places):  # it only counts the turns of loops
            return keys.fix(value)
        if isinstance(value, types.ModuleType):
            return _module, (value.__name__,)
        if self.how != "inside" and id(value) in keys.known:
            return _known, (id(value),)
        if isinstance(value, (Dynamic, types.FunctionType)):
            inner = value.function if isinstance(value, Dynamic) else value
            if self.how == "join" and hasattr(inner, "__code__"):
                inside = [contents(c) for c in inner.__closure__ or ()]
                kind = value.settings(-1, "", -1) if isinstance(value, Dynamic) else None
                number = keys.codes.setdefault(keys.code(inner), len(keys.codes))
                state = inside, inner.__defaults__, inner.__kwdefaults__, kind
                return _function, (number,), state, None, None, _nothing
            if inner in keys.open:
                if inner is not keys.open[-1]:
                    raise ValueError(
                        f"{inner.__name__} and {keys.open[-1].__name__} are defined in a function and "
                        "call each other. Define them outside of it"
                    )
                return _itself, ()
            number = keys.function(value)
            # what it takes from outside may be the same object as another one here
            inside = [contents(c) for c in getattr(inner, "__closure__", None) or ()]
            return _function, (number,), inside or None, None, None, _nothing
        if self.how == "outside":
            return keys.fix(value)
        if self.how == "taken":
            try:
                return keys.copy(value)
            except Hidden:
                return keys.fix(value)
        return keys.copy(value) if self.how == "call" else NotImplemented


class _Reader(pickle.Unpickler):
    def __init__(self, file: io.BytesIO, keys: Keys, bits: list[Bit], itself: Any):
        super().__init__(file)
        self.meaning = {
            "_bit": bits.__getitem__,
            "_machine": Absent,
            "_known": keys.known.__getitem__,
            "_function": keys.functions.__getitem__,
            "_module": __import__("sys").modules.__getitem__,
            "_itself": lambda: itself,
            "_nothing": _nothing,
        }

    def find_class(self, module: str, name: str) -> Any:
        if module == __name__:
            return self.meaning[name]
        return super().find_class(module, name)
