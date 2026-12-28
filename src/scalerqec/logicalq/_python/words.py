"""The words of codes, programs, noise models and theorems that are Python functions, see :mod:`scalerqec.logicalq._python`.

They are only read, and never called. ``from scalerqec.logicalq import *`` has all of them.
"""

from __future__ import annotations

from collections.abc import Callable
from math import exp, prod, sqrt
from typing import Any, NoReturn

from ...decoder_words import (
    Errors,
    Graph,
    Graph2,
    L,
    Syndrome,
    answer,
    array,
    boundary,
    dB,
    ghost,
    invariant,
    old,
    require,
    rest,
    signed,
    size,
    steps,
)
from ...language.words import (
    Thing,
    assume,
    at_most,
    bits,
    ensures,
    implies,
    named,
    outside,
    requires,
    total,
    weight,
    word,
    xor,
)
from .._built import S, X, Xbar, Y, Ybar, Z, Zbar
from .._noise import depolarize, depolarize2, erase, flip, pauli, uniform

# ---------------------------------------------------------------- types


class _Sized(type):
    """``𝔹**n`` is 𝔹^n, and ``𝔹 ** (n, m)`` a table with m columns."""

    def __pow__(cls, size: Any) -> Any:
        return outside(f"{cls.__name__}**n")

    def __contains__(cls, value: Any) -> bool:
        return outside(f"x in {cls.__name__}")


class R(float, metaclass=_Sized):
    """``p: ℝ`` is a number, as is ``p: float``. In a noise model ``R`` is also the reset of Stim: ``{R: after(flip(p))}``."""


class B(int, metaclass=_Sized):
    """``x: 𝔹`` is a bit, as is ``x: bool``. ``requires(x in 𝔹**n)`` are n of them."""


class N(int, metaclass=_Sized):
    """``d: ℕ`` is 0, 1, 2, …, as is ``d: int``."""


class Q(metaclass=_Sized):
    """``a: 𝒬`` is a qubit. ``requires(q in 𝒬**n)`` are n of them, and ``g: Callable[[𝒬, 𝒬], ℝ]`` has a number for each pair."""

    def __getitem__(self, at: Any) -> Any:
        return outside("q[i]")

    def __iter__(self) -> NoReturn:
        outside("a, b = q")


# ---------------------------------------------------------------- programs

measure: Any = Thing("measure")
"""``m = measure(P)`` measures a Pauli operator. In a noise model it is the class of all measurements of one qubit."""


@word
def zero() -> Any:
    """A qubit in the state ``|0⟩``, new or prepared again.

    Example: ``b = zero()``
    """
    outside("zero()")


@word
def one() -> Any:
    """A qubit in the state ``|1⟩``."""
    outside("one()")


@word
def plus() -> Any:
    """A qubit in the state ``|+⟩``."""
    outside("plus()")


@word
def minus() -> Any:
    """A qubit in the state ``|−⟩``."""
    outside("minus()")


@word
def qubits(*number: int) -> Any:
    """A register of qubits ``q[0]``, ``q[1]``, ….

    Example: ``q = qubits(n)``. The number is needed only if ``q`` is returned.

    In a noise model, ``a, b = qubits(2)`` are names for the qubits of a place, as in ``gate2(a, b)``.
    """
    outside("qubits(n)")


@word
def apply(operator: Any, when: Any = None) -> None:
    """A Pauli operator as a gate: ``apply(X(a) * Z(b))``. With ``when=x``, only if x is 1."""
    outside("apply(P)")


@word
def abort() -> None:
    """Discards the shot."""
    outside("abort()")


@word
def tick() -> None:
    """A time step is over."""
    outside("tick()")


@word
def skip() -> None:
    """Nothing."""
    outside("skip()")


DOING = (measure, zero, one, plus, minus, qubits, apply, abort, tick, skip)
"""These do something, so they are no part of an expression."""

# ---------------------------------------------------------------- codes


@word
def parameters(n: Any, k: Any, d: Any = None) -> Any:
    """The numbers ⟦n, k, d⟧ in ``ensures``: qubits, logical qubits, and the distance.

    The last one can be ``at_least(d)`` or ``at_most(d)``, or it is not there.
    """
    outside("parameters(n, k, d)")


@word
def at_least(number: Any) -> Any:
    """The distance is this number or larger.

    Example: ``parameters(n, k, at_least(d))``
    """
    outside("at_least(d)")


distance: Any = Thing("distance")
"""``distance >= 12`` in ``ensures`` of a code."""
degree: Any = Thing("degree")
"""``degree <= 4`` in ``ensures`` of a code: every qubit is in at most so many checks."""
CSS: Any = Thing("CSS")
"""A promise of a code: every check has only X or only Z."""


@word
def identity(n: Any) -> Any:
    """The matrix ``1[n]``."""
    outside("identity(n)")


@word
def kron(*matrices: Any) -> Any:
    """``A ⊗ B``: B in the place of every 1 of A."""
    outside("kron(A, B)")


@word
def block(rows: Any) -> Any:
    """Matrices in rows and columns.

    Example: ``block([[A, B], [C, D]])``
    """
    outside("block([[A, B]])")


@word
def cyclic(*sizes: Any) -> Any:
    """The generators of a product of cyclic groups, as matrices.

    Example: ``x, y = cyclic(12, 6)`` for ℤ₁₂ × ℤ₆
    """
    outside("cyclic(n)")


# ---------------------------------------------------------------- noise models

gate1: Any = Thing("gate1")
"""The class of all gates on one qubit."""
gate2: Any = Thing("gate2")
"""The class of all gates on two qubits. ``gate1 | gate2`` are both classes."""
reset: Any = Thing("reset")
"""The class of all resets."""
joint: Any = Thing("joint")
"""The class of all measurements of a product: MPP, MXX, MYY and MZZ."""
idle: Any = Thing("idle")
"""A qubit without an operation in a time step."""
wait: Any = Thing("wait")
"""A qubit that is not measured or reset while another one is."""
at: Any = Thing("at")
"""``at.round`` or ``at("round")`` are the marks ``I_ERROR[round]`` of the circuit."""
nothing: Any = Thing("nothing")
"""``gate1: nothing``: no noise there, also if a later line is about the same place."""
others: Any = Thing("others")
"""``{Z: p, others: q}``: each other operator has the probability q."""
erased: Any = Thing("erased")
"""``{erased: p, others: q}``: with probability p the qubits are lost, and this is reported."""
independent: Any = Thing("independent")
"""A promise of a noise model: what happens at one place says nothing about the other places."""
local: Any = Thing("local")
"""A promise of a noise model: an event is only on the qubits of its operation."""
Pauli: Any = Thing("Pauli")
"""A promise of a noise model: all errors are Pauli operators."""
ideal: Any = Thing("ideal")
"""``implies(p == 0, ideal)``: without noise if p is 0."""
each: Any = Thing("each")
"""``each <= 5 * p``: at every place something happens with at most this probability."""
unreported: Any = Thing("unreported")
"""``unreported <= p``: the same for what has no report."""
w: Any = Thing("w")
"""The number of qubits of a place, as in ``each <= w * p``."""


@word
def before(channel: Any) -> Any:
    """Noise in front of the operation.

    Example: ``measure: before(flip(p))``
    """
    outside("before(...)")


@word
def after(channel: Any) -> Any:
    """Noise behind the operation.

    Example: ``gate2: after(depolarize2(p))``
    """
    outside("after(...)")


@word
def flip_result(p: Any, *, tag: str = "") -> Any:
    """With probability p, a measurement reports the other result. The qubit stays as it is. In the text it is ``wrong(p)``."""
    outside("flip_result(p)")


# ---------------------------------------------------------------- theorems


@word
def P(event: Any) -> Any:
    """``ℙ(E)`` in ``ensures``: the probability of an event about the final state. Python reads ``ℙ`` and ``P`` as the same name.

    Example: ``ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) <= 3 * p**2)``
    """
    outside("ℙ(...)")


# ---------------------------------------------------------------- names that are there already

X̄, Ȳ, Z̄ = Xbar, Ybar, Zbar  # noqa: PLC2401
for _name, _value in {
    "X": X,
    "Y": Y,
    "Z": Z,
    "S": S,
    "X̄": Xbar,
    "Ȳ": Ybar,
    "Z̄": Zbar,
}.items():
    named(_value, _name)
_there: Any = (depolarize, depolarize2, erase, flip, pauli, uniform, exp, prod, sqrt)
for _function in _there:
    word(_function)

OPERATIONS = """
    CX CXSWAP CY CZ CZSWAP C_NXYZ C_NZYX C_XNYZ C_XYNZ C_XYZ C_ZNYX C_ZYNX C_ZYX H H_NXY H_NXZ H_NYZ H_XY H_YZ I II ISWAP
    ISWAP_DAG M MPP MR MRX MRY MX MXX MY MYY MZZ RX RY SPP SPP_DAG SQRT_X SQRT_XX SQRT_XX_DAG SQRT_X_DAG SQRT_Y SQRT_YY
    SQRT_YY_DAG SQRT_Y_DAG SQRT_ZZ SQRT_ZZ_DAG SWAP SWAPCX S_DAG XCX XCY XCZ YCX YCY YCZ
""".split()  # noqa: SIM905
"""The operations of Stim, each with its name as a word: ``H(a)`` in a program, and ``{H: nothing}`` in a noise model.
X, Y, Z and S are `Letters`, and R is a type, too."""
_things: Any = map(Thing, OPERATIONS)
# fmt: off
(
    CX, CXSWAP, CY, CZ, CZSWAP, C_NXYZ, C_NZYX, C_XNYZ, C_XYNZ, C_XYZ, C_ZNYX, C_ZYNX, C_ZYX, H, H_NXY, H_NXZ, H_NYZ, H_XY,
    H_YZ, I, II, ISWAP, ISWAP_DAG, M, MPP, MR, MRX, MRY, MX, MXX, MY, MYY, MZZ, RX, RY, SPP, SPP_DAG, SQRT_X, SQRT_XX,
    SQRT_XX_DAG, SQRT_X_DAG, SQRT_Y, SQRT_YY, SQRT_YY_DAG, SQRT_Y_DAG, SQRT_ZZ, SQRT_ZZ_DAG, SWAP, SWAPCX, S_DAG, XCX, XCY,
    XCZ, YCX, YCY, YCZ,
) = _things
# fmt: on

__all__ = [
    "CSS",
    "CX",
    "CXSWAP",
    "CY",
    "CZ",
    "CZSWAP",
    "C_NXYZ",
    "C_NZYX",
    "C_XNYZ",
    "C_XYNZ",
    "C_XYZ",
    "C_ZNYX",
    "C_ZYNX",
    "C_ZYX",
    "H_NXY",
    "H_NXZ",
    "H_NYZ",
    "H_XY",
    "H_YZ",
    "II",
    "ISWAP",
    "ISWAP_DAG",
    "MPP",
    "MR",
    "MRX",
    "MRY",
    "MX",
    "MXX",
    "MY",
    "MYY",
    "MZZ",
    "RX",
    "RY",
    "SPP",
    "SPP_DAG",
    "SQRT_X",
    "SQRT_XX",
    "SQRT_XX_DAG",
    "SQRT_X_DAG",
    "SQRT_Y",
    "SQRT_YY",
    "SQRT_YY_DAG",
    "SQRT_Y_DAG",
    "SQRT_ZZ",
    "SQRT_ZZ_DAG",
    "SWAP",
    "SWAPCX",
    "S_DAG",
    "XCX",
    "XCY",
    "XCZ",
    "X̄",
    "YCX",
    "YCY",
    "YCZ",
    "Z̄",
    "Ȳ",
    "B",
    "Callable",
    "Errors",
    "Graph",
    "Graph2",
    "H",
    "I",
    "L",
    "M",
    "N",
    "P",
    "Pauli",
    "Q",
    "R",
    "Syndrome",
    "abort",
    "after",
    "answer",
    "apply",
    "array",
    "assume",
    "at",
    "at_least",
    "at_most",
    "before",
    "bits",
    "block",
    "boundary",
    "cyclic",
    "dB",
    "degree",
    "distance",
    "each",
    "ensures",
    "erased",
    "exp",
    "flip_result",
    "gate1",
    "gate2",
    "ghost",
    "ideal",
    "identity",
    "idle",
    "implies",
    "independent",
    "invariant",
    "joint",
    "kron",
    "local",
    "measure",
    "minus",
    "nothing",
    "old",
    "one",
    "others",
    "parameters",
    "plus",
    "prod",
    "qubits",
    "require",
    "requires",
    "reset",
    "rest",
    "signed",
    "size",
    "skip",
    "sqrt",
    "steps",
    "tick",
    "total",
    "unreported",
    "w",
    "wait",
    "weight",
    "xor",
    "zero",
]
