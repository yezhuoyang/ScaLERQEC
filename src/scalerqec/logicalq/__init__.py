"""LogicalQ: circuits with a specification, which is proved before the circuit is used.

.. code-block:: python

    from scalerqec.logicalq import *

    @program
    def Teleport(a: 𝒬):
        b = zero()
        x = measure(X(a) * X(b))
        z = measure(Z(a))
        Z(b, when=x)
        X(b, when=z)
        ensures(X(a) >> X(b), Z(a) >> Z(b))
        return b

The function is read, not called: `scalerqec.logicalq._python` has all words. ``print(Teleport)`` shows its text, which
Lean checks and which `program` reads, too:

.. code-block:: text

    def Teleport (a : 𝒬) : (b : 𝒬) ⊨ X(a) ↦ X(b), Z(a) ↦ Z(b) ≔
      b ← |0⟩ ;
      x ← M(X(a)·X(b)) ;
      z ← M(Z(a)) ;
      Z(b)^x ;
      X(b)^z ;
      return b

The same can be built step by step, as you know it from Stim:

.. code-block:: python

    t = Program("Teleport")
    a = t.input("a")
    b = t.zero("b")
    x = t.measure(X(a) * X(b), name="x")
    z = t.measure(Z(a), name="z")
    t.z(b, when=x)
    t.x(b, when=z)
    t.returns(b)
    t.ensures(X(a) >> X(b), Z(a) >> Z(b))

The specification stands after ⊨. ``P ↦ Q`` says: to measure Q after the program is the same as to measure
P before it, for every input and for all results on the way. So the two flows above say that b is at the
end what a was at the beginning.

- ``Teleport.spec`` is the specification, which people review. ``Teleport.review`` says it in words, and
  says what it leaves open.
- ``Teleport.program`` is the list of steps.
- ``Teleport.proof`` is the derivation: what holds before every step. Lean checks exactly these lines, and
  ``Teleport.proof.lean`` is the text that it reads.
- ``Teleport.compile()`` is the circuit, for `scalerqec.language.clifford`. A program whose specification
  is not proved raises `Unproved`, which names the wrong step, and results for which the specification is not
  true. ``compile(unproved=True)`` gives the circuit
  in spite of this, with a mark that is printed above it.

A stabilizer code is written in the same way: what stands after ⊨ is its specification, which is proved, and
the program is the list of its checks.

.. code-block:: python

    @code
    def Five():
        ensures(parameters(5, 1, 3), X̄ == "XXXXX", Z̄ == "ZZZZZ")
        return "XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"

    @program
    def Rotate(a: Five):
        C_XYZ(a)
        ensures(X̄(a) >> Ȳ(a), Z̄(a) >> X̄(a))
        return a

``Five.review`` says what this means. Other promises are ``distance ≥ 12``, ``weight ≤ 4``, ``degree ≤ 4`` and
``CSS``. With ``assume`` before it, a promise is not proved, and it is printed wherever the code is used. If X̄ and Z̄ are not in the text, it also says which operators were
chosen for them. A program with blocks of a code as inputs may use that all checks of these blocks are 1. For
every block that it returns, it is proved that the checks are 1 again. After a measurement of the checks they have other
values: the type ``Five[s]`` of a result says that check i is ``(−1)^s[i]``, and ``Five[?]`` says nothing about them.

`Surface`, `XZZX`, `Toric`, `Planar` and `Iceberg` are families of codes that every program can use, as in
``a : Surface(5)``. `ToricRectangle` and `PlanarRectangle` have two numbers: rows and columns. The parameters of all
of them are proved for every size. `product` makes a code of two matrices, and `bicycle` one of two polynomials.
``Iceberg(m) ∘ Surface(d)`` is a code inside a code: a block of the second one is in the place of every qubit of the
first one. `YokedSurface`, `YokedSurfaceY` and `SurfacePatches` are such families, and `concatenated` makes one in Python.
`scalerqec.logicalq.rounds` has programs that measure all checks of these codes.

A noise model is a list of rules. The first rule that fits an operation counts.

.. code-block:: python

    @noise
    def SD6(p: ℝ):
        requires(p <= 3 / 4)
        ensures(independent, local, each <= p, Pauli, implies(p == 0, ideal))
        return {
            gate2: after(depolarize2(p)),
            gate1: after(depolarize(p)),
            reset: after(flip(p)),
            measure: before(flip(p)),
            idle: depolarize(p),
        }

    noisy = SD6(p=0.001).apply(circuit)

`scalerqec.logicalq._python.noises` has the words, and `Noise` builds the same step by step.

Every sign can also be typed with a normal keyboard: ``|->`` for ↦, ``|=`` for ⊨, ``:=`` for ≔, ``<-`` for
←, ``Qubit`` for 𝒬.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from ..language.checked import Unproved
from . import rounds
from ._built import Letters, S, Value, X, Xbar, Y, Ybar, Z, Zbar
from ._code import Code
from ._code_proof import CodeProof
from ._compiled import Compiled
from ._noise import Noise, Rate, depolarize, depolarize2, erase, flip, pauli, uniform
from ._program import Program, Proof, code, noise, program
from ._python import words as _words
from ._python.words import *  # noqa: F403
from ._recorded import recorded
from ._trial import Trial
from .library import (
    XZZX,
    Color,
    Iceberg,
    ParityY,
    Planar,
    PlanarRectangle,
    Qubits,
    StabilityPatch,
    Surface,
    SurfacePatches,
    SurfaceRectangle,
    Toric,
    ToricRectangle,
    YokedSurface,
    YokedSurfaceY,
    bicycle,
    concatenated,
    product,
)

if TYPE_CHECKING:
    from ..claims import theorem
    from ..decoder_language import decoder, part

_LATER = {"decoder": "decoder_language", "part": "decoder_language", "theorem": "claims"}
"""Names of other layers, and the module of each: it is imported when somebody asks for the name."""


def __getattr__(name: str) -> Any:
    if name not in _LATER:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"scalerqec.{_LATER[name]}"), name)
    globals()[name] = value
    return value


__all__ = [
    "XZZX",
    "Code",
    "CodeProof",
    "Color",
    "Compiled",
    "Iceberg",
    "Letters",
    "Noise",
    "ParityY",
    "Planar",
    "PlanarRectangle",
    "Program",
    "Proof",
    "Qubits",
    "Rate",
    "S",
    "StabilityPatch",
    "Surface",
    "SurfacePatches",
    "SurfaceRectangle",
    "Toric",
    "ToricRectangle",
    "Trial",
    "Unproved",
    "Value",
    "X",
    "Xbar",
    "Y",
    "Ybar",
    "YokedSurface",
    "YokedSurfaceY",
    "Z",
    "Zbar",
    "bicycle",
    "code",
    "concatenated",
    "decoder",
    "depolarize",
    "depolarize2",
    "erase",
    "flip",
    "noise",
    "part",
    "pauli",
    "product",
    "program",
    "recorded",
    "rounds",
    "theorem",
    "uniform",
]
__all__ += _words.__all__
