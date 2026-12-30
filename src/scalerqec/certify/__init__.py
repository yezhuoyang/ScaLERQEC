"""Proved bounds on logical error rates.

:func:`error_rate` takes a noisy Stim circuit and a decoder, and returns both ends of the logical
error rate, as far as Lean has proved them. For the circuits in the records of the package the answer
is there at once; with ``check=True`` Lean checks others.

::

    from scalerqec.certify import error_rate

    rate = error_rate("surface_d3.stim", "blossom on one basis")
    print(rate)
    print(rate.derivation())

For the memory of a rotated surface code, one theorem is about every ``p`` up to 1/1000 and 1 to 100000
rounds::

    from scalerqec.certify import surface_memory

    print(surface_memory(7))

`every_surface_memory` is one theorem for every distance, and `distance_for` says which distance is enough for a rate::

    from scalerqec.certify import distance_for

    print(distance_for(1e-12, p=1e-4))

Each end is the last line of a derivation in one logic, from what the circuit and its noise are and from
what is proved about the program of the decoder. No shot is sampled for it. See ``docs/certify.md``.

The names of this module are all that is public. The modules in it look for tables that Lean then checks,
and they can change without notice.
"""

from ._curves import RateCurve, surface_memory
from ._every import Distances, EveryDistance, distance_for, every_surface_memory
from ._lean import LeanError, Step
from ._model import Unsupported
from ._rates import Contradiction, End, RateBounds, error_rate

__all__ = [
    "Contradiction",
    "Distances",
    "End",
    "EveryDistance",
    "LeanError",
    "RateBounds",
    "RateCurve",
    "Step",
    "Unsupported",
    "distance_for",
    "error_rate",
    "every_surface_memory",
    "surface_memory",
]
