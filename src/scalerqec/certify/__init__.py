"""Proved bounds on logical error rates.

:func:`error_rate` takes a noisy Stim circuit and a decoder, and returns both ends of the logical
error rate, as far as Lean has proved them. For the circuits in the records of the package the answer
is there at once; with ``check=True`` Lean checks others.

::

    from scalerqec.certify import error_rate

    rate = error_rate("surface_d3.stim", "matching on one basis")
    print(rate)
    print(rate.derivation())

Each end is the last line of a derivation in one logic, from what the circuit and its noise are and from
what is proved about the program of the decoder. No shot is sampled for it. See ``docs/certify.md``.

The names of this module are all that is public. The modules in it look for tables that Lean then checks,
and they can change without notice.
"""

from ._lean import LeanError, Step
from ._model import Unsupported
from ._rates import Contradiction, End, RateBounds, error_rate

__all__ = [
    "Contradiction",
    "End",
    "LeanError",
    "RateBounds",
    "Step",
    "Unsupported",
    "error_rate",
]
