r"""Dynamic circuits: programs whose circuit depends on measurement results.

.. code-block:: python

    from scalerqec import dynamic

    @dynamic
    def cat(c):                                  # a cat state, prepared again until its check passes
        bad = True
        while bad:
            c("R 0 1 2 3 4\nH 0\nCX 0 1 1 2 2 3 0 4 3 4")
            bad = c("M 4")
        ...

A program is a Python function. Its first argument runs pieces of a circuit in Stim's language and
returns their results, and ordinary `if` and `while` decide on them.

**The function is run once for each path that shots can take, not once for each shot.** So it must do
nothing but this: it must not print, draw random numbers, or change lists and other things outside of
it. What can be noticed is refused.

A program that names no syndrome corrects its errors itself, for example with tables in `c.compute`.
Its observables count as they are. If it names the results of checks with `c.syndrome(...)`, every
path gets a decoder of its own, which sees what was measured on this path. `c.decode(...)` asks the
decoder in the middle of the program: a decoder in the loop.

The modules:

* `program`: what users write, `dynamic` and the methods of its first argument
* `reading`: runs such a function once for each path, and keeps the pieces of the circuit between two
  decisions
* `paths`: the detectors and the decoder of a path
* `inside`: programs that ask a decoder themselves, with `anchor` for logical values that are random
* `fast`: many shots, played by the C++ engine
* `single`: one shot after the other, with real results. Slow, and simple enough to be the referee
* `exact`: the exact logical error rate of small programs, as a sum over all paths, results and faults
"""

from .exact import PathSum
from .program import Bit, Dynamic, Machine, dynamic
from .single import run

__all__ = ["Bit", "Dynamic", "Machine", "PathSum", "dynamic", "run"]
