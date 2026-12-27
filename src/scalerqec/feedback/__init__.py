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

The same in a text, where ``IF`` and ``WHILE`` are added to Stim's language (`scalerqec.language.clifford`
has all of it):

.. code-block:: python

    cat = dynamic('''
        LET bad = 1
        WHILE bad MAX 100 {
            R 0 1 2 3 4
            H 0
            CX 0 1 1 2 2 3 0 4 3 4
            bad = M 4
        }
    ''')

There every ``IF``, ``WHILE`` and ``DECODE`` ends a time step. All else about bits takes no time, but
``CX a 3`` also ends one if ``a`` is not a sum of results of this step, because it then acts between
two pieces of the circuit.

A program that names no syndrome corrects its errors itself, for example with tables in `c.compute`.
Its observables count as they are. If it names the results of checks with `c.syndrome(...)`, every
path gets a decoder of its own, which sees what was measured on this path. `c.decode(...)` asks the
decoder in the middle of the program: a decoder in the loop.

**The number of paths decides what a decoder costs.** To make one takes some milliseconds for a small
path and about 35 ms for one with 150 results, and with n decisions a program has up to 2^n paths. Only
paths that shots take count, and these are few at low noise: a run warns if it needs thousands of
decoders. A program that corrects itself does not have this cost. There paths join again after every
decision as soon as nothing that the program still reads differs.

The modules:

* `program`: what users write, `dynamic` and the methods of its first argument
* `text`: makes such a function out of a text
* `reading`: runs such a function once for each path, and keeps the pieces of the circuit between two
  decisions
* `paths`: the detectors and the decoder of a path
* `inside`: programs that ask a decoder themselves, with `anchor` for logical values that are random
* `fast`: many shots, played by the C++ engine
* `single`: one shot after the other, with real results. Slow, and simple enough to be the referee
* `experiment`: the same shots for the methods of `scalerqec.rare`, and with them for
  `logical_error_rate`
* `diagnosis`: what `scalerqec.diagnose` says about a program
* `exact`: the exact logical error rate of small programs, as a sum over all paths, results and faults
"""

from .exact import PathSum
from .program import Bit, Dynamic, Machine, dynamic
from .single import run

__all__ = ["Bit", "Dynamic", "Machine", "PathSum", "dynamic", "run"]
