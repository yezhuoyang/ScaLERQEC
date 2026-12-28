"""A lower end of the logical error rate from walks through the strip of a surface code.

Take a walk of edges from one side of the matching graph to the other one and split it into two
parts. The faults on one part and the faults on the other part have the same syndrome, and exactly
one of the two sets flips the observable, so every decoder that reads only the strip is wrong for one
of them. The lower end adds up the probabilities of such pairs over all walks. So that no set of
faults counts twice, each set has at most one *reading*, the best list of faults by a rule, and a
walk counts only if both parts are the readings of what happens; the price of all *rivals*, other
lists that are at least as good, is taken off.

There are two lower ends. The first one, ``walks_strip_bound``, holds for each decoder that reads
only the detectors of the strip, as matching does. A decoder that also reads the other detectors can
be better than that. The second one, ``walks_every_bound``, holds for every decoder, but it is
smaller: it counts only the faults that no detector outside the strip sees. At distance 3 with 3
rounds and noise 1e-3 the first one is 6.7071e-4 and the second one 2.7309e-4, and the best decoder
of all detectors has the rate 6.1010e-4: it is better than each decoder that reads only the strip.
With ``shared=True`` the second one also counts pairs of faults that look the same to the other
detectors, and becomes 4.4469e-4.

A lower end for less noise is one for the circuit, too, because a decoder can add noise itself. For
strong noise :func:`best_walks` therefore uses only a part of it.

The modules follow the Lean files: :mod:`.grid` is ``Sheet``, :mod:`.reach` is ``Blocks``,
:mod:`.limits` is ``Bounds``, :mod:`.ruler` is ``Ruler``, :mod:`.doors` is ``Doors``,
:mod:`.classes` is ``Classes``, :mod:`.forms` is ``Forms``, :mod:`.table` is ``Account``, ``Bulk``,
``Rivals`` and ``Balance``, and :mod:`.flips` is ``AsFlips``. For ``shared=True`` :mod:`.marks` is
``ToldCircuit`` and :mod:`.shares` is ``ToldRoute``. This package only searches; what it
computes is data that Lean's kernel checks, so an error here cannot lead to a wrong theorem.
"""

from .proof import Walks, best_walks, find_walks, prove_walks, write_walks

__all__ = ["Walks", "best_walks", "find_walks", "prove_walks", "write_walks"]
