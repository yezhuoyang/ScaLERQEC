"""Exact logical error rates of small circuits, to check all sampling methods::

    from scalerqec.Symbolic import SymbolicLERcalc

    calc = SymbolicLERcalc()
    calc.calculate_LER_from_file("stimprograms/small/simple", pvalue=0.001)
    calc.evaluate_LER(0.01)   # the same circuit and decoder at another error rate
    calc.polynomial()         # the logical error rate as a polynomial in p

:mod:`~scalerqec.Symbolic.symbolicLER` says which noise this works for. :mod:`~scalerqec.Symbolic.symbolic` is a worked
example of the method.
"""

from .symbolicLER import SymbolicLERcalc

__all__ = ["SymbolicLERcalc"]
