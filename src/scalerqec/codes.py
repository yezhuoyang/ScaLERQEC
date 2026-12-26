"""Families of codes in a few lines, each with check matrices, a proven gate schedule and ready
circuits.

.. code-block:: python

    from scalerqec import SD6NoiseModel, codes, logical_error_rate

    code = codes.mitten_code("[[150,30,10]]")               # or surface_code(5), bicycle_code("[[144,12,12]]"), ...
    circuit = code.memory(rounds=3)                         # without noise
    print(logical_error_rate(circuit, noise=SD6NoiseModel(0.003), seconds=10))

A new code is an expression. Over any finite group:

.. code-block:: python

    c, y = codes.semidirect(codes.cyclic(7, "c"), codes.cyclic(3, "y"), 2).generators     # y c y^-1 = c^2
    code = codes.lifted_product([[1 + c, c + y]], [[y + c**3, 1 + y]])
    print(code, code.distance_bounds())

* Named families: :func:`surface_code`, :func:`planar_code`, :func:`toric_code`, :func:`color_code`,
  :func:`bicycle_code`, :func:`quasi_cyclic_code`, :func:`mitten_code`
* Products of your own matrices: :func:`hypergraph_product`, :func:`lifted_product`,
  :func:`two_block_code`
* Two check matrices are a code, too: ``CheckMatrices(hx, hz)``
* Every code has a memory experiment, ``code.memory(rounds)``, and if some of its checks are
  redundant, a stability experiment, ``code.stability(rounds)``, for example
  :func:`stability_patch`. :func:`with_cz` writes them with CZ and H gates.
* Codes made of parity measurements, whose detectors and logical operators are found for you:
  :class:`MeasurementCode` takes the layers of measurements. :func:`honeycomb_code`,
  :func:`planar_honeycomb_code` and :func:`floquet_code` use it.
* Groups for lifted products: :func:`cyclic`, :func:`direct_product`, :func:`semidirect`,
  :func:`dihedral`, :func:`symmetric`, :func:`alternating`, :func:`permutation_group`,
  :class:`Group`

A schedule is used only after a proof that it measures the checks, and checks that do not commute
are refused. That lifted products commute for every finite group is a theorem in
verified/prob/ScalerProb/Families.lean.
"""

from .QEC.families import (
    color_code,
    mitten_code,
    planar_code,
    quasi_cyclic_code,
    regular_checks,
    stability_patch,
    surface_code,
    toric_code,
    two_block_code,
)
from .QEC.floquet import MeasurementCode, floquet_code, honeycomb_code, planar_honeycomb_code
from .QEC.groups import (
    Group,
    Sum,
    all_words,
    alternating,
    cyclic,
    dihedral,
    direct_product,
    permutation_group,
    semidirect,
    symmetric,
)
from .QEC.ldpc import (
    CheckMatrices,
    bicycle_code,
    css_memory,
    css_phenomenological,
    css_stability,
    hypergraph_product,
    lifted_product,
    logical_operators,
)
from .QEC.native import with_cz

__all__ = [
    "CheckMatrices",
    "Group",
    "MeasurementCode",
    "Sum",
    "all_words",
    "alternating",
    "bicycle_code",
    "color_code",
    "css_memory",
    "css_phenomenological",
    "css_stability",
    "cyclic",
    "dihedral",
    "direct_product",
    "floquet_code",
    "honeycomb_code",
    "hypergraph_product",
    "lifted_product",
    "logical_operators",
    "mitten_code",
    "permutation_group",
    "planar_code",
    "planar_honeycomb_code",
    "quasi_cyclic_code",
    "regular_checks",
    "semidirect",
    "stability_patch",
    "surface_code",
    "symmetric",
    "toric_code",
    "two_block_code",
    "with_cz",
]
