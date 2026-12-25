"""Codes, noise models and the circuits of memory experiments.

* :class:`StabCode`: a stabilizer code with its checks and logical operators. It compiles a
  memory experiment with the extraction scheme "Standard", "Flag", "Shor" or "Knill".
* :class:`RepetitionCode`, :class:`SurfaceCode`, :class:`steaneCode`, :class:`ShorCode`,
  :class:`fivequbitCode`: ready-made codes.
* :func:`css_memory`: a memory experiment for any CSS code, from its two check matrices.
  :func:`bicycle_code` has the published bivariate bicycle codes with their circuit,
  :func:`hypergraph_product` multiplies two classical codes, :func:`lifted_product` two
  matrices over any finite group, and :func:`logical_operators` finds the logical operators.
  :mod:`scalerqec.codes` has all families of codes. :func:`css_phenomenological` is an
  experiment without gates.
* :class:`NoiseModel` and the published models :class:`SD6NoiseModel`,
  :class:`SI1000NoiseModel` and :class:`EM3NoiseModel`; :class:`SIDNoiseModel` is the model
  of the ScaLER paper, and :class:`CustomNoiseModel` takes any channels. They work on every
  Stim circuit, also on your own.
* :func:`circuit_distance`: the smallest number of faults of a noisy circuit that flips a
  logical result without a detector noticing it. :func:`distance_bounds` gives what is proven
  if the search is too large.
* :class:`IRAnalyzer`, :class:`LogicalOperatorAnalyzer`, :class:`DistanceAnalyzer`: check a
  code before you use it.
* :func:`auto_label_from_stabcode`, :func:`auto_label_from_circuit`: name the kind of every
  noise location (data, hook, measurement, ghost).

``docs/noise_models.md`` and ``docs/qstabir_noise_and_schemes.md`` have the exact rules.
"""

from .analyzer import DistanceAnalyzer, IRAnalyzer, LogicalOperatorAnalyzer
from .autolabel import auto_label_from_circuit, auto_label_from_stabcode
from .distance import circuit_distance, distance_bounds
from .ldpc import (
    CheckMatrices,
    bicycle_code,
    css_memory,
    css_phenomenological,
    hypergraph_product,
    lifted_product,
    logical_operators,
)
from .noisemodel import (
    CustomNoiseModel,
    EM3NoiseModel,
    NoiseModel,
    SD6NoiseModel,
    SI1000NoiseModel,
    SIDNoiseModel,
)
from .qeccircuit import StabCode
from .small import ShorCode, fivequbitCode, steaneCode
from .surface import RepetitionCode, SurfaceCode

__all__ = [
    "StabCode",
    "circuit_distance",
    "distance_bounds",
    "RepetitionCode",
    "SurfaceCode",
    "css_memory",
    "css_phenomenological",
    "bicycle_code",
    "hypergraph_product",
    "lifted_product",
    "logical_operators",
    "CheckMatrices",
    "CustomNoiseModel",
    "NoiseModel",
    "SD6NoiseModel",
    "SI1000NoiseModel",
    "EM3NoiseModel",
    "SIDNoiseModel",
    "IRAnalyzer",
    "LogicalOperatorAnalyzer",
    "DistanceAnalyzer",
    "fivequbitCode",
    "steaneCode",
    "ShorCode",
    "auto_label_from_circuit",
    "auto_label_from_stabcode",
]
