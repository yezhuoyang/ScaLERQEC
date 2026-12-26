==================================
ScaLERQEC Documentation
==================================

**ScaLERQEC** (Scalable Logical Error Rate Estimation for Quantum Error Correction)
estimates the logical error rate (LER) of noisy Clifford circuits, also where failures
are far too rare for plain simulation.

Getting Started
===============

.. code-block:: bash

   pip install scalerqec

Give it a circuit, and noise if the circuit has none:

.. code-block:: python

   import stim
   from scalerqec import SI1000NoiseModel, logical_error_rate

   ideal = stim.Circuit.generated("surface_code:rotated_memory_z", distance=5, rounds=5)
   result = logical_error_rate(ideal, noise=SI1000NoiseModel(1e-4))
   print(result)                      # LER = 5.266e-07, 95 % interval [5.17e-07, 5.41e-07], and how it was found

:func:`~scalerqec.auto.logical_error_rate` chooses the decoder and the method, and checks itself with a second method. The
methods can also be used alone. The guide to `rare events
<https://github.com/yezhuoyang/ScaLERQEC/blob/main/docs/rare_events.md>`_ says what each of them assumes:

.. code-block:: python

   from scalerqec import rare

   circuit = SI1000NoiseModel(0.001).apply(ideal)
   experiment = rare.Experiment(circuit)   # decoder: PyMatching if it suits the circuit, otherwise BP+OSD
   print(rare.monte_carlo(experiment, seconds=10))
   print(rare.ladder(experiment, seconds=10))

A memory experiment of another code takes one line, for example ``codes.surface_code(7).memory(7)``. The guide to
`code families, noise models and thresholds <https://github.com/yezhuoyang/ScaLERQEC/blob/main/docs/codes.md>`_ has the list.

The `tutorials <https://github.com/yezhuoyang/ScaLERQEC/tree/main/tutorials>`_ explain the package step by step, and show how to reproduce the
results of published papers.

If you only need samples, use the same calls as with Stim:

.. code-block:: python

   from scalerqec import CompiledDetectorSampler

   sampler = CompiledDetectorSampler(circuit)
   detectors, observables = sampler.sample(1_000_000, separate_observables=True, bit_packed=True)

Modules
=======

:mod:`scalerqec.auto`
   The front door, ``logical_error_rate``.

:mod:`scalerqec.rare`
   LER of any noise model by Monte Carlo, stratified sampling, importance sampling, splitting
   and the ladder; exact values for small circuits; ``cross_check``.

:mod:`scalerqec.sampling`, :mod:`scalerqec.decoding`
   The fast exact sampler, and one interface for all decoders.

:mod:`scalerqec.codes`, :mod:`scalerqec.thresholds`, :mod:`scalerqec.equivalence`
   Families of codes with their circuits, thresholds, and the comparison of two noisy circuits.

:mod:`scalerqec.schemes`, :mod:`scalerqec.postselection`
   Ways to measure the checks of a code, and what discards a shot.

:mod:`scalerqec.logical`, :mod:`scalerqec.factories`
   Programs of logical operations: gates, lattice surgery, distillation and magic state cultivation.

:mod:`scalerqec.diagnosis`, :mod:`scalerqec.comparison`, :mod:`scalerqec.curves`
   Why a circuit fails and what would help, tests of designs against each other, and curves for families of codes, all with
   interactive pages.

:mod:`scalerqec.cli`, :mod:`scalerqec.mcp`, :mod:`scalerqec.tasks`, :mod:`scalerqec.expressions`
   The command line, the MCP server for AI agents, the functions behind both, and the short texts that they read.

:mod:`scalerqec.QEC`
   Stabilizer codes, circuits for them, and noise models (SID, SD6, SI1000, EM3).

:mod:`scalerqec.Stratified`
   ``Scaler``: failure rates by the number of faults, the S-curve, profiles that can be
   evaluated at any physical error rate, and certified polynomials for general noise.

:mod:`scalerqec.Monte`, :mod:`scalerqec.Symbolic`
   Plain Monte Carlo, and exact polynomials for small circuits.

:mod:`scalerqec.Analysis`
   Which kinds of faults cause the failures of a memory experiment (hotspots). :mod:`scalerqec.diagnosis` does this and more for any circuit.

:mod:`scalerqec.Clifford`, :mod:`scalerqec.qepg`
   The original implementation of the error propagation graph (QEPG) in Python and in C++.
   It is independent of the new sampler, and the tests compare the two.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   profiles
   api/modules
