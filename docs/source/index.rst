==================================
ScaLERQEC Documentation
==================================

**ScaLERQEC** (Scalable Logical Error Rate Estimation for Quantum Error Correction)
estimates the logical error rate (LER) of noisy Clifford circuits, also where failures
are far too rare for plain simulation.

Getting Started
===============

Any Stim circuit with noise will do. This one gets the SI1000 noise model, and its LER is
measured in two ways:

.. code-block:: python

   import stim
   from scalerqec import SI1000NoiseModel, rare

   ideal = stim.Circuit.generated("surface_code:rotated_memory_z", distance=5, rounds=5)
   circuit = SI1000NoiseModel(0.001).apply(ideal)

   experiment = rare.Experiment(circuit)   # decoder: PyMatching if it suits the circuit, otherwise BP+OSD
   print(rare.monte_carlo(experiment, seconds=10))
   print(rare.ladder(experiment, seconds=10))

``ladder`` still works where ``monte_carlo`` would have to wait for years. The guide to
`rare events <https://github.com/yezhuoyang/ScaLERQEC/blob/main/docs/rare_events.md>`_ says
what each method assumes and how to let them check each other.

If you only need samples, use the same calls as with Stim:

.. code-block:: python

   from scalerqec import CompiledDetectorSampler

   sampler = CompiledDetectorSampler(circuit)
   detectors, observables = sampler.sample(1_000_000, separate_observables=True, bit_packed=True)

Modules
=======

:mod:`scalerqec.rare`
   LER of any noise model by Monte Carlo, stratified sampling, importance sampling, splitting
   and the ladder; exact values for small circuits; ``cross_check``.

:mod:`scalerqec.sampling`, :mod:`scalerqec.decoding`
   The fast exact sampler, and one interface for all decoders.

:mod:`scalerqec.codes`, :mod:`scalerqec.thresholds`, :mod:`scalerqec.equivalence`
   Families of codes with their circuits, thresholds, and the comparison of two noisy circuits.

:mod:`scalerqec.QEC`
   Stabilizer codes, circuits for them, and noise models (SID, SD6, SI1000, EM3).

:mod:`scalerqec.Stratified`
   The ScaLER algorithm: failure rates by the number of faults, S-curves, profiles that can be
   evaluated at any physical error rate, and certified polynomials for general noise.

:mod:`scalerqec.Monte`, :mod:`scalerqec.Symbolic`
   Plain Monte Carlo, and exact polynomials for small circuits.

:mod:`scalerqec.Analysis`
   Which kinds of faults cause the failures (hotspots).

:mod:`scalerqec.Clifford`, :mod:`scalerqec.qepg`
   The original implementation of the error propagation graph (QEPG) in Python and in C++.
   It is independent of the new sampler, and the tests compare the two.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   profiles
   api/modules
