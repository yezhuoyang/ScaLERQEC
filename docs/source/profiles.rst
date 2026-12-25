Measure once, know the logical error rate at every noise strength
=================================================================

The logical error rate is a sum over the number n of faults in a shot::

   LER = sum over n of P(n faults) f(n),      f(n) = P(failure | n faults)

The strength of the noise only changes how often n faults occur. How many of these shots fail does not depend on it, as
long as the decoder stays the same. So it is enough to measure f(n) once. A profile keeps the result, with its errors:

.. code-block:: python

   import numpy as np
   from scalerqec import LERProfile, Scaler

   scaler = Scaler(time_budget=60)
   profile = scaler.profile_from_file("stimprograms/surface/surface3", codedistance=3, decoder_reference_p=0.001)
   profile.save("surface3-profile.json")

   p = np.geomspace(1e-5, 0.02, 100)
   curve = profile.curve(p)           # curve.ler, with the 95 % interval from curve.low to curve.high
   ax = profile.plot(p)
   ax.figure.savefig("ler-vs-p.pdf")

   profile = LERProfile.load("surface3-profile.json")
   print(profile.evaluate(0.0005))    # one number; an array of p gives an array of the same shape

To evaluate takes no samples. ``Scaler.calculate_LER_curve_from_file(circuit, p_values)`` does both steps, and
``Scaler.get_profile()`` returns the profile behind the last logical error rate.

What is measured
----------------

``profile_from_file`` measures f(n) with the ladder of :mod:`scalerqec.rare`, from the smallest number of faults that can
fail up to the numbers that matter at 20 times ``decoder_reference_p``, so that the results are good from a hundredth to
20 times this p. For circuits with up to 10 detectors and observables that matter, f(n) is computed exactly. No f(n) is
taken to be zero because of the distance of the code: ``codedistance`` is for the remarks in the output, and it tells
where the fitted curve begins if nothing else does.

There is a limit of 4000 faults per shot. If 20 times ``decoder_reference_p`` means more than that, the range ends earlier:
``profile.max_p`` tells where. If there are more at ``decoder_reference_p`` itself, the circuit is refused.

A large code needs more time for a profile than for one logical error rate, because the ladder has to begin where failures are
frequent, at much stronger noise. For ``stimprograms/surface/surface17`` (51 rounds) at p = 0.001, three minutes were not enough:
the program asked for ten. If the time is too short, there is no profile, and an error says how much more is needed at least.

n counts the fault *events* that the decoder or an observable can notice. That is not the weight w of the ScaLER paper,
which counts all faulty places: with matching, a surface code notices about half of all faults.

The decoder is made for ``decoder_reference_p`` and is not changed. A curve over p therefore belongs to one fixed decoder.
If your decoder knows p, it can do better far away from the reference: at p = 1e-4, a decoder that is made for p = 0.01
gives the surface code with d = 5 three times the logical error rate of the right one.

Other noise
-----------

For uniform depolarizing noise, a change of p multiplies the rates of all faults by the same factor. This is only roughly
true for other noise models. Their profiles do not accept p, but ``scale``, a factor for all rates of the noise that was
measured:

.. code-block:: python

   from scalerqec import SI1000NoiseModel

   profile = scaler.profile_from_file("stimprograms/surface/surface3", noise=SI1000NoiseModel(0.001))
   print(profile.evaluate(scale=[1, 0.5, 0.1]))

With ``decoder_reference_p=None`` and without ``noise``, the noise that is written in the circuit is measured.

Errors
------

``curve`` returns the interval of every value. It contains the errors of the samples and of everything that was not
measured:

* ``modeled_ler`` is the part of the value for which f(n) was not measured but taken from the fitted S-curve, or
  interpolated if there is no curve. ``modeled_probability_mass`` is the probability of these n. ``evaluate`` warns if
  this part is larger than a tenth, and ``plot`` draws the line dashed.
* ``evaluate`` and ``plot`` refuse noise that is so strong that numbers of faults matter for which there is no entry.
  ``profile.max_p`` and ``profile.max_scale`` say where this begins; ``curve`` adds their weight to ``high``.
* ``evaluate`` warns if the ends of the interval differ by more than a factor of 10.

One thing is in the interval only if it is less than a tenth of the value: failures with fewer faults than all that were met.
If nothing excludes them (for matching, the circuit tells how many faults it takes), ``possible`` is what they could add, a
95 % limit. The weaker the noise, the more they matter. If it is more than a tenth, ``evaluate`` warns, and ``plot`` shows it as
a second, lighter band.

``profile.conditional_ler`` is f(n), ``profile.interval`` its 95 % intervals, ``profile.modeled_weights`` says which values
were not measured, and ``profile.metadata`` names the circuit (by its SHA-256), noise, decoder and method. Its entry
"sources" says how every f(n) was found.

Files of version 1.1 can still be loaded. Their f(w) belong to numbers w of faulty places. If they contain values from the
S-curve of that version, the intervals are wide, because these values can be wrong by large factors.

``profile.to_polynomial()`` writes the logical error rate for uniform noise as a polynomial in p.

Classes
-------

.. automodule:: scalerqec.Stratified.profile
   :members: LERProfile, LERCurve
