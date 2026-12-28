# Scaler: failures sorted by the number of faults

Few faults are common, and nearly always harmless. Many faults are rare, and often fatal. `Scaler` measures how often a shot with n
faults fails, f(n), for every n that matters, and adds up:

logical error rate = sum over n of P(n faults) · f(n)

<p align="center">
  <img src="../Figures/diagra.png" alt="diag" width="550"/>
</p>
<p align="center">
  <em>Figure 1: How f(n) is sampled: put n random faults into the circuit, see which detectors they flip, decode, and count the failures.</em>
</p>

```python
from scalerqec import Scaler

scaler = Scaler(time_budget=60)  # seconds
scaler.calculate_LER_from_file(
    "stimprograms/surface/surface7",
    pvalue=0.001,
    codedistance=7,
    figname="Figures/Surface7_ScaLER",
    titlename="Surface code, d = 7",
)
print(scaler.estimate.low, scaler.estimate.high)  # the 95 % interval
```

It prints:

```
LER = 9.229e-05, 95 % interval [9.212e-05, 9.247e-05]
  event: L ≠ c: the observable L0 is not what the decoder answers, c
  method: min_weight. Plain Monte Carlo would need about 1e+10 shots for this accuracy, 18 hours here; min_weight took 40 s.
  check: Monte Carlo gives 0.000144 [9.2e-05, 0.00022] and min_weight 9.23e-05 (z = -2.0)
  check: the ladder gives 9.53e-05 [8.7e-05, 0.00011] and min_weight 9.23e-05 (z = -0.7)
  check: at 2.55 times the noise, Monte Carlo gives 0.00379 [0.0033, 0.0044] and the ladder 0.00382 (z = 0.1)
  noise: SIDNoiseModel, p = 0.001; decoder: PyMatching; 53 s
  note: 3 faults can cause a failure, in 3e-08 of the cases: fewer than one would expect for distance 7
  S-curve: onset n0 = 4, sweet spot n = 17, R^2 = 0.9997
  for comparison only, extrapolated from the strata with n >= 17: 8.82e-05 [7.3e-05, 1.1e-04]
  time: 53 s for the logical error rate, 6 s for the curve
  saved Figures/Surface7_ScaLERfinal.pdf, Figures/Surface7_ScaLERfinal_Scurve.pdf and Figures/Surface7_ScaLERiteration_log.json
9.212241409692626e-05 9.246827474990522e-05
```

| <img src="../Figures/Surface7_ScaLERfinal.png" alt="log(0.5/f - 1) over the number of faults" width="400"/> | <img src="../Figures/Surface7_ScaLERfinal_Scurve.png" alt="S-curve" width="400"/> |
|:---:|:---:|
| *Figure 2: log(0.5/f(n) − 1), which shows rare failures* | *Figure 3: The S-curve f(n)* |

* **The method.** `Scaler` asks `logical_error_rate`, which tries plain Monte Carlo and the methods for rare failures on your circuit,
  lets the best one run, and checks its result with others. The output says what it chose, and why. A tenth of the time goes into
  strata (shots with the same n) that only the pictures need.
* **The input.** A file, a `stim.Circuit`, its text, or a detector error model. `pvalue` replaces the noise that is written in the
  circuit by uniform depolarizing noise (`SIDNoiseModel`); without it, the noise in the circuit is simulated. For codes and noise models there is
  `scaler.calculate_LER_from_StabCode(SurfaceCode(7), SI1000NoiseModel(0.001))`.
* **n** counts the fault events that the decoder or an observable can notice. In a surface code these are about half of all faults.
* **The S-curve** is fitted to the measured f(n), for the picture. The logical error rate does not depend on it. The line "for comparison
  only" says what the curve would give if only the strata from the *sweet spot* upwards were known, where at least one shot in a hundred
  fails. [docs/scurve.md](scurve.md) says how far such an extrapolation can be trusted.

## Measure once, plot the logical error rate over p

The strength of the noise only changes how often n faults occur, not f(n). So one measurement is enough for a whole curve:

```python
import numpy as np
from scalerqec import LERProfile, Scaler

profile = Scaler(time_budget=60).profile_from_file(
    "stimprograms/surface/surface3",
    codedistance=3,
    decoder_reference_p=0.001,
)
profile.save("surface3-profile.json")

p = np.geomspace(1e-5, 0.02, 100)
curve = profile.curve(p)  # curve.ler with its 95 % interval, curve.low to curve.high
ax = profile.plot(p)
ax.figure.savefig("ler-vs-p.pdf")

profile = LERProfile.load("surface3-profile.json")  # another day, without sampling
print(profile.evaluate(0.0005))
```

The decoder stays the one for `decoder_reference_p`. A profile of other noise, `profile_from_file(circuit, noise=SI1000NoiseModel(0.001))`,
takes `scale=0.1` instead of p: a factor for all rates of the noise. [The guide to profiles](profiles.rst) has more.

## LDPC codes

If PyMatching does not suit a circuit, `Scaler` takes the BP+OSD decoder of this package by itself:

```python
from scalerqec import Scaler, SIDNoiseModel
from scalerqec.QEC import bicycle_code

circuit = bicycle_code("[[72,12,6]]").memory(
    rounds=6, detectors="Z"
)  # the detectors of the Z checks only
scaler = Scaler(time_budget=60)
scaler.calculate_LER_from_file(
    circuit,
    noise=SIDNoiseModel(0.001),
    figname="BBCode",
    titlename="BB code [[72, 12, 6]]",
)
```

```
LER = 1.858e-04, 95 % interval [1.76e-04, 1.97e-04]
  event: L ≠ c: at least one of the 12 observables L0 to L11 is not what the decoder answers, c
  method: stratified. Plain Monte Carlo would need about 7e+06 shots for this accuracy, 56 s here; stratified sampling took 45 s.
  check: Monte Carlo gives 0.000111 [7.1e-05, 0.00017] and stratified sampling 0.000186 (z = 2.2)
  check: the ladder gives 0.000215 [0.00014, 0.0004] and stratified sampling 0.000186 (z = -0.7)
  check: at 2.93 times the noise, Monte Carlo gives 0.0133 [0.012, 0.015] and the ladder 0.0133 (z = -0.0)
  noise: SIDNoiseModel, p = 0.001; decoder: BP+OSD (PyMatching would ignore errors that flip more than two detectors); 52 s
  S-curve: onset n0 = 4, sweet spot n = 12, R^2 = 0.9952
  for comparison only, extrapolated from the strata with n >= 12: 1.28e-04 [9.1e-05, 1.9e-04]
  time: 52 s for the logical error rate, 6 s for the curve
  saved BBCodefinal.pdf, BBCodefinal_Scurve.pdf and BBCodeiteration_log.json
```

* A shot fails if one of the 12 logical qubits fails.
* Nobody knows beforehand how many faults it takes to make BP+OSD fail. So the curve is fitted for every number that is possible, and
  its interval covers all that agree with the data.
* `ScalerLDPC` (in `scalerqec.Stratified`) takes BP+OSD also where matching would do. With one of the options `max_bp_iters`,
  `bp_method`, `osd_method` and `osd_order` it uses the decoder of the package `stimbposd` instead (`pip install ".[ldpc]"`), to compare. For `stimprograms/ldpc/bbcode_72_12_6_rounds18` at p = 0.001 and in one minute, that one decoded 1,850
  shots (`max_bp_iters=20, osd_order=0`: 3.2e-3, interval [1.2e-3, 7.0e-3]), and the one of this package 710,000 (2.11e-3, [2.00e-3, 2.21e-3]).
* Larger codes, and codes of your own: [docs/scale.md](scale.md).
