# Validation of general noise

`LinearNoiseModel` was compared with exact answers, with Stim, and with another method for small rates. This page shows what was compared, the results and the cost.
The references come from Pauli algebra, from Stim's error model and from Stim's sampler, which do not use the code that is tested, and from the ladder of `scalerqec.rare`, which shares only the compiled circuit with it: what every fault flips.

| Question | Test | Result |
|---|---|---|
| Are the rates right? | seven kinds of noise on seven small codes, against exact rates | all 392 rates lie inside their intervals; the 143 rates without statistical error agree to 4e-15 |
| | SD6, SI1000 and EM3 on twelve complete circuits, against exact rates | all 36 rates lie inside their intervals; the largest difference is 2.9 %, and 10 % were allowed |
| | ten larger circuits, against Stim | nine rates agree within 1.1 standard errors; the tenth differs by 3.0, [by chance](#larger-circuits-against-stim): with twelve times as many shots by 0.7 |
| | five small rates of surface codes, down to 5e-7, against the ladder | all five agree within 1.4 standard errors |
| | 43 stored circuits with up to 100,000 noise locations, against exact rates | all 86 rates lie inside their intervals; the largest difference is 4.7 %, and 10 % were allowed |
| Do the intervals hold? | 1,500 runs with other seeds | all intervals hold in all 1,500 runs, also with 50 % confidence |
| Are the standard errors of `sample_profile` right? | 600 runs with other seeds | yes, where the program calls the estimate reliable |
| What does it cost? | surface codes with SI1000 noise, to 10 % | [see below](#cost) |

Everything was measured on 23 December 2026 with Python 3.13, Stim 1.15 and PyMatching 2.4, on one core of an Intel Core i9-13900F. To repeat it, in the root of the
repository:

```text
python -m benchmark.general_noise_validation --quick              every part in small
python -m benchmark.general_noise_validation families circuits    one part or several
```

The quick run takes about 20 s of CPU time, `families` and `circuits` 10 s each, the other parts between 2 and 7 minutes.

## Seven kinds of noise on small codes

The codes are the five-qubit code, Steane's code, Shor's code, the surface code with nine qubits, and repetition codes with 3, 5 and 7 qubits. The data qubits get
noise once, then all stabilizers and the logical operator are measured without errors (except in the last kind). The exact rate follows from which Pauli operators
commute, without any simulator. The decoder is a table with the more likely logical outcome for every syndrome at p = 0.05.

| Name | Noise |
|---|---|
| uniform_single | `DEPOLARIZE1(p)` on every qubit |
| nonuniform_single | X, Y and Z with the shares 0.1, 0.2 and 0.7, with total p/4, p or 2p, depending on the qubit |
| mixed_depolarizing | `DEPOLARIZE1(p/5)` on every qubit, `DEPOLARIZE2(1.5p)` or `DEPOLARIZE2(p/2)` on pairs |
| biased_two_qubit | `DEPOLARIZE1(p/5)` on every qubit, and on pairs errors of total 1.5p or p/2, 66 % of them ZZ and 21 % XX |
| correlated_else | `DEPOLARIZE1(p/5)` on every qubit, and on pairs a chain of XX, ZY and IZ with `ELSE_CORRELATED_ERROR` |
| heralded_pauli | I, X, Y and Z with the shares 0.3, 0.1, 0.2 and 0.4, with total p/4, p or 2p. The decoder does not see the heralds |
| readout | no error on the data; the measurements are wrong with p/2, p or 1.5p |

Every circuit was calculated twice: at five p from 1e-4 to 0.15 with 100,000 decoder calls for the histories with few faults, and at three p from 0.01 to 0.15 with only 100, so that random shots are needed.

| noise | exact rate inside the interval | rates for which all histories were judged | their largest relative error | rates with a standard error |
|---|---|---|---|---|
| uniform_single | 56 of 56 | 23 | 2e-15 | 28 |
| nonuniform_single | 56 of 56 | 23 | 4e-15 | 25 |
| mixed_depolarizing | 56 of 56 | 10 | 1e-15 | 33 |
| biased_two_qubit | 56 of 56 | 10 | 2e-15 | 33 |
| correlated_else | 56 of 56 | 10 | 2e-15 | 28 |
| heralded_pauli | 56 of 56 | 23 | 4e-15 | 30 |
| readout | 56 of 56 | 44 | 2e-15 | 6 |

If all histories can be judged, the result has no statistical error, and only rounding errors are left. For the rates with a standard error, z is (estimate - exact rate) / standard error. It should have the mean 0 and the standard deviation 1, and has +0.13 ± 0.13 and 0.94.
Of the other 66 rates 60 need no shots, because the histories that were not judged cannot change them by more than the 10 % that were allowed. Six have shots, but no standard error (it is `nan`): the 20,000 shots
do not suffice for the repetition code with seven qubits, because failures that they did not see could add more than a tenth.

## Complete circuits with SD6, SI1000 and EM3 noise

These circuits have at most 17 detectors and observables. Stim's error model gives the exact probability of all their outcomes. (It describes depolarizing noise and flips without an approximation.) The decoder is PyMatching for the repetition and surface codes, and a
table of the more likely outcome for the others. Both are made for p = 0.01. One run gives all three rates, to 10 % with 99 % confidence. For EM3, whose probabilities are not proportional to p, there is one model for every p.

| circuit | noise | exact rate at p = 0.0001, difference of the estimate | exact rate at p = 0.001, difference of the estimate | exact rate at p = 0.01, difference of the estimate | random shots | exact rate inside the interval |
|---|---|---|---|---|---|---|
| repetition code, d = 5, 2 rounds | SD6 | 6.1554e-10, -0.0038 ± 0.024 % | 6.1142e-07, -0.038 ± 0.23 % | 5.6773e-04, +0.32 ± 1.7 % | 4,438 | 3 of 3 |
| repetition code, d = 5, 2 rounds | SI1000 | 1.3790e-08, -0.0012 ± 0.017 % | 6.1674e-06, -0.019 ± 0.34 % | 5.3393e-03, +0.12 ± 1.8 % | 13,547 | 3 of 3 |
| surface code, d = 3, 2 rounds | SD6 | 1.4805e-05, +0.016 ± 0.065 % | 1.4196e-03, +0.11 ± 0.56 % | 9.3255e-02, +1.7 ± 1.8 % | 8,669 | 3 of 3 |
| surface code, d = 3, 2 rounds | SI1000 | 1.9490e-05, -0.032 ± 0.09 % | 1.8715e-03, -0.37 ± 0.74 % | 1.2154e-01, -2.9 ± 1.8 % | 8,669 | 3 of 3 |
| color code, d = 3, 3 rounds | SD6 | 3.8618e-04, -0.0094 ± 0.0071 % | 7.6261e-03, -0.38 ± 0.29 % | 2.1684e-01, -1.9 ± 1.8 % | 2,272 | 3 of 3 |
| color code, d = 3, 3 rounds | SI1000 | 3.3859e-04, +0.0059 ± 0.0052 % | 5.5335e-03, +0.31 ± 0.26 % | 1.6829e-01, +2.2 ± 1.9 % | 2,272 | 3 of 3 |
| Steane code, 2 rounds | SD6 | 3.1673e-04, -0.3 ± 0.3 % | 5.1605e-03, -1.4 ± 1.5 % | 1.5799e-01, -1.3 ± 1.2 % | 21,168 | 3 of 3 |
| Steane code, 2 rounds | SI1000 | 3.1214e-04, -0.15 ± 0.28 % | 4.7586e-03, -0.69 ± 1.5 % | 1.4857e-01, +0.44 ± 1.4 % | 16,934 | 3 of 3 |
| Shor code, 1 round | SD6 | 8.8165e-06, +0.052 ± 0.065 % | 8.5660e-04, +0.48 ± 0.56 % | 6.3567e-02, +0.89 ± 1.8 % | 10,837 | 3 of 3 |
| Shor code, 1 round | SI1000 | 8.7545e-06, +0.023 ± 0.052 % | 8.5470e-04, +0.2 ± 0.46 % | 6.6114e-02, +0.15 ± 1.8 % | 6,935 | 3 of 3 |
| repetition code, d = 5, 3 rounds | EM3 | 8.8467e-08, -0.36 % | 8.9197e-06, +1.7 ± 1.6 % | 9.5871e-04, -1.1 ± 1.8 % | 2,335 | 3 of 3 |
| [[9,1,3]] Bacon-Shor code, 3 rounds | EM3 | 2.2931e-04, +0.44 ± 1.2 % | 2.6715e-03, -1.1 ± 1.9 % | 5.5735e-02, +0.77 ± 2 % | 7,710 | 3 of 3 |

For the 35 rates with a standard error, z has the mean -0.00 ± 0.19 and the standard deviation 0.77.

## Larger circuits, against Stim

Here no exact rate is known. Both sides get the same number of shots and the same decoder: BP+OSD for the color code and the hypergraph product code, PyMatching for the others. "Biased pairs" is a `PAULI_CHANNEL_2` after every two-qubit gate, "E / ELSE" a chain of correlated errors.
The hypergraph product code has 16 logical qubits. Its 58 data qubits get `DEPOLARIZE1` and, in pairs, `DEPOLARIZE2`, with p/4, p or 2p depending on the qubit; the measurements are perfect.
The difference is that between the estimate and Stim's rate, with the standard error of the estimate; z counts the errors of both.

| circuit | noise | p | Stim's rate | difference of the estimate | z | shots, each | all histories judged up to this number of faults |
|---|---|---|---|---|---|---|---|
| repetition code, d = 9 | SI1000 | 0.02 | 4.263e-02 ± 1.5 % | -1.3 ± 1.5 % | -0.60 | 100,000 | 1 |
| repetition code by pairs, d = 7 | EM3 | 0.03 | 4.960e-03 ± 4.5 % | +0.18 ± 3.5 % | +0.03 | 100,000 | 1 |
| surface code, d = 5 | SD6 | 0.003 | 1.239e-02 ± 1.6 % | -1.9 ± 1.6 % | -0.83 | 300,000 | 1 |
| surface code, d = 5 | SD6 | 0.01 | 2.071e-01 ± 0.44 % | +0.36 ± 0.44 % | +0.58 | 200,000 | 1 |
| surface code, d = 5 | biased pairs | 0.005 | 1.850e-03 ± 5.2 % | -7.5 ± 4.9 % | -1.05 | 200,000 | 1 |
| surface code, d = 5 | E / ELSE | 0.005 | 2.796e-02 ± 1.3 % | -1.4 ± 1.3 % | -0.75 | 200,000 | 1 |
| surface code, d = 7 | SI1000 | 0.005 | 5.063e-02 ± 1.4 % | +1.1 ± 1.4 % | +0.55 | 100,000 | 1 |
| surface code, d = 9 | SI1000 | 0.005 | 4.738e-02 ± 1.4 % | +6.1 ± 1.5 % | +2.99 | 100,000 | 1 |
| color code, d = 5 | SD6 | 0.005 | 1.757e-01 ± 2.8 % | +0.15 ± 2.7 % | +0.04 | 6,000 | 1 |
| [[58,16,3]] hypergraph product code | mixed depolarizing | 0.01 | 7.790e-02 ± 2.4 % | -0.8 ± 0.91 % | -0.31 | 20,000 | 1 |

The row for d = 9 differs by three standard errors. This is chance, mainly in Stim's sample: it has 4,738 failures (PyMatching alone counts the same ones), where about 4,960 are to be expected.
Four comparisons with more shots and other seeds:

| circuit | Stim | `LinearNoiseModel` |
|---|---|---|
| surface code, d = 5, SI1000, p = 0.001 | (5.29 ± 0.03)e-04, 55,000,000 shots | (5.30 ± 0.04)e-04, 18,000,000 shots |
| surface code, d = 7, SI1000, p = 0.005 | 0.0516 ± 0.0003, 600,000 shots | 0.0515 ± 0.0003, 800,000 shots |
| surface code, d = 9, SI1000, p = 0.005 | 0.0496 ± 0.0002, 1,200,000 shots | 0.0495 ± 0.0002, 1,200,000 shots |
| [[58,16,3]] hypergraph product code, p = 0.01 | 0.0761 ± 0.0008, 120,000 shots | 0.0770 ± 0.0004, 80,000 shots |

## Small rates, against the ladder

To count failures takes too many shots if the rate is below 1e-5. `ladder`, one of the methods for [rare events](rare_events.md), works in another way: Markov chains draw lists of errors, and compare how often lists with n and with n + 1
errors fail. It has the compiled circuit and the decoder in common with `LinearNoiseModel`, but neither the sampler nor the likelihoods. It ran until its error was about 1 %, for d = 7 about 2 %. The circuits are rotated surface codes with d rounds, and the decoder (PyMatching) is made for the smallest p.

| surface code | p | rate by the ladder | difference of the estimate | z | random shots | all histories judged up to this number of faults |
|---|---|---|---|---|---|---|
| d = 5, SD6 | 0.0001 | 5.430e-07 ± 1 % | +0.5 ± 1.7 % | +0.25 | 3,000,000 | 2 |
| d = 5, SD6 | 0.0003 | 1.446e-05 ± 1.1 % | +0.52 ± 1.6 % | +0.28 | 3,000,000 | 2 |
| d = 5, SI1000 | 0.0001 | 5.270e-07 ± 1 % | +2.4 ± 2.2 % | +0.98 | 3,000,000 | 2 |
| d = 5, SI1000 | 0.0003 | 1.405e-05 ± 1.2 % | +3.2 ± 2 % | +1.37 | 3,000,000 | 2 |
| d = 7, SI1000 | 0.001 | 9.558e-05 ± 2.2 % | -0.2 ± 5.8 % | -0.03 | 3,000,000 | 1 |

## Large circuits, with a decoder that corrects nothing

Without corrections a memory experiment fails if an odd number of the errors that flip the logical operator happen. Stim's error model lists them with their probabilities, so the rate is known exactly for every circuit, however large. This
tests all but the decoder: how the circuit is read, the effects of the faults, the likelihoods, the sampler and the intervals. The circuits are the memory experiments in the folder `stimprograms`, as far as they have at most
100,000 noise locations. All get SI1000 noise. One run gives the rates at p = 1e-4 and 1e-3, to 10 % with 99 % confidence.

| circuits | number | noise locations | exact rate inside the interval | mean of z | deviation of z | largest relative error |
|---|---|---|---|---|---|---|
| repetition | 14 | 146 to 14,992 | 28 of 28 | -0.27 ± 0.19 | 0.89 | 3.2 % |
| surface | 6 | 1,016 to 80,976 | 12 of 12 | +0.16 ± 0.34 | 1.10 | 3.6 % |
| square | 4 | 2,516 to 59,852 | 8 of 8 | -0.75 ± 0.44 | 1.00 | 3.5 % |
| hexagon | 3 | 4,529 to 53,317 | 6 of 6 | +0.65 ± 0.46 | 0.84 | 2.6 % |
| color | 6 | 914 to 67,484 | 12 of 12 | +0.28 ± 0.21 | 0.73 | 2.1 % |
| toric | 6 | 1,034 to 81,314 | 12 of 12 | +0.15 ± 0.39 | 1.19 | 4.7 % |
| ldpc | 4 | 21,024 to 83,520 | 8 of 8 | -0.27 ± 0.24 | 1.12 | 3.2 % |

## Do the intervals hold?

Six of the small circuits above were run with 50 different seeds each and five rules to end the run, for three or thirty p: from 0.05 to 0.3 for the five-qubit, Steane and nine-qubit surface codes with
single noise layers, from 0.001 to 0.01 for the complete circuits. The budget for the histories with few faults was so small that random shots were needed. With
50 % confidence at least half of the runs must contain the exact rate at every p; with 99 % nearly all.

| confidence | values of p | end | runs | all intervals hold | accuracy reached | of these: error above the target | mean of z | deviation of z | shots (median) |
|---|---|---|---|---|---|---|---|---|---|
| 99 % | 3 | accuracy of 20 % | 300 | 300 | 300 | 0 | +0.08 ± 0.05 | 0.95 | 12,801 |
| 50 % | 3 | accuracy of 20 % | 300 | 300 | 300 | 0 | -0.04 ± 0.05 | 0.97 | 8,192 |
| 50 % | 30 | accuracy of 20 % | 300 | 300 | 300 | 0 | +0.00 ± 0.05 | 0.99 | 14,918 |
| 50 % | 3 | 1,000 shots | 300 | 300 | 0 | 0 | -0.07 ± 0.05 | 1.03 | 1,000 |
| 50 % | 3 | 0.05 s | 300 | 300 | 0 | 0 | +0.05 ± 0.12 | 0.89 | 40 |

The intervals hold more often than promised. This is the price of a statement that allows to stop at any time: the error probability is divided among 58 looks (37 for at most 100,000 shots, 17 for 1,000) and among the p.

In the last row half of the runs took at most 40 shots. Their intervals hold. Most of them have no standard error (it is `nan`), because failures that they did not see could add more than a tenth. The errors of the others are right: z has the deviation 0.89.

## `sample_profile`

The same six circuits, 100 seeds each, 1,000 shots for every Pauli weight up to 15. "Reliable" estimates are those that the program calls so: failures that no shot has hit, and weights that were not sampled, could make up at most a tenth. For these the standard error should be right:
z has a standard deviation of 1, and 95 % of the estimates lie within 1.96 standard errors.

| circuit | p / reference | exact rate | reliable | of these: mean of z | deviation of z | within 1.96 standard errors | 95 % bounds hold | exact / estimate of the others, largest |
|---|---|---|---|---|---|---|---|---|
| five_qubit, correlated_else | 1 | 6.831e-03 | 100 of 100 | -0.03 ± 0.10 | 0.98 | 0.98 | 1.00 | - |
| five_qubit, correlated_else | 2.45 | 3.580e-02 | 100 of 100 | -0.06 ± 0.10 | 0.97 | 0.97 | 1.00 | - |
| five_qubit, correlated_else | 6 | 1.548e-01 | 100 of 100 | -0.10 ± 0.09 | 0.94 | 0.99 | 1.00 | - |
| steane, heralded_pauli | 1 | 3.762e-03 | 100 of 100 | +0.01 ± 0.10 | 1.03 | 0.95 | 1.00 | - |
| steane, heralded_pauli | 2.45 | 2.080e-02 | 43 of 100 | +0.81 ± 0.11 | 0.72 | 0.93 | 1.00 | 1.19 |
| steane, heralded_pauli | 6 | 1.020e-01 | 0 of 100 | - | - | - | 1.00 | 1.27 |
| surface, nonuniform_single | 1 | 4.780e-03 | 100 of 100 | -0.04 ± 0.09 | 0.94 | 0.97 | 1.00 | - |
| surface, nonuniform_single | 2.45 | 2.785e-02 | 100 of 100 | -0.02 ± 0.09 | 0.93 | 0.96 | 1.00 | - |
| surface, nonuniform_single | 6 | 1.414e-01 | 100 of 100 | +0.00 ± 0.10 | 1.03 | 0.94 | 1.00 | - |
| surface code, d = 3, 2 rounds, SI1000 | 0.1 | 1.872e-03 | 100 of 100 | -0.19 ± 0.10 | 1.02 | 0.95 | 1.00 | - |
| surface code, d = 3, 2 rounds, SI1000 | 0.316 | 1.694e-02 | 100 of 100 | -0.17 ± 0.10 | 1.03 | 0.94 | 1.00 | - |
| surface code, d = 3, 2 rounds, SI1000 | 1 | 1.215e-01 | 100 of 100 | -0.04 ± 0.10 | 1.05 | 0.94 | 1.00 | - |
| color code, d = 3, 3 rounds, SD6 | 0.1 | 7.626e-03 | 100 of 100 | +0.04 ± 0.09 | 0.94 | 0.96 | 1.00 | - |
| color code, d = 3, 3 rounds, SD6 | 0.316 | 4.502e-02 | 100 of 100 | +0.07 ± 0.09 | 0.94 | 0.96 | 1.00 | - |
| color code, d = 3, 3 rounds, SD6 | 1 | 2.168e-01 | 100 of 100 | +0.12 ± 0.10 | 1.00 | 0.94 | 1.00 | - |
| Steane code, 2 rounds, SI1000 | 0.1 | 4.759e-03 | 100 of 100 | -0.16 ± 0.10 | 0.96 | 0.97 | 1.00 | - |
| Steane code, 2 rounds, SI1000 | 0.316 | 2.604e-02 | 100 of 100 | -0.12 ± 0.10 | 0.97 | 0.95 | 1.00 | - |
| Steane code, 2 rounds, SI1000 | 1 | 1.486e-01 | 100 of 100 | -0.04 ± 0.10 | 0.95 | 0.97 | 1.00 | - |

In one row only 43 of 100 estimates are called reliable, and these are too high by 0.8 standard errors on average. There it depends on chance whether failures of large weight were seen: without them the estimate is too low and is marked, with them it is
rather too high. No estimate of the next row is called reliable. The marked estimates were too low by a factor of up to 1.27. The intervals of `confidence_bounds` (95 %) contained the exact rate in all 1,800 cases.

## Cost

Rotated surface codes with d rounds and SI1000 noise, decoded with PyMatching. Asked for: the rate at one p, or at many p in one run, to 10 % with 99 % confidence. The decoder was made for the smallest p. The limit was 5,000,000 random shots, and 1,000,000 for d = 7.
The number of decoder calls contains those for the histories with few faults; shots without detection events need none.
For plain Monte Carlo the table counts the shots that a normal 99 % interval of ± 10 % needs, if one knows the rate beforehand, and the time of Stim and PyMatching for so many. For many p these are added up.

| surface code, SI1000 | p | logical error rate | all histories judged up to this number of faults | random shots | decoder calls | CPU seconds | Monte Carlo: shots | CPU seconds |
|---|---|---|---|---|---|---|---|---|
| d = 3 | 0.01 | 1.511e-01 [1.407e-01, 1.643e-01] | 1 | 13,547 | 15,772 | 0.3 | 3.7e+03 | 8.3e-03 |
| d = 3 | 0.001 | 2.457e-03 [2.269e-03, 2.683e-03] | 2 | 1,817 | 30,475 | 0.3 | 2.7e+05 | 7.8e-02 |
| d = 3 | 0.0001 | 2.499e-05 [2.479e-05, 2.718e-05] | 2 | 40 | 28,471 | 0.2 | 2.7e+07 | 3.2e+00 |
| d = 3 | 1e-05 | 2.562e-07 [2.562e-07, 2.646e-07] | 2 | 0 | 28,421 | 0.2 | 2.6e+09 | 2.7e+02 |
| d = 3 | 21 values from 0.0001 to 0.01 | 2.56e-05 to 1.56e-01 | 2 | 26,460 | 63,039 | 0.7 | 7.1e+07 | 1.1e+01 |
| d = 5 | 0.01 | 2.351e-01 [2.151e-01, 2.521e-01] | 1 | 8,669 | 11,369 | 1.2 | 2.2e+03 | 3.3e-02 |
| d = 5 | 0.001 | 5.433e-04 [5.002e-04, 5.889e-04] | 1 | 2,868,884 | 2,880,499 | 17.6 | 1.2e+06 | 1.9e+00 |
| d = 5 | 0.0001 | 5.257e-07 [4.850e-07, 5.693e-07] | 2 | 4,482,632 | 5,906,012 | 29.0 | 1.3e+09 | 6.5e+02 |
| d = 5 | 1e-05 | 5.346e-10 [4.905e-10, 5.765e-10] | 2 | 4,482,632 | 5,905,986 | 36.1 | 1.2e+12 | 5.1e+05 |
| d = 5 | 11 values from 0.001 to 0.01 | 5.32e-04 to 2.39e-01 | 2 | 2,295,107 | 3,736,280 | 36.3 | 2.5e+06 | 5.5e+00 |
| d = 7 | 0.01 | 3.198e-01 [2.934e-01, 3.480e-01] | 0 | 5,548 | 6,571 | 3.5 | 1.4e+03 | 1.1e-01 |
| d = 7 | 0.001 | 1.008e-04 [6.332e-05, 1.457e-04], budget_exhausted | 1 | 1,000,000 | 1,021,567 | 15.4 | 6.6e+06 | 3.8e+01 |

* **d = 3.** Two faults can cause a failure. All histories with at most two can be judged (24,531 calls). So the lower p, the fewer shots, and at 1e-5 none.
* **d = 5.** Three faults can. At 1e-4 and below all histories with at most two are judged (1.4 million calls). From there on the number of shots does not grow any more when p falls: 4.5 million, or 30 to 40 s. Plain Monte Carlo would need 11 minutes at 1e-4,
  and 6 days at 1e-5. It was tried at 1e-4: 280 failures in 550,000,000 shots, (5.1 ± 0.3)e-07.
* **d = 7.** Four faults can. Only single faults can be judged: there are 15 million pairs with different effects, more than `exact_budget`. At 1e-3, a million shots give the rate only to -37 and +45 %. For 10 % it would take
  about 27 million shots, or seven minutes; plain Monte Carlo takes 40 s. At lower p the number grows like 1/p². Use the methods for [rare events](rare_events.md) there.
* **Many p.** The run for 21 values takes twice as many shots as the one for p = 0.01 alone, and is 15 times faster than plain Monte Carlo at all of them, because of the low rates. The run for 11 values with d = 5 has only
  rates above 5e-4. It takes 1.3 times as many decoder calls as p = 1e-3 alone, but plain Monte Carlo is 7 times faster.

## What was not tested

* Rates below 5e-7 whose main part comes from random shots.
* Real decoders on surface codes with a distance above 9.
* The noise model itself: whether SD6, SI1000 or EM3 describe a device is another question.

Tests can find errors, but they cannot prove that there are none.

## Studies of version 1.1.0

The first version had other samplers. Its studies are kept: [profiles](general_noise_broad_validation.md), [accuracy control](accuracy_control_validation.md),
[large codes](large_code_validation.md), [sampler fixes](conditional_sampler_fixes.md), [polynomials](polynomial_efficiency.md).
