# Speed of the sampler

Shots of the ScaLERQEC that pip builds, compared with two versions of Stim: 1.16.0 from PyPI, whose package for Windows uses SSE2 only, and
1.15.0 compiled for this processor with AVX2. The table is for memory experiments with d rounds and uniform noise, p = 0.001 if nothing else
is said, on an Intel i9-13900F with Windows 11. All programs write the same packed bits, and eight threads of ScaLERQEC compete with eight
Stim processes.

| Circuit | One core: shots per second | × Stim, AVX2 | × Stim, PyPI | Eight threads: shots per second | × 8 Stim, AVX2 | × 8 Stim, PyPI |
|---|---|---|---|---|---|---|
| surface code, d = 3 | 691 million | 20 | 43 | 2.8 billion | 26 | 40 |
| surface code, d = 5 | 330 million | 24 | 60 | 879 million | 21 | 56 |
| surface code, d = 7 | 104 million | 20 | 52 | 280 million | 15 | 58 |
| surface code, d = 11 | 27 million | 15 | 53 | 79 million | 14 | 36 |
| surface code, d = 11, p = 0.01 | 3.2 million | 15 | 13 | 12 million | 14 | 12 |
| surface code, d = 11, p = 0.0001 | 76 million | 17 | 141 | 156 million | 9 | 82 |
| surface code, d = 11, SI1000 | 14 million | 15 | 31 | 44 million | 12 | 29 |
| surface code, d = 17 | 4.1 million | 9 | 33 | 14 million | 10 | 31 |
| surface code, d = 25 | 760,000 | 9 | 24 | 3.7 million | 8 | 33 |
| color code, d = 7 | 139 million | 17 | 37 | 591 million | 18 | 38 |
| repetition code, d = 25 | 61 million | 16 | 71 | 211 million | 13 | 69 |
| [[72,12,6]], 18 rounds | 18 million | 43 | 56 | 60 million | 32 | 39 |
| surface code, d = 5, 1,000 rounds | 930,000 | 17 | 73 | | | |
| surface code, d = 7, 3,000 rounds | 110,000 | 15 | 49 | | | |

Over all 35 circuits that the script measures, one core is 5 to 43 times faster than Stim with AVX2 (median 16) and 8 to 157 times faster
than Stim from PyPI (median 43). The advantage is smallest for the largest codes.

Two things to know before you expect the same for your own work:

* **ScaLERQEC compiles the circuit first.** This takes 2 ms for the surface code with d = 7, 50 ms for d = 17 and 0.23 s for d = 25, and Stim needs 0.1
  to 3 ms. So for a few shots Stim is done earlier: at p = 0.001 up to about 11,000 shots for d = 7 and 25,000 for d = 17.
* **Plain Monte Carlo spends its time in the decoder.** For d = 5 PyMatching needs about 700 ns per shot, and drawing it takes 3 ns. A small
  logical error rate comes faster only with fewer decoded shots, and for that there are the [methods for rare events](rare_events.md).

`python benchmark/sampling_vs_stim.py` repeats the measurement on your computer.

## Against Stim and sinter together

Most people do not only draw shots, they count failures: Stim draws, PyMatching decodes, and [sinter](https://pypi.org/project/sinter/) spreads the work over many processes. The same circuits (rotated surface code,
d rounds, all rates 0.001), the same decoder and the same eight cores, with ScaLERQEC and sinter in turns; the fastest of three runs counts:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/speed-dark.svg">
    <img src="images/speed-light.svg" alt="Shots per second on one core against the distance of the surface code, for drawing alone, and for drawing and decoding" width="860">
  </picture>
</p>

Shots per second on one core:

| Distance | Drawing: ScaLERQEC | Stim, AVX2 | Stim, PyPI | Drawing and decoding: ScaLERQEC | Stim + sinter | Ratio | Ratio, 4 processes |
|---|---|---|---|---|---|---|---|
| 3 | 1.0 billion | 33 million | 22 million | 15 million | 5.0 million | 3.1 | 2.8 |
| 5 | 337 million | 15 million | 5.2 million | 2.2 million | 1.1 million | 2.1 | 1.7 |
| 7 | 99 million | 6.0 million | 2.0 million | 730,000 | 370,000 | 2.0 | 1.8 |
| 9 | 46 million | 2.8 million | 780,000 | 340,000 | 170,000 | 2.0 | 1.7 |
| 11 | 25 million | 1.6 million | 540,000 | 170,000 | 90,000 | 1.9 | 2.0 |
| 13 | 15 million | 900,000 | 270,000 | 120,000 | 55,000 | 2.1 | 1.7 |
| 15 | 8.6 million | 680,000 | 190,000 | 75,000 | 38,000 | 2.0 | 1.7 |
| 17 | 4.7 million | 430,000 | 120,000 | 50,000 | 22,000 | 2.2 | 1.8 |
| 19 | 2.5 million | 350,000 | 92,000 | 32,000 | 17,000 | 1.9 | 1.9 |
| 21 | 2.1 million | 230,000 | 73,000 | 23,000 | 12,000 | 1.9 | 1.8 |
| 25 | 1.1 million | 140,000 | 38,000 | 12,000 | 5,400 | 2.2 | 1.9 |
| 31 | 880,000 | 68,000 | 21,000 | 5,500 | 2,400 | 2.3 | 2.2 |

The time to start the processes is not included. For sinter it is the time that its workers report. Other programs ran on this computer at the same time, with a lower priority; they disturb both sides, and make all numbers
a little smaller than on an idle machine.

**Both count the same thing.** All runs with ten or more failures on both sides:

| Distance | sinter: failures / shots | rate | ScaLERQEC: failures / shots | rate | Difference in standard errors |
|---|---|---|---|---|---|
| 3 | 189,978 / 218,657,043 | 8.7 · 10<sup>-4</sup> | 494,104 / 568,885,195 | 8.7 · 10<sup>-4</sup> | -0.1 |
| 5 | 6,228 / 42,260,010 | 1.5 · 10<sup>-4</sup> | 12,576 / 84,996,621 | 1.5 · 10<sup>-4</sup> | +0.3 |
| 7 | 286 / 13,945,830 | 2.1 · 10<sup>-5</sup> | 553 / 26,437,168 | 2.1 · 10<sup>-5</sup> | +0.3 |
| 9 | 26 / 7,346,955 | 3.5 · 10<sup>-6</sup> | 26 / 11,756,025 | 2.2 · 10<sup>-6</sup> | -1.6 |

**The time to a standard error of 5 %**, with four processes. For Stim + sinter it is calculated from the measured speed, because nobody can wait for it. If failures are frequent, counting is as good as anything else, and
sinter is done first. The rarer they are, the more a [method for rare events](rare_events.md) gains:

| Distance | Logical error rate | Method that was chosen | ScaLERQEC | Stim + sinter |
|---|---|---|---|---|
| 3 | 8.7 · 10<sup>-4</sup> | exact | 0.56 s | 0.025 s |
| 5 | 1.5 · 10<sup>-4</sup> | monte_carlo | 0.67 s | 0.65 s |
| 7 | 2.2 · 10<sup>-5</sup> | min_weight | 2.2 s | 16 s |
| 9 | 2.3 · 10<sup>-6</sup> | min_weight | 5.7 s | 5.4 minutes |
| 11 | 2.6 · 10<sup>-7</sup> | min_weight | 4.6 s | 1.6 hours |
| 13 | 2.9 · 10<sup>-8</sup> | min_weight | 6.8 s | 23 hours |
| 15 | 3.1 · 10<sup>-9</sup> | min_weight | 10 s | 14 days |
| 17 | 3.3 · 10<sup>-10</sup> | min_weight | 53 s | 200 days |
| 19 | 3.0 · 10<sup>-11</sup> | min_weight | 3.9 minutes | 7.6 years |
| 21 | 2.9 · 10<sup>-12</sup> | min_weight | 9.3 s | 160 years |
| 25 | 2.8 · 10<sup>-14</sup> | min_weight | 4.7 minutes | 26,000 years |
| 31 | 2.2 · 10<sup>-17</sup> | min_weight | 1.0 minutes | 59 million years |

The time of `min_weight` depends on the random numbers: with two other seeds, distance 17 took 42 and 81 seconds.

`python benchmark/against_sinter.py measure` repeats all of this.
