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
