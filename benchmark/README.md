# Benchmarks and validation studies

How to compute a logical error rate is explained in the [main README](../README.md); the circuits are in `../stimprograms`. The scripts
here measure how fast and how accurate the package is. Run them from the root of the repository.

## Sampling speed

`sampling_vs_stim.py` compares the sampler of ScaLERQEC with that of Stim: the same circuits with the same noise, the same output
(bit-packed detectors and observables), one core against one core, and N cores against N processes of Stim.

    python benchmark/sampling_vs_stim.py --quick                  # only to see that it works, a few seconds
    python benchmark/sampling_vs_stim.py                          # 35 circuits on one core, about 10 minutes
    python benchmark/sampling_vs_stim.py --circuits "surface d=(5|11) p=0.001" --cpus 0,2,4,6 --json numbers.json

* The packages of Stim 1.15 on PyPI contain no AVX2 code. For a comparison with the fastest Stim, compile it for your processor
  (`stim_native.cpp` says how) and add `--native LIBRARY`.
* The text at the top of the script explains every column. The first lines of the output name the processor and the build of Stim:
  quote them together with the numbers.
* The set-up takes longer than Stim's, because the circuit is first translated into a table of faults. For a few thousand shots of a
  large circuit, Stim is done earlier.
* Decoding is not included. With PyMatching it takes most of the time of a Monte Carlo run.

## Methods for rare events, and the choice between them

The text at the top of every script says how to call it.

| Script | What it measures |
|---|---|
| `rare_calibration.py` | how often the 95 % interval of every method of `scalerqec.rare` contains the logical error rate, on circuits for which it is known exactly |
| `rare_codes.py` | the results of several methods for codes of realistic size: the tables in [docs/rare_events.md](../docs/rare_events.md) |
| `scurve_bias.py` | how far an extrapolated S-curve is from the truth: [docs/scurve.md](../docs/scurve.md) |
| `scale.py` | what `logical_error_rate` says about large codes, qLDPC codes and all kinds of noise, compared with other methods and with Stim: [docs/scale.md](../docs/scale.md) |
| `auto_calibration.py` | how often the interval of `logical_error_rate` is right, for random circuits, noise, decoders and budgets with exact answers |
| `auto_failure_modes.py` | what it says about circuits that are made to fool one of the methods |
| `auto_regret.py` | how much larger its error is than that of the best single method in the same time: [docs/automatic.md](../docs/automatic.md) |

Those that import `auto_clock.py` count CPU time, so other programs on the machine do not matter.

## Validation of general noise and of `LERProfile`

`general_noise_validation.py` compares `LinearNoiseModel` with exact answers, with Stim and with the ladder of `scalerqec.rare`, counts how
often its intervals hold, and measures what it costs. The results are in the [documentation](../docs/general_noise_validation.md).

    python -m benchmark.general_noise_validation --quick     # every part in small, to see that it works
    python -m benchmark.general_noise_validation circuits    # one part: families, circuits, larger, rare, stored, seeds, profiles or cost

| Other scripts | What they do |
|---|---|
| `general_noise_oracles.py` | exact answers for small circuits, from Pauli algebra and from Stim's error model |
| `fault_replay_oracle.py` | inserts chosen faults into a circuit and lets Stim say which detectors they flip |
| `large_code_cases.py` | noisy circuits of surface, color, hypergraph product and bivariate bicycle codes |
| `native_large_fault_audit.py` | compares the sampler in `scalerqec.qepg` with this replay, on circuits with up to 109,296 fault locations |
| `reusable_profile.py` | one `LERProfile` against Monte Carlo at five error rates |

Studies of version 1.1.0: [profiles](../docs/general_noise_broad_validation.md), [accuracy control](../docs/accuracy_control_validation.md), [large codes](../docs/large_code_validation.md),
[sampler fixes](../docs/conditional_sampler_fixes.md), [polynomials](../docs/polynomial_efficiency.md), [polynomials in Bernstein form](../experiment_results/uniformized_final_validation/results.md),
[extraction schemes](../example_results/qstabir_noise/verification.md). Their scripts are in the history of this repository (commit 0babdb7).

## Figures of the first version

`benchmark_fixd.py`, `fix_p_time.py` and `benchmark_samplerate.py` draw figures from running times that were measured in 2025 and are
written in the files. They describe the first version of the package. Do not quote them for the present one.
