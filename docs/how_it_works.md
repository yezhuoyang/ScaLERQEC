# How it works

**One table for any noise.** A fault with probability p < 1/2 behaves exactly like a random number of events, Poisson distributed
with mean λ = −½ ln(1 − 2p), of which only the parity matters. Poisson events can be added up, split and reweighted without any
approximation. So ScaLERQEC compiles a circuit into one table that lists every set of detectors and observables that some
fault flips, each with a rate. Depolarizing and other Pauli channels, correlated errors, heralded errors and noisy measurements
all have such rates.

**Many shots at a time.** The sampler draws the number of events for 1024 shots at once. Each event then costs one random
64-bit number, which says what happened and in which shot. The work grows with the number of faults that happen, not with the
size of the circuit. Long shots are filled through a small window, so that they stay in the cache.

**Strata for any noise.** If Λ is the sum of all rates, the logical error rate is

    P_L = Σ_n  e^(−Λ) Λ^n / n!  ·  f_n ,      f_n = probability that n random events lead to a logical error.

This holds for every noise model.
Scaling all rates changes Λ and leaves f_n alone, so one set of samples gives the whole curve P_L(p). The methods in
`scalerqec.rare` differ in how they find the small f_n that matter at low noise.

[QEPG/engine/README.md](../QEPG/engine/README.md) has the details.

## What is proved, and what is only tested

Proved in [Lean 4](https://lean-lang.org), from its three standard axioms and with nothing left open. One theorem leads all the way
from Born's rule to the C code. Whatever you calculate from all shots of a run, every result has the probability that quantum
mechanics predicts for independent runs of the noisy circuit, up to the rounding error of the tables and what your calculation can
notice of the random number generator. Its steps:

| Step | What the theorems say |
|------|-----------------------|
| Circuit → faults | A checker compares what the compiler has found in a circuit with the circuit itself, and passes only if both agree: what an X and a Z error flip at every noise location, and what every flipped result changes. What a circuit does is said by quantum mechanics: matrices, projections and Born's rule. It passes for all Clifford circuits in this repository: those without noise with SI1000 noise added, and those of cultivation with their own. |
| Noise → rates | A noise channel equals independent faults with the rates that the compiler uses, or an exclusive group of faults, or a coin. All channels together give the outputs the law that quantum mechanics predicts, averaged over the faults. |
| Rates → shots | The shots of the algorithm have the law of the noise model, for short shots and with the window for long ones. |
| Random numbers → events | Rounding in the tables changes the law of 1024 shots by at most 1.2e-10 in total variation (surface code, d = 5, p = 0.001). If the random numbers were truly random, no test, whatever it computes, could tell the sampler from the noise model with an advantage of 1 % in a run of up to 3.8e13 shots. |
| C code | The inner loops, which Lean prints into `scaler_kernel.h`, stay inside their arrays, come to an end, and compute what the theorems above need. |
| Rare events | The methods for rare events get their faults and their shots from functions with the same proofs, except `sectors` (circuits with T gates) and the chains of `min_weight`. These two are tested, not proved. The formulas of stratified sampling, of importance sampling (also from several laws at once) and of a whole sweep of the ladder are unbiased. |
| Post-selection | The exact sums over all faults, with which circuits are calculated in which detectors discard shots, give the share of the kept shots and their logical error rate as quantum mechanics predicts them, for every decoder. |
| Logical programs | What a circuit does to logical operators (its stabilizer flows) follows from its operations one after the other, and the flows of X and Z give that of Y. The program compares them for every circuit that it builds. |
| Programs with proofs | What a [code, a circuit, a noise model or a decoder](one_example.md) promises, if its status says so: derived line by line on the text of the program. For a decoder, down to the machine code that runs. |
| Logical error rates | For [small codes](claims.md#a-theorem), and for [surface codes and a lattice surgery](certify.md): theorems about the circuit, the noise and the decoder together, each the last line of a derivation. All other rates are measured. |

Tested, but not proved: the printer and the C compiler; the C++ and Python around the inner loops, for example that the columns of
the fault table are the right combinations of these errors and have the rates of your noise model, and the programs of the methods
for rare events and exact sums; that Stim finds the right flows; the random number generator, whose numbers the theorems take to be random; the rounding of the rates to double
precision; the rules for leakage and for Clifford + T. The tests compare with exact enumeration, with Stim's forward
simulator fault by fault, with Clifft, and with the first C++ core, which shares no code with the engine. Hundreds of bugs were
planted to see whether the tests notice them.

`python verified/tools/certify.py CIRCUIT.stim` checks a circuit of your own: it runs the checker, calculates the table of faults and
rates a second time with a program that shares no code with the compiler, and compares shots bit for bit with the functions that the
theorems are about. [verified/README.md](../verified/README.md) has the list of theorems, what each of them assumes, and the commands
that check them.

## Project structure

```
QEPG/engine/         the sampling engine in C++ (scalerqec._engine); its inner loops are printed from Lean
QEPG/src/            the first C++ core (scalerqec.qepg), kept as an independent second implementation
verified/            Lean proofs, the checker for compiled circuits
src/scalerqec/
├── auto.py          logical_error_rate: chooses the method and checks the result
├── codes.py         code families, groups and circuits
├── curves.py        sweep: logical error rates of a family of codes; thresholds.py fits a threshold
├── logical.py       Program: logical operations; factories.py: distillation and cultivation
├── schemes.py       ways to measure the checks; postselection.py: what discards a shot
├── equivalence.py   same_experiment and protects: is it the right circuit?
├── diagnosis.py     diagnose: why does it fail? comparison.py: is this design better? pages/: their web pages
├── cli.py, mcp.py   the command line and the MCP server; tasks.py: the functions behind both
├── inputs.py        what it accepts: circuits, files, codes, error models
├── sampling.py      FaultModel, CompiledDetectorSampler
├── decoding.py      one interface to PyMatching, BP+OSD, sinter decoders and your own
├── bp_osd.py        the BP+OSD decoder of the engine, for LDPC and color codes
├── rare/            rare-event methods and cross_check
├── leakage.py       circuits with leakage, and Clifford + T circuits
├── Stratified/      Scaler, the S-curve, general-noise profiles and polynomials
├── Monte/           Monte Carlo calculators, also for LDPC codes
├── QEC/             codes, syndrome extraction, noise models, circuits for any CSS code, circuit distances
├── Symbolic/        exact polynomials for small circuits
├── Analysis/        hotspots and plots
├── Clifford/        Python version of the error propagation graph
└── util/            binomials, Pauli helpers, output
```

**Bundled Stim circuits** (under `stimprograms/`), without noise, for examples and tests:

| Code family | Subdirectory | Distances |
|-------------|--------------|-----------|
| Surface code | `surface/` | d = 3, 5, 7, 9 |
| Repetition code | `repetition/` | d = 3, 5, 7, 9 |
| Color code | `color/` | d = 3, 5, 7 |
| Toric code | `toric/` | d = 3, 5, 7 |
| Hexagonal code | `hexagon/` | d = 3, 5, 7 |
| Square code | `square/` | d = 3, 5, 7 |
| Bicycle code | `ldpc/` | [[72,12,6]] with 18 rounds |

`stimprograms/small/` contains tiny circuits. [Code families](codes.md) make circuits of any size.
