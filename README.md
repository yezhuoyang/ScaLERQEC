# ScaLERQEC
---

<p align="center">
  <img src="Figures/logo.png" alt="Our logo" width="350"/>
</p>
<p align="center">
  <em>Logical error rates of quantum error-correcting circuits, however small they are</em>
</p>

ScaLERQEC estimates the logical error rate (LER) of quantum error-correcting (QEC) circuits, also where it
is far too small for plain simulation.

* **One call for any circuit.** `logical_error_rate(circuit)` finds out how often your circuit fails, chooses between plain
  Monte Carlo and the methods for rare events, and checks the result with a second method.
* **Any [Stim](https://github.com/quantumlib/Stim) circuit with any noise that Stim can express.** The standard
  models SD6, SI1000 and EM3 are built in. Leakage and T gates are supported, too: write them as for the simulator Clifft, which
  adds a few instructions to Stim's format.
* **Large codes, and qLDPC codes with their own decoder.** A surface code with d = 17 takes up to a minute on one thread, also where it fails once in 10^18 shots. With four
  processes d = 25 takes one to four minutes, d = 31 two, and the bicycle code [[144,12,12]] three to four.
  [What works at which size](docs/scale.md)
* **Independent methods that check each other.** Monte Carlo, stratified sampling by the number of faults,
  importance sampling, splitting (failing shots are followed from strong to weak noise), an unbiased ladder that removes faults one
  by one, and shots built around the smallest sets of faults that fail. `cross_check` runs several of them on your circuit and
  tells you whether they agree.
* **A fast and exact sampler.** On one core it draws shots 5 to 43 times faster than Stim built with AVX2 (median 16, 35 circuits), and with eight threads 8 to 43 times faster than eight such Stim processes. [Measurements](#speed)
* **A verified core.** The inner loops of the sampler are C code printed from Lean, with proofs that they have the
  law of the noise model. [What is proved and what is tested](verified/README.md)

## Installation
---

```bash
pip install scalerqec
```

installs the last release. From version 1.2.0 on there are ready-made packages, so that no compiler is needed, for Python 3.10 to 3.14 on

| System | Processors |
|--------|------------|
| Linux with glibc 2.28 or newer (Ubuntu 20.04, Debian 10, RHEL 8 and later) | x86-64; ARM, where pip compiles Stim, because Stim has no package for it |
| macOS 11 or newer | Apple silicon and Intel |
| Windows 10 or newer | x86-64 |

The newest features are in this repository, and the package on PyPI may lag behind:

```bash
git clone https://github.com/yezhuoyang/ScaLERQEC.git
cd ScaLERQEC
pip install .
```

This needs a compiler for C++20 (Visual Studio 2022 Build Tools, the Xcode command-line tools, or a
recent GCC or Clang). There are no other C++ libraries to install. The proofs are not needed to use the package.

| Extra | For |
|-------|-----|
| `pip install ".[ldpc]"` | the decoders of the packages `ldpc` and `stimbposd`, to compare with the BP+OSD that is built in |
| `pip install ".[qiskit]"` | export to Qiskit |
| `pip install ".[mcp]"` | the MCP server for AI agents (Python 3.11 or newer) |

## Quick start
---

This section shows the main calls. [The tutorials](tutorials/README.md) explain them step by step, with pictures, and show how to reproduce the results of published papers.

### The logical error rate of a circuit

```python
import stim
from scalerqec import SI1000NoiseModel, logical_error_rate

ideal = stim.Circuit.generated("surface_code:rotated_memory_z", distance=5, rounds=5)
result = logical_error_rate(ideal, noise=SI1000NoiseModel(1e-4))
print(result)
```

```text
LER = 5.266e-07, 95 % interval [5.17e-07, 5.41e-07]
  method: min_weight. Plain Monte Carlo would need about 2e+10 shots for this accuracy, 29 minutes here; min_weight took 0.9 s.
  check: Monte Carlo gives 2.07e-07 [2.5e-08, 7.5e-07] and min_weight 5.27e-07 (z = 1.4)
  check: the ladder gives 5.51e-07 [4.5e-07, 6.9e-07] and min_weight 5.27e-07 (z = -0.4)
  check: at 13.1 times the noise, Monte Carlo gives 0.00128 [0.0011, 0.0015] and the ladder 0.00118 (z = -0.8)
  noise: SI1000NoiseModel, p = 0.0001; decoder: PyMatching; 3 s
```

You need not choose a method. A short pilot run shows how often your circuit fails. If plain Monte Carlo reaches the accuracy you
ask for in the time you give, it is used, because it assumes nothing. Otherwise ScaLER predicts the error of the other methods
from the pilot, runs the best one, and checks its result with a method that works differently. `result.low` and `result.high` are
the limits of a 95 % interval, `result.reason` says why the method was chosen, and `result.checks` what the checks found.

| Argument | What you can give |
|----------|-------------------|
| `source` | a `.stim` or `.dem` file, the text of a circuit, a `stim.Circuit`, a `stim.DetectorErrorModel`, a `StabCode` |
| `p=0.001` or `noise=...` | uniform depolarizing noise of this strength (`SIDNoiseModel(0.001)`), or a noise model, in place of the noise in the circuit. By default the circuit's own noise counts |
| `rel_err=0.05, seconds=60` | stop at a standard error of 5 %, or after a minute |
| `decoder` | `"pymatching"`, `"bposd"`, a sinter decoder, a function that builds a decoder from a detector error model, or an object with a `decode_batch` method. By default PyMatching if it suits the circuit, otherwise the BP+OSD decoder of this package. A decoder of your own should always give the same answer for the same detectors. If it does not, ScaLER notices this and uses plain Monte Carlo |
| `postselect=...` | what discards a shot: detectors that fire (`[3, 4]`, a tag such as `"flag"`, or `"detectors"` for all), observables (`"L2"`) that are wrong after correction, a function of the detection events, or `gap_below(10)`, if the decoder is not sure. `result.kept` is the share of the other shots, with its interval |
| `scales=(1, 0.5, 0.1)` | the same circuit with weaker noise, from the same samples: `result.at(0.1)` |
| `method="ladder"` | your choice instead of the automatic one |

[docs/automatic.md](docs/automatic.md) explains the choice and shows how it was tested.

### Large codes and qLDPC codes

The same call works for these. Here is a bicycle code with its published circuit, decoded by the BP+OSD of this package:

```python
from scalerqec import SD6NoiseModel, logical_error_rate
from scalerqec.QEC import bicycle_code

circuit = bicycle_code("[[72,12,6]]").memory(rounds=6, detectors="Z")
print(logical_error_rate(circuit, noise=SD6NoiseModel(0.001), seconds=30))
```

For a code of your own, `css_memory(hx, hz, rounds)` makes the circuit from the two check matrices. For SI1000 and other noise
with a slow readout, give both functions `common_readout=True`. By default an ancilla is read out while others still have their
gates, and with SI1000 such a circuit of [[72,12,6]] fails 5 times as often. The noise model warns you.

What the call gave for memory experiments in the basis X with d rounds at p = 0.001, with the default accuracy of 5 % and up to a
minute on one thread or five minutes with four processes. "Uniform" is the noise of Stim's generator with its four rates equal to p,
not that of `p=0.001`. The bicycle and product codes have the detectors of this basis only, and a common readout for all noise but SD6:

| Circuit | Noise | LER | Standard error | Method | Time |
|---|---|---|---|---|---|
| surface code, d = 17 | uniform | 3.2e-10 | 5.1 % | `min_weight` | 14 s |
| | SD6 | 8.1e-9 | 5.2 % | `min_weight` | 57 s |
| | SI1000 | 7.3e-9 | 4.9 % | `min_weight` | 18 s |
| surface code, d = 25 | uniform | 2.7e-14 | 4 % | `min_weight` | 62 s, 4 processes |
| | SI1000 | 2.3e-12 | 5.1 % | `min_weight` | 4.2 minutes, 4 processes |
| surface code, d = 31 | uniform | 2.2e-17 | 3.6 % | `min_weight` | 2.1 minutes, 4 processes |
| color code, d = 11 | uniform | 3.4e-6 | 20 % | `ladder` | 3.3 minutes, 4 processes |
| bicycle code [[72,12,6]] | SD6 | 2.1e-4 | 5 % | Monte Carlo | 17 s |
| bicycle code [[144,12,12]] | uniform | 1.8e-8 | 24 % | `ladder` | 3.5 minutes, 4 processes |
| | SI1000 | 1.9e-7 | 20 % | `ladder` | 3.3 minutes, 4 processes |
| product code [[450,32,8]] | uniform | 7.5e-6 | 21 % | Monte Carlo | 3.5 minutes, 4 processes |

With `scales=(1, 0.1)` the same run also gives the rate at a tenth of the noise: 8.0e-28 for the surface code with d = 25 and uniform noise.

[docs/scale.md](docs/scale.md) has more codes, other noise models and decoders, the comparison with other methods, and what sets the limits.

### Code families and thresholds

Many families of codes from the literature are one call: surface, toric, color and bicycle codes, lifted products over any finite group,
Floquet codes. A noise model can be a short list of rules, and `threshold` measures and fits a threshold:

```python
from scalerqec import CustomNoiseModel, codes, threshold

code = codes.mitten_code("[[150,30,10]]")                    # over a group that is not abelian
honeycomb = codes.planar_honeycomb_code(6, 9)                # a Floquet code: detectors and logical operators are found
print(code, honeycomb)

noise = CustomNoiseModel(after={"two-qubit gate": "DEPOLARIZE2(0.002)", "one-qubit gate": "", "reset": "FLIP(0.001)"},
                         before={"measurement": "FLIP(0.005)"}, idle="DEPOLARIZE1(0.0001)")
noisy = noise.apply(code.memory(rounds=3))

def toric(d, p):
    return codes.toric_code(d).code_capacity(f"X_ERROR({p})", basis="Z")

print(threshold(toric, sizes=(5, 7, 9), ps=(0.05, 0.2), shots=5000))
```

[docs/codes.md](docs/codes.md) is the guide, also on how to make sure that a circuit is the experiment you mean.

### Do the methods agree?

An estimate of 1e-12 cannot be checked by simulation. It can be checked by methods that work differently:

```python
from scalerqec import rare

circuit = SI1000NoiseModel(1e-3).apply(ideal)      # or any circuit that has noise in it already
experiment = rare.Experiment(circuit)
print(rare.cross_check(experiment, seconds=60))
```

```text
noise scale 1
  method              LER   95 % interval              error    decodes  seconds
  ladder        5.254e-04   [5.188e-04, 5.326e-04]     0.6 %    2632058     10.1
  min_weight    5.278e-04   [5.266e-04, 5.291e-04]     0.1 %     943165     10.0
  splitting     5.463e-04   [5.257e-04, 5.831e-04]     1.8 %     974721      9.0
  importance    5.253e-04   [5.131e-04, 5.386e-04]     1.2 %    2009706     10.0
  stratified    5.251e-04   [5.175e-04, 5.328e-04]     0.7 %    2923126     10.0
  monte_carlo   5.286e-04   [5.143e-04, 5.432e-04]     1.4 %    6378282     10.0
  z: row - column      ladder  min_weight   splitting  importance  stratified
  min_weight             +0.6
  splitting              +1.9        +1.8
  importance             -0.0        -0.4        -1.7
  stratified             -0.1        -0.7        -1.9        -0.0
  monte_carlo            +0.4        +0.1        -1.4        +0.3        +0.4
25 comparisons of f(n) = P(failure | n fault events): largest |z| 1.8 (ladder and min_weight, f(7))
no result from exact: 73 detectors and observables are too many for the exact method (limit 20)
ladder, min_weight, stratified take the lowest f(n) from the same enumeration, so these parts are one piece of evidence. All other samples are independent.
All methods use the same fault table and the same decoder: an error there would go unnoticed.
verdict: consistent: the largest |z| of 40 is 1.9 (splitting and stratified, scale 1); 3.7 would be too much. At scale 1 the sharpest test, min_weight against importance, would not have shown a difference below 2.5 %
```

Every method can also be used alone, for example `rare.ladder(experiment, seconds=20)`:

| Method | Idea | Good for | Watch out for |
|--------|------|----------|---------------|
| `monte_carlo` | count failures | LER above about 1e-6 | time grows as 1 / LER |
| `stratified` | sample each number of faults separately | small circuits, moderate noise, magic-state factories | strata in which no failure was seen: they widen the interval |
| `ladder` | delete faults one by one from failing shots, reweighted without bias | LERs of any size, whole curves | needs many decodes per failure path |
| `splitting` | follow failing shots from strong to weak noise in small steps (sequential Monte Carlo) | a second opinion, with any decoder | kinds of failure that are rare at strong noise |
| `importance` | raise the rates of the faults that failures use | few dominant failure paths | paths that the proposal never saw |
| `min_weight` | find the smallest sets of faults that fail, and build shots around them | the smallest LERs, with PyMatching | other decoders: only for small circuits |
| `ansatz` | fit the S-curve of `Scaler` to measured strata | a first guess | extrapolation, always labelled as such |
| `exact` | Walsh-Hadamard transform | up to about 22 output bits | larger circuits |

`ladder`, `splitting`, `importance` and `min_weight` find failures by way of other failures. If a decoder of your own fails for a few
isolated patterns of faults, without any failure close to them, only `exact`, `stratified` and `monte_carlo` can see this.
[docs/rare_events.md](docs/rare_events.md) says what each method assumes, and how it was calibrated.

### Noise models

```python
from scalerqec import NoiseModel, SD6NoiseModel, SIDNoiseModel

for noise in (SIDNoiseModel(0.001), SD6NoiseModel(0.001), SI1000NoiseModel(0.001)):
    noisy = noise.apply(ideal)

custom = NoiseModel(0.001, p_1q=0.0002, p_2q=0.001, p_meas=0.005, p_reset=0, p_idle=0)
```

`SD6`, `SI1000` and `EM3` follow the tables of [arXiv:2108.10457](https://arxiv.org/abs/2108.10457), idle qubits included;
`SID` is uniform: a depolarizing error in front of every qubit of a gate or measurement. [docs/noise_models.md](docs/noise_models.md) has the exact rules. Channels of your
own can be written into the circuit: Pauli channels, correlated errors, heralded erasure, noisy measurements.

### Only the samples

`CompiledDetectorSampler` replaces Stim's sampler in existing code:

```python
from scalerqec import CompiledDetectorSampler, FaultModel

sampler = CompiledDetectorSampler(circuit)         # instead of circuit.compile_detector_sampler()
detectors, observables = sampler.sample(1_000_000, separate_observables=True, bit_packed=True)

model = FaultModel(circuit)                        # the same seed gives the same shots with any number of threads
detectors, observables = model.sample(1_000_000, seed=7, threads=4)
```

### Leakage, and Clifford + T

A qubit can leave the states 0 and 1, and a circuit with T gates is no Clifford circuit. Stim simulates neither. ScaLERQEC does both
without approximation, in the dialect of [Clifft](https://github.com/unitaryfoundation/clifft):

```python
lines = []
for op in circuit.flattened():
    lines.append(str(op))
    if op.name == "CX":            # both qubits leak with probability 1e-4, and then their gates stop working
        lines.append("LEAKAGE(0.0001) " + " ".join(str(q.value) for q in op.targets_copy()))
print(logical_error_rate("\n".join(lines), seconds=20))
```

```text
LER = 7.033e-04, 95 % interval [6.38e-04, 7.76e-04]
  method: monte_carlo. It is precise enough in a short time, and it assumes nothing.
  noise: the noise in the circuit; decoder: PyMatching; 0.9 s
```

The methods for rare events work here, too. One thread needed 15 s for the error 3.5e-8 of a T state from the 15-to-1 factory at p = 1e-3,
and the result agrees with the closed form. [docs/leakage.md](docs/leakage.md) lists the instructions, and says how many T gates are possible.

### Why does it fail?

`diagnose` takes the failing shots apart. It says which noise the logical error rate depends on, where on the chip the failures begin, and how few faults are enough. The answer is a text, a JSON file and an interactive page, in which
you can make each kind of noise weaker or stronger and see at once what it would change:

```python
from scalerqec import SD6NoiseModel, codes, diagnose

report = diagnose(codes.surface_code(5).memory(rounds=5), noise=SD6NoiseModel(0.002), seconds=10)
print(report)
report.save("report.html")
```

<p align="center">
  <img src="tutorials/figures/diagnosis_page.png" alt="The page of a report: error budget with sliders, and a map of the qubits" width="800"/>
</p>

`compare({"A": ..., "B": ...})` does this for two designs, and tests whether the difference can be chance. [docs/diagnosis.md](docs/diagnosis.md) explains how to read the page.

### Logical operations

A program puts logical operations together: transversal gates, lattice surgery, preparations, measurements. The detectors and observables are found for you, and before the circuit is used, it is proved that it does what the program says, up to known Pauli operators:

```python
from scalerqec import Program, SD6NoiseModel, codes, logical_error_rate

p = Program()
a, b = p.block(codes.surface_code(3)), p.block(codes.surface_code(3))
p.idle(3)                                 # three rounds of all checks
p.surgery("ZZ", a, b, rounds=3)           # lattice surgery: measures the product of the logical Z operators
p.cx(a, b)                                # a transversal CNOT
p.idle(3)
print(p.flows())                          # what is tested, such as 'X_q0 -> X_q0*X_q1' and 'Z_q0*Z_q1 -> 1'
print(logical_error_rate(p, noise=SD6NoiseModel(0.001), seconds=20).ler)
```

`distill(p, "15-to-1", codes.surface_code(3), rounds=3)` adds a whole factory. [docs/logical.md](docs/logical.md) has all commands, and says what is proved.

### Magic state cultivation

`cultivate` adds a protocol to a program that grows a T state of very low error in a color code. Its error rate is calculated with the true T gates, which is
far from what S gates in their place give:

```python
from scalerqec import Program, SD6NoiseModel, cultivate, logical_error_rate

p = Program()
cultivate(p, distances=(3, 5))            # any detection event discards the shot
answer = logical_error_rate(p, noise=SD6NoiseModel(0.001), seconds=60, workers=8)
print(answer.ler, answer.kept)            # about 6.2e-9, and 22 % of the shots are kept
```

[docs/cultivation.md](docs/cultivation.md) compares protocols, shows how to write your own, and moves the state into a large code.

### For the command line and for AI agents

Everything also works without Python code. `scalerqec diagnose my.stim` tells why a circuit fails, and `scalerqec compare old.stim new.stim` whether a change helps, with a test that says so if the
difference may be chance. With `--json` the answers are for programs, and the exit codes for pipelines:

```bash
scalerqec check my.stim --code "surface_code(3)"                              # is it the right experiment?
scalerqec diagnose my.stim --save my.json --html my.html                      # why does it fail?
scalerqec report my.json --what-if "readout=0.5"                              # what would better hardware give?
scalerqec compare my.stim "decoder=correlated"                                # is this better?
scalerqec sweep "surface_code(d)" --sizes 3,5,7 --p 0.001 --noise SD6 --target 1e-12   # how large must the code be?
```

AI agents get the same as tools of an MCP server (`scalerqec serve`), and a skill that teaches them the workflow: measure, read the diagnosis, change the design, compare
(`scalerqec skill --install .claude/skills`). [docs/agents.md](docs/agents.md) shows how to connect Claude Code and other clients.

## Documentation
---

| Topic | Where |
|-------|-------|
| **Tutorials: thirteen chapters with pictures, and notebooks that reproduce published results** | [tutorials/README.md](tutorials/README.md) |
| Published logical error rates of some fifty papers, measured again | [docs/reproductions.md](docs/reproductions.md) |
| How ScaLER chooses a method, and how the choice was tested | [docs/automatic.md](docs/automatic.md) |
| Large codes and qLDPC codes: sizes, times, decoders, your own code | [docs/scale.md](docs/scale.md) |
| Rare events: what each method assumes, how to cross-check | [docs/rare_events.md](docs/rare_events.md) |
| The S-curve: what it is, and how far to trust an extrapolation | [docs/scurve.md](docs/scurve.md) |
| Code families, noise models of your own, thresholds, and how to check an experiment | [docs/codes.md](docs/codes.md) |
| Measuring checks with flags, cat states or encoded blocks, your own gadgets, and post-selection | [docs/schemes.md](docs/schemes.md) |
| Logical operations: gates, lattice surgery, factories, and what is proved about them | [docs/logical.md](docs/logical.md) |
| Magic state cultivation: protocols, your own, and the way into a large code | [docs/cultivation.md](docs/cultivation.md) |
| Why a circuit fails: the diagnosis and its pages | [docs/diagnosis.md](docs/diagnosis.md) |
| The command line, the MCP server and the skill for AI agents | [docs/agents.md](docs/agents.md) |
| StabIR: codes, syndrome extraction and circuits | [docs/qstabir_noise_and_schemes.md](docs/qstabir_noise_and_schemes.md) |
| Noise models: exact rules and examples | [docs/noise_models.md](docs/noise_models.md) |
| Polynomials P_L(p) with a certified error | [docs/general_noise_usage.md](docs/general_noise_usage.md) |
| Leakage and Clifford + T | [docs/leakage.md](docs/leakage.md) |
| How the sampler works | [QEPG/engine/README.md](QEPG/engine/README.md) |
| What is proved, and how to check it | [verified/README.md](verified/README.md) |
| API reference | https://yezhuoyang.github.io/ScaLERQEC/ |

The API reference is built with Sphinx: `python -m sphinx.cmd.build -b html docs/source docs`.

## More features
---

### 1. Define a QEC code with StabIR

StabIR is our stabilizer-level intermediate representation. You define the **code** (stabilizers, logical operators, measurement
scheme, rounds) independently of any noise model. It is compiled into a noiseless Stim circuit, and the noise is applied to that.

[The first tutorial](tutorials/basics/01_surface_code.ipynb) has a longer example. This is the [[3, 1, 3]] repetition code:

```python
from scalerqec import StabCode

code = StabCode(n=3, k=1, d=3)
code.add_stab("ZZI")              # stabilizer generators
code.add_stab("IZZ")
code.set_logical_Z(0, "ZZZ")      # logical Z operator
code.scheme = "Standard"          # or "Flag", "Shor", "Knill"
code.rounds = 2

code.construct_circuit()
print(code.stimcirc)              # a stim.Circuit
code.show_IR()
```

`show_IR()` prints the intermediate representation:

```
c0 = Prop[r=0, s=0] ZZI
d0 = Parity c0
c1 = Prop[r=0, s=1] IZZ
d1 = Parity c1
c2 = Prop[r=1, s=0] ZZI
d2 = Parity c0 c2
c3 = Prop[r=1, s=1] IZZ
d3 = Parity c1 c3
DataMeasure Z
d4 = Parity c2 m0 m1
d5 = Parity c3 m1 m2
o0 = Parity m0 m1 m2
```

Every method of this package takes the compiled circuit with noise on it:

```python
from scalerqec import SD6NoiseModel, rare

noisy = SD6NoiseModel(0.001).apply(code.stimcirc)
print(rare.ladder(rare.Experiment(noisy), seconds=5))
```

`code.basis = "X"` protects logical X instead of logical Z. `SurfaceCode(d)`, `RepetitionCode(d)`, `steaneCode()` and
`ShorCode()` in `scalerqec.QEC` are ready-made, and `circuit_distance(noisy)` counts how many faults it takes to cause a logical
error that no detector sees. [The guide to codes and circuits](docs/qstabir_noise_and_schemes.md) says which circuit each scheme
gives, and how many faults it survives.

### 2. ScaLER: failures sorted by the number of faults

Few faults are common, and nearly always harmless. Many faults are rare, and often fatal. `Scaler` measures how often a shot with n
faults fails, f(n), for every n that matters, and adds up:

logical error rate = sum over n of P(n faults) · f(n)

<p align="center">
  <img src="Figures/diagra.png" alt="diag" width="550"/>
</p>
<p align="center">
  <em>Figure 1: How f(n) is sampled: put n random faults into the circuit, see which detectors they flip, decode, and count the failures.</em>
</p>

```python
from scalerqec import Scaler

scaler = Scaler(time_budget=60)   # seconds
scaler.calculate_LER_from_file(
    "stimprograms/surface/surface7", pvalue=0.001, codedistance=7,
    figname="Figures/Surface7_ScaLER", titlename="Surface code, d = 7",
)
print(scaler.estimate.low, scaler.estimate.high)   # the 95 % interval
```

It prints:

```
LER = 9.229e-05, 95 % interval [9.212e-05, 9.247e-05]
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

| <img src="Figures/Surface7_ScaLERfinal.png" alt="log(0.5/f - 1) over the number of faults" width="400"/> | <img src="Figures/Surface7_ScaLERfinal_Scurve.png" alt="S-curve" width="400"/> |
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
  fails. [docs/scurve.md](docs/scurve.md) says how far such an extrapolation can be trusted.

#### Measure once, plot the logical error rate over p

The strength of the noise only changes how often n faults occur, not f(n). So one measurement is enough for a whole curve:

```python
import numpy as np
from scalerqec import LERProfile, Scaler

profile = Scaler(time_budget=60).profile_from_file(
    "stimprograms/surface/surface3", codedistance=3, decoder_reference_p=0.001,
)
profile.save("surface3-profile.json")

p = np.geomspace(1e-5, 0.02, 100)
curve = profile.curve(p)                 # curve.ler with its 95 % interval, curve.low to curve.high
ax = profile.plot(p)
ax.figure.savefig("ler-vs-p.pdf")

profile = LERProfile.load("surface3-profile.json")   # another day, without sampling
print(profile.evaluate(0.0005))
```

The decoder stays the one for `decoder_reference_p`. A profile of other noise, `profile_from_file(circuit, noise=SI1000NoiseModel(0.001))`,
takes `scale=0.1` instead of p: a factor for all rates of the noise. [The guide to profiles](docs/source/profiles.rst) has more.

#### Gate-dependent noise: one simulation, many p

In a real device every operation has its own error rate. If all rates are proportional to one number p, `LinearNoiseModel` gives the logical error rate for many p from one simulation. It decides itself how many shots it
needs, and its intervals are guaranteed: with the confidence that you ask for, all of them contain the truth. Here a one-qubit gate fails with probability p/5, a two-qubit gate with p, and a measurement with 5p:

```python
import stim
from scalerqec import LinearNoiseModel, NoiseModel
from scalerqec.decoding import Decoder

p = 0.001  # the reference: the circuit is written for this p
noise = NoiseModel(p, p_1q=p / 5, p_2q=p, p_meas=5 * p, p_reset=0)
circuit = noise.apply(stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3))

model = LinearNoiseModel(circuit, reference_p=p)
decoder = Decoder(model.circuit_at(1e-4))  # one decoder for all p: make it for the smallest
result = model.sample_until_accuracy(decoder, [1e-4, 3e-4, 1e-3], relative_error=0.1, confidence=0.99, max_seconds=60, seed=123)
print(result.status, "after", result.shots, "random shots")
for e in result.estimates:
    print(f"p = {e.p:g}: {e.ler:.3e}, between {e.lower:.3e} and {e.upper:.3e}")
```

```text
accuracy_met after 929 random shots
p = 0.0001: 1.138e-05, between 1.129e-05 and 1.150e-05
p = 0.0003: 1.013e-04, between 9.902e-05 and 1.043e-04
p = 0.001: 1.081e-03, between 1.008e-03 and 1.179e-03
```

`accuracy_met` means that with 99 % confidence all three estimates are within 10 % of the truth. If the time or the shots run out first, the status is `budget_exhausted`: the intervals still hold, but they are wider.

Keep the numbers, and plot them:

```python
import csv
import matplotlib.pyplot as plt
import numpy as np

with open("counts.csv", "w", newline="") as file:
    out = csv.writer(file)
    out.writerow(["K", "W", "shots", "failures"])  # random shots by number of faults and by Pauli weight
    out.writerows(result.joint_counts)

ps = np.geomspace(1e-4, 1e-3, 50)
plt.vlines([e.p for e in result.estimates], [e.lower for e in result.estimates], [e.upper for e in result.estimates], label="99 % intervals")
plt.loglog(ps, [e.ler for e in result.curve(ps)], label="estimate from the same shots")
plt.xlabel("p")
plt.ylabel("logical error rate")
plt.legend()
plt.savefig("ler.png")

if result.converged:
    polynomial = result.to_polynomial()    # the estimate as a polynomial in p
    polynomial.save("ler_polynomial.npz")  # LERPolynomial.load reads it
    low, high = polynomial.covered[-1]
    print(f"p = 0.0005: {polynomial(5e-4):.3e}. The shots determine the polynomial for p from {low:.1g} to {high:.1g}")
```

```text
p = 0.0005: 2.782e-04. The shots determine the polynomial for p from 1e-12 to 0.006
```

The intervals hold for the p that you asked for. Between them the curve has standard errors only, and where the shots say too little the polynomial refuses to answer (`polynomial.covered`).

Any Stim circuit with Pauli noise will do. For codes of this package, use `LinearNoiseModel.from_stabcode(code)`. At low p, codes of distance 7 and more need too many shots; use the methods for
rare events there. More: [guide](docs/general_noise_usage.md), [another example](docs/gate_scaled_noise_example.md), [what is guaranteed, with proof](docs/accuracy_control.md), [comparison with exact answers](docs/general_noise_validation.md).

### 3. ScaLER for LDPC codes

If PyMatching does not suit a circuit, `Scaler` takes the BP+OSD decoder of this package by itself:

```python
from scalerqec import Scaler, SIDNoiseModel
from scalerqec.QEC import bicycle_code

circuit = bicycle_code("[[72,12,6]]").memory(rounds=6, detectors="Z")   # the detectors of the Z checks only
scaler = Scaler(time_budget=60)
scaler.calculate_LER_from_file(
    circuit, noise=SIDNoiseModel(0.001),
    figname="BBCode", titlename="BB code [[72, 12, 6]]",
)
```

```
LER = 1.858e-04, 95 % interval [1.76e-04, 1.97e-04]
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
* Larger codes, and codes of your own: [docs/scale.md](docs/scale.md).

### 4. Monte Carlo LER estimation

`MonteLERcalc` counts failures until it has seen `MIN_NUM_LE_EVENT` of them, or until a budget is used up:

```python
from scalerqec.Monte import MonteLERcalc

mc = MonteLERcalc(time_budget=30, samplebudget=500_000)

# A circuit file without noise, with uniform depolarizing noise (SIDNoiseModel)
mc.calculate_LER_from_file(None, "stimprograms/surface/surface5", pvalue=0.001)

# A circuit with the noise that is written in it, any noise that Stim knows
mc.calculate_LER_from_stim_circuit(noisy)      # the repetition code from above

# A StabCode with any noise model
mc.calculate_LER_from_StabCode(code, SD6NoiseModel(0.001))

print(mc.estimate)                # the last result with its 95 % interval
```

Each call prints a summary such as

```
Monte Carlo of SIDNoiseModel, p = 0.001, decoder PyMatching: one run up to 20 logical errors or 500000 shots or 30 s
  LER = 7.243e-04, 95 % interval [4.66e-04, 1.13e-03]: 20 logical errors in 26235 shots, 0.1 s
```

For a code that matching cannot decode, use `MonteLDPC` (BP+OSD), or pass any decoder with
`decoder=...`: `"bposd"`, a sinter decoder, a function that builds one from a detector error model, or an object with a
`decode_batch` method.

### 5. Symbolic LER analysis (exact ground truth)

For small circuits, ScaLERQEC computes the logical error rate **exactly**, for any noise. If every noise channel has the same error
probability p, it is also available as a polynomial in p:

```python
from scalerqec.Symbolic import SymbolicLERcalc

sym = SymbolicLERcalc()
print(sym.calculate_LER_from_file("stimprograms/small/simple", pvalue=0.001))   # 0.00133244...
print(sym.polynomial())                                                         # -8*p**2/9 + 4*p/3
print(sym.evaluate_LER(0.01))
```

The limit is 22 output bits: observables, and detectors that the decoder uses. A distance-3 surface code with 2 rounds fits. The
number of faults is not limited.

### 6. Hotspot analysis: which faults cause the logical errors?

`HotspotAnalyzer` samples shots, decodes them with your decoder, and looks at the faults in the shots that failed. It reports how
often each fault site, and each kind of fault, was involved. The kinds are the four error types of QStab IR:

| Type | Name | Description |
|------|------|-------------|
| 0 | `data_qubit_error` | on a data qubit before the first CX gate of the circuit, or after the last CX gate of this qubit |
| I | `ghost_error` | on a data qubit in between. The CX gates that it has ahead, in this round or a later one, see the error, and it stays on the qubit |
| II | `hook_error` | on an ancilla with CX gates ahead: it can spread to data qubits |
| III | `measurement_error` | on an ancilla after its last CX gate |

```python
import pymatching
from scalerqec import SIDNoiseModel, qepg
from scalerqec.Analysis.hotspot import HotspotAnalyzer

noisy = SIDNoiseModel(0.01).apply(code.stimcirc)          # the repetition code from above
matcher = pymatching.Matching.from_detector_error_model(noisy.detector_error_model(decompose_errors=True))

graph = qepg.compile_QEPG(str(noisy))
circuit = qepg.CliffordCircuit()
circuit.compile_from_rewrited_stim_string(str(noisy))
labels = qepg.auto_label(circuit, 3)                      # qubits 0, 1 and 2 hold the data

analyzer = HotspotAnalyzer(graph, labels, decoder=matcher)
result = analyzer.analyze(num_shots=1_000_000)
analyzer.print_report(result)
```

The first part of the report:

```
==================================================================================================
  Hotspot Analysis  (1357 logical errors, LER = 0.001357, 1000000 shots)
==================================================================================================
  Category                  Count   P(fire)  P(fire|err)  P(err|fire)     Lift  95 % for P(fire|err)
  ------------------------- -----  --------  -----------  -----------  -------  --------------------
  ghost_error                   6    0.0585       0.8430       0.0195    14.41  0.8226 ... 0.8620
  data_qubit_error              5    0.0490       0.7038       0.0195    14.36  0.6787 ... 0.7280
  hook_error                    8    0.0773       0.0803       0.0014     1.04  0.0664 ... 0.0961
  measurement_error             4    0.0394       0.0354       0.0012     0.90  0.0262 ... 0.0466
```

The *lift* says how much more often a kind of fault occurs in the failing shots than in all shots. Here the errors on data qubits decide.

### 7. The error propagation graph (QEPG)

The QEPG (Quantum Error Propagation Graph) is a binary model of how errors propagate to flip detector outcomes.

<p align="center">
  <img src="Figures/prop.png" alt="QEPG" width="350"/>
</p>
<p align="center">
  <em>Figure 4: How ScaLERQEC compiles a circuit into a QEPG.</em>
</p>

The first C++ core, `scalerqec.qepg`, shows it directly. It shares no code with the sampling engine, and the tests compare the two.
It is exact but slower: use `scalerqec.sampling` to sample.

```python
from scalerqec import qepg

graph = qepg.compile_QEPG(open("stimprograms/surface/surface3").read())
faults = graph.faults(error_rate=0.001)           # every single fault: place, probability, flipped outputs
print(len(faults["probability"]), "faults at", graph.get_total_noise(), "places")

# Shots with exactly 3 and exactly 5 faults, and shots with random faults
detectors, observable = qepg.return_samples_many_weights_separate_obs_with_QEPG(graph, weight=[3, 5], shots=[1000, 1000])
detectors, observable = qepg.return_samples_Monte_separate_obs_with_QEPG(graph, error_rate=0.001, shot=1000)
```

## How it works
---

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

[QEPG/engine/README.md](QEPG/engine/README.md) has the details.

### What is proved, and what is only tested

Proved in [Lean 4](https://lean-lang.org), from its three standard axioms and with nothing left open. One theorem leads all the way
from Born's rule to the C code. Whatever you calculate from all shots of a run, every result has the probability that quantum
mechanics predicts for independent runs of the noisy circuit, up to the rounding error of the tables and what your calculation can
notice of the random number generator. Its steps:

| Step | What the theorems say |
|------|-----------------------|
| Circuit → faults | A checker accepts what the compiler has found in a circuit only if it is right: what an X and a Z error flip at every noise location, and what every wrong result flips. Here "right" means quantum mechanics: matrices, projections and Born's rule. It accepts all circuits in this repository, with SI1000 noise added. |
| Noise → rates | A noise channel equals independent faults with the rates that the compiler uses, or an exclusive group of faults, or a coin. All channels together give the outputs the law that quantum mechanics predicts, averaged over the faults. |
| Rates → shots | The shots of the algorithm have the law of the noise model, for short shots and with the window for long ones. |
| Random numbers → events | Rounding in the tables changes the law of 1024 shots by at most 1.2e-10 in total variation (surface code, d = 5, p = 0.001). If the random numbers were truly random, no test, whatever it computes, could tell the sampler from the noise model with an advantage of 1 % in a run of up to 3.8e13 shots. |
| C code | The inner loops, which Lean prints into `scaler_kernel.h`, stay inside their arrays, come to an end, and compute what the theorems above need. |
| Rare events | The methods for rare events get their faults and their shots from functions with the same proofs. The formulas of stratified sampling, of importance sampling (also from several laws at once) and of a whole sweep of the ladder are unbiased. |
| Post-selection | The exact sums over all faults, with which circuits are calculated in which detectors discard shots, give the share of the kept shots and their logical error rate as quantum mechanics predicts them, for every decoder. |
| Logical programs | What a circuit does to logical operators (its stabilizer flows) follows from its operations one after the other, and the flows of X and Z give that of Y. The program compares them for every circuit that it builds. |

Tested, but not proved: the printer and the C compiler; the C++ and Python around the inner loops, for example that the columns of
the fault table are the right combinations of these errors and have the rates of your noise model, and the programs of the methods
for rare events and exact sums; that Stim finds the right flows; the random number generator, whose numbers the theorems take to be random; the rounding of the rates to double
precision; the rules for leakage and for Clifford + T. The tests compare with exact enumeration, with Stim's forward
simulator fault by fault, with Clifft, and with the first C++ core, which shares no code with the engine. Hundreds of bugs were
planted to see whether the tests notice them.

`python verified/tools/certify.py CIRCUIT.stim` checks a circuit of your own: it runs the checker, calculates the table of faults and
rates a second time with a program that shares no code with the compiler, and compares shots bit for bit with the functions that the
theorems are about. [verified/README.md](verified/README.md) has the list of theorems, what each of them assumes, and the commands
that check them.

## Speed
---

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
  logical error rate comes faster only with fewer decoded shots, and for that there are the [methods for rare events](docs/rare_events.md).

`python benchmark/sampling_vs_stim.py` repeats the measurement on your computer.

## Project structure
---

```
QEPG/engine/         the sampling engine in C++ (scalerqec._engine); its inner loops are printed from Lean
QEPG/src/            the first C++ core (scalerqec.qepg), kept as an independent second implementation
verified/            Lean proofs, the checker for compiled circuits
src/scalerqec/
├── auto.py          logical_error_rate: chooses the method and checks the result
├── codes.py         code families, groups and circuits
├── thresholds.py    threshold: measures and fits it
├── equivalence.py   same_experiment and protects: is it the right circuit?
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

`stimprograms/small/` contains tiny circuits. [Code families](docs/codes.md) make circuits of any size.

## Roadmap
---

### Completed

- [x] Support installation via `pip install`
- [x] Higher-level, easier interface to generate QEC programs
- [x] Add cross-platform installation support (Windows, macOS, Linux)
- [x] Python interface to construct QEC circuits from stabilizers
- [x] Write full documentation (Sphinx)
- [x] Support LDPC codes and LDPC code decoders (BP+OSD, built into the engine)
- [x] CI/CD pipeline with GitHub Actions (lint, build, test on Linux/macOS/Windows)
- [x] Support toric codes, color codes, and BB LDPC codes
- [x] **Large codes**: surface codes up to d = 31; bicycle, color and product codes with a decoder that suits them
- [x] **Hotspot analysis** -- C++-accelerated noise attribution with pluggable decoders
- [x] **Pluggable decoders** -- all LER calculators accept user-provided decoders (pymatching, BPOSD, custom)
- [x] **Code families** in one line each, noise models from a few rules, and thresholds
- [x] **Verified sampling engine**, faster than Stim on one core and on many
- [x] **Any Pauli noise** -- SD6, SI1000, EM3, correlated and heralded errors, in all LER methods
- [x] **Rare events** -- several independent methods, and a cross-check between them
- [x] **Automatic choice** between Monte Carlo and the methods for rare events, for any input
- [x] **An S-curve with an interval**, fitted down to the smallest number of faults that can fail
- [x] **Leakage** and **Clifford + T** circuits
- [x] **Logical operations**: transversal gates, lattice surgery and any mixture of them, on every CSS code, with the proof that the circuit does what the program says
- [x] **Magic states**: factories with lattice surgery (15-to-1, 20-to-4, several levels), and cultivation with true T gates
- [x] **Measurement schemes**: flags, cat states, superdense pairs, Steane and Knill error correction, and gadgets of your own
- [x] **Post-selection** on any condition, with the share of the kept shots
- [x] **Diagnosis**: which noise, which place and which patterns of faults make a circuit fail, on interactive pages
- [x] **A command line, an MCP server and a skill** for AI agents
- [x] Mid-circuit measurements, classical feedback and Pauli measurements (MPP, MXX, MZZ) in all LER methods
- [x] Export of a `StabCode` to Qiskit

### In Progress

- [ ] **CUDA backend support**
  - [ ] Port the scatter kernel of the sampling engine to CUDA
  - [ ] Benchmark against Stim's SIMD sampler on large circuits (d >= 21)

### Planned

- [ ] **Qiskit compatibility**
  - [ ] Convert Qiskit `QuantumCircuit` to ScaLER `StabCode` or Stim circuit
  - [ ] Import noise models from Qiskit `NoiseModel` objects

- [ ] **Advanced noise models**
  - [ ] Decoherence noise (T1/T2 relaxation as Pauli channels)
  - [ ] A noise model for crosstalk between neighboring qubits (correlated errors in a circuit work already)
  - [ ] Leakage reduction units

- [ ] **More logical operations**
  - [ ] LDPC code switching protocols
  - [ ] Surgery through a region of any form
  - [ ] Gates and surgeries on T states, with corrections that depend on outcomes

- [ ] **Visualization**
  - [ ] Interactive QEPG graph visualization (networkx or D3.js)

- [ ] **Dynamic circuits**
  - [ ] Compatible with IBM dynamic circuit model

- [ ] **Static analysis pass**
  - [ ] Detect symmetries in the circuit structure
  - [ ] Exploit symmetry to reduce sampling cost

- [ ] **Pauli-measurement-based fault tolerance**
  - [ ] A `StabCode` scheme that measures the stabilizers with Pauli measurements instead of CNOT gates


## Planned languages: LogiQ and MagicQ
---

The two programs below show the design of languages of their own; neither runs today. What they describe can be written in Python with [`Program`](docs/logical.md), which does run: blocks of codes,
logical gates, surgeries, factories and post-selection. A smaller language, LogicQ, runs too: a text with logical gates on named blocks becomes such a program. And there is a compiler that turns
logical gates on code blocks into QStab IR. [src/scalerqec/QEC/README.md](src/scalerqec/QEC/README.md) has examples of both.

### LogiQ -- A high-level, fault-tolerant quantum programming language

LogiQ describes logical QEC blocks and Clifford+T operations. The language
example below illustrates the design; arbitrary adaptive programs do not yet
have a complete physical LER backend.

```text
# 1) Define a family of surface codes (sugar -> CSSCode core)
code surface(d: Int) as CellComplex over Z2 {

  cells {
    faces     F[x,y]  in 0..(d-2), 0..(d-2);
    edges_x   Ex[x,y] in 0..(d-2), 0..(d-1);
    edges_y   Ey[x,y] in 0..(d-1), 0..(d-2);
    vertices  V[x,y]  in 0..(d-1), 0..(d-1);
  }

  boundary {
    d2(F[x,y]) =
      Ex[x,y]   +
      Ey[x+1,y] +
      Ex[x,y+1] +
      Ey[x,y];

    d1(Ex[x,y]) = V[x,y]   + V[x+1,y];
    d1(Ey[x,y]) = V[x,y]   + V[x,y+1];
  }

  css {
    hx = matrix(d2);
    hz = transpose(matrix(d1));
  }
}

code five_qubit as StabilizerCode {

  # Number of physical qubits (optional if implied by generator length)
  n = 5;

  generators {
    S0 = "XZZXI";
    S1 = "IXZZX";
    S2 = "XIXZZ";
    S3 = "ZXIXZ";
  }

  logical_z {
    LZ0 = "ZZZZZ";
  }
}


surface q1 [n=40, k=1, d=5]   # First surface-code block (distance-5)
surface q2 [n=40, k=1, d=5]   # Second surface-code block (distance-5)
surface t0 [n=84, k=1, d=7]   # Magic-T ancilla block (distance-7)

q1[0] = LogicH q1[0]

t0 = Distill15to1_T[d=25]     # returns a magic_T handle (see MagicQ below)
InjectT q1[0], t0

q2[1] = LogicCNOT q1[0], q2[1]

c1 = LogicMeasure q1[0]
c2 = LogicMeasure q2[1]
```

### MagicQ -- A high level fault-tolerant quantum programming for dynamic protocol with Post-selection

MagicQ describes dynamic protocols such as magic-state factories and code
switching. Post-selection works for circuits today
(`logical_error_rate(..., postselect=[...])`); retry remains planned LER-backend work.

```text
protocol Distill15to1_T(surface f, int d):
  Repeat:

      # ---- X-type stabilizer checks ----
      c_x1 = LogicProp IIIIIIIXXXXXXXX
      c_x2 = LogicProp IIIXXXXIIIIXXXX
      c_x3 = LogicProp IXXIIXXIIXXIIXX
      c_x4 = LogicProp XIXIXIXIXIXIXIX

      # ---- Z-type stabilizer checks ----
      c_z1  = LogicProp IIIIIIIIZZZZZZZZ
      c_z2  = LogicProp IIIZZZZIIIIZZZZ
      c_z3  = LogicProp IZZIIZZIIZZIIZZ
      c_z4  = LogicProp ZIZIZIZIZIZIZIZ
      c_z12 = LogicProp IIIIIIIIIIZZZZ
      c_z13 = LogicProp IIIIIIIIZZIIIZZ
      c_z14 = LogicProp IIIIIIIIZIZIZIZ
      c_z23 = LogicProp IIIIIZZIIIIIIZZ
      c_z24 = LogicProp IIIIZIZIIIIIZIZ
      c_z34 = LogicProp IIZIIIZIIIZIIIZ

      Success = c_x1 == 0 && c_x2 == 0 && c_x3 == 0 && c_x4 == 0 &&
                c_z1 == 0 && c_z2 == 0 && c_z3 == 0 && c_z4 == 0 &&
                c_z12 == 0 && c_z13 == 0 && c_z14 == 0 &&
                c_z23 == 0 && c_z24 == 0 && c_z34 == 0
      Until Success

      return
```

## Development notes (for contributors)
---

### Build and test

```bash
pip install -e ".[ldpc]" pytest ruff       # again after every change in QEPG/
pytest tests -m "not examples"              # all tests. `-m examples` runs the notebooks and the published results, which takes an hour
ruff check src/scalerqec tests --select E9,F811,F821,F822,F823
```

`SCALERQEC_NATIVE=1 pip install -e .` compiles for the processor of this machine. It gains a few percent at most.

The C++ tests need no Python. CI runs them with sanitizers:

```bash
cmake -S QEPG -B build/native -DSCALERQEC_SANITIZE=address,undefined
cmake --build build/native
ctest --test-dir build/native --output-on-failure
```

### Proofs

`QEPG/engine/scaler_kernel.h` and `QEPG/engine/scaler_gates.h` are printed by Lean. To change them, change the Lean terms in
`verified/core`, prove them again and print them. [verified/README.md](verified/README.md) says how; Lean itself comes with
[elan](https://github.com/leanprover/elan).

## Citation
---

If you use ScaLERQEC in your research, please cite:

```bibtex
@article{Ye2026scalabletestingof,
      title={Scalable testing of quantum error correction},
      author={Ye, John Zhuoyang and Palsberg, Jens},
      journal={{Quantum}},
      volume={10},
      pages={2292},
      month=dec,
      year={2026},
      issn={2521-327X},
      doi={10.22331/q-2026-12-09-2292},
      url={https://doi.org/10.22331/q-2026-12-09-2292},
      eprint={2602.04921},
      archivePrefix={arXiv},
      primaryClass={quant-ph},
}
```
