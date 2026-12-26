<p align="center">
  <img src="Figures/logo.png" alt="ScaLERQEC" width="340"/>
</p>
<p align="center">
  <b>How often does your quantum error-correcting circuit fail, and why?</b><br>
  Logical error rates of any Stim circuit, also when it fails once in 10<sup>17</sup> shots.
</p>
<p align="center">
  <a href="https://pypi.org/project/scalerqec/"><img src="https://img.shields.io/pypi/v/scalerqec" alt="PyPI"></a>
  <a href="https://pypi.org/project/scalerqec/"><img src="https://img.shields.io/pypi/pyversions/scalerqec" alt="Python versions"></a>
  <a href="https://github.com/yezhuoyang/ScaLERQEC/actions/workflows/pr-validation.yml"><img src="https://github.com/yezhuoyang/ScaLERQEC/actions/workflows/pr-validation.yml/badge.svg?branch=main" alt="Tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
  <a href="https://doi.org/10.22331/q-2026-12-09-2292"><img src="https://img.shields.io/badge/paper-Quantum%2010%2C%202292-53257F" alt="Paper in Quantum"></a>
  <a href="https://colab.research.google.com/github/yezhuoyang/ScaLERQEC/blob/main/tutorials/basics/02_one_call.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
</p>
<p align="center">
  <a href="#install">Install</a> ·
  <a href="#start-in-30-seconds">Start</a> ·
  <a href="tutorials/README.md">Tutorials</a> ·
  <a href="https://yezhuoyang.github.io/ScaLERQEC/">Documentation</a> ·
  <a href="docs/reproductions.md">Published results, measured again</a> ·
  <a href="https://github.com/yezhuoyang/ScaLERQEC/discussions">Discussions</a>
</p>

---

A good code fails so rarely that nobody can wait for a failure. ScaLERQEC finds the logical error rate anyway: it looks for the failures instead of waiting for them, and
a second method checks the result.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/against_counting-dark.svg">
    <img src="docs/images/against_counting-light.svg" alt="Time to a 5 % error against the logical error rate, for surface codes from d = 3 to d = 31. Counting failures would take 600 million years for the largest code; ScaLERQEC takes a few minutes at most." width="860">
  </picture>
</p>
<p align="center"><sub>Surface codes with d rounds, p = 0.001, four processes on a desktop computer. The time for counting is calculated from the measured speed of sampling and decoding. <a href="benchmark/against_counting.py">Script</a></sub></p>

## Why ScaLERQEC

* **One call.** `logical_error_rate(circuit)` takes any [Stim](https://github.com/quantumlib/Stim) circuit with any noise, chooses the decoder and the method, gives an error bar, and checks itself.
* **Very small rates.** Six methods that work differently, from plain counting to following failures from strong to weak noise, and exact sums for small circuits. `cross_check` tests them against each other.
* **Not only surface codes.** Bicycle, product, color and Floquet codes, codes of your own, a fast BP+OSD decoder, or the decoder that you bring. SD6, SI1000, EM3 or noise from your own rules, leakage and T gates.
* **Logical operations, too.** Lattice surgery, transversal gates, magic state factories and cultivation are a few lines of Python, and the circuit is proved to do what the program says.
* **It tells you why.** Which noise matters, where on the chip, which patterns of faults, and what better hardware would give: as text, as JSON, and as an interactive page.
* **Fast, and verified.** On one core the sampler is 5 to 43 times faster than Stim built with AVX2 (median 16 over 35 circuits). Its inner loops are printed from Lean, [with proofs](verified/README.md) that they sample the noise model.
* **Ready for AI agents.** A command line with JSON, an MCP server, and a skill that teaches an agent to measure, read the diagnosis, and improve the design.

## Install

```bash
pip install scalerqec
```

Python 3.10 to 3.14 on Linux, macOS and Windows; no compiler is needed. [More about systems, extras and building from source](docs/installation.md)

## Start in 30 seconds

```python
import stim
from scalerqec import SI1000NoiseModel, logical_error_rate

circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=5, rounds=5)
print(logical_error_rate(circuit, noise=SI1000NoiseModel(1e-4)))
```

```text
LER = 5.266e-07, 95 % interval [5.17e-07, 5.41e-07]
  method: min_weight. Plain Monte Carlo would need about 2e+10 shots for this accuracy, 29 minutes here; min_weight took 0.9 s.
  check: Monte Carlo gives 2.07e-07 [2.5e-08, 7.5e-07] and min_weight 5.27e-07 (z = 1.4)
  check: the ladder gives 5.51e-07 [4.5e-07, 6.9e-07] and min_weight 5.27e-07 (z = -0.4)
  check: at 13.1 times the noise, Monte Carlo gives 0.00128 [0.0011, 0.0015] and the ladder 0.00118 (z = -0.8)
  noise: SI1000NoiseModel, p = 0.0001; decoder: PyMatching; 3 s
```

If plain counting is good enough in the time that you give, it is used, because it assumes nothing. Otherwise a short pilot run decides which method is best for your circuit.
[How the choice works, and how it was tested](docs/automatic.md)

## What you can do

### See why a circuit fails

```python
from scalerqec import SD6NoiseModel, codes, diagnose

report = diagnose(codes.surface_code(5).memory(rounds=5), noise=SD6NoiseModel(0.002), seconds=10)
report.save("report.html")      # or print(report), or just `report` in a notebook
```

<p align="center">
  <a href="docs/diagnosis.md"><img src="tutorials/figures/diagnosis_page.png" alt="The page of a report: an error budget with sliders, and a map of the qubits that shows where failures begin" width="860"/></a>
</p>

Move a slider to make one kind of noise weaker, and see at once what it would change. `compare({"A": ..., "B": ...})` does the same for two designs, and tests whether the difference can be chance.
[Read the page](docs/diagnosis.md)

### Take a code from the literature, or your own

```python
from scalerqec import CustomNoiseModel, codes, threshold

code = codes.bicycle_code("[[144,12,12]]")                   # also lifted products, color, toric and Floquet codes
noise = CustomNoiseModel(after={"two-qubit gate": "DEPOLARIZE2(0.002)", "reset": "FLIP(0.001)"},
                         before={"measurement": "FLIP(0.005)"}, idle="DEPOLARIZE1(0.0001)")
noisy = noise.apply(code.memory(rounds=12, common_readout=True))

def toric(d, p):
    return codes.toric_code(d).code_capacity(f"X_ERROR({p})", basis="Z")

print(threshold(toric, sizes=(5, 7, 9), ps=(0.05, 0.2), shots=5000))
```

[Families, noise models and thresholds](docs/codes.md)

### Test logical operations

```python
from scalerqec import Program, logical_error_rate

p = Program()
a, b = p.block(codes.surface_code(3)), p.block(codes.surface_code(3))
p.surgery("ZZ", a, b, rounds=3)           # lattice surgery measures the product of two logical operators
p.cx(a, b)                                # a transversal CNOT
p.idle(3)
print(p.flows())                          # what is tested: 'Z_q0*Z_q1 -> 1', the outcome of the surgery, and three more
print(logical_error_rate(p, noise=SD6NoiseModel(0.001), seconds=20).ler)
```

Detectors and observables are found for you. [Logical operations and factories](docs/logical.md) · [Magic state cultivation, with true T gates](docs/cultivation.md) ·
[Flags, Knill, Steane and gadgets of your own, with post-selection](docs/schemes.md)

### Work from the shell, or let an agent do it

```bash
scalerqec diagnose my.stim --html my.html                                     # why does it fail?
scalerqec compare my.stim "decoder=correlated"                                # is this better, or is it chance?
scalerqec sweep "surface_code(d)" --sizes 3,5,7 --p 0.001 --noise SD6 --target 1e-12   # how large must the code be?
scalerqec skill --install .claude/skills                                      # teaches an AI agent the workflow
```

Every command has `--json`. `scalerqec serve` is an MCP server. [For AI agents and pipelines](docs/agents.md)

## How far it goes

Memory experiments with d rounds at p = 0.001, one call each, on a desktop computer:

| Code | Noise | Logical error rate | Standard error | Time |
|---|---|---|---|---|
| surface code, d = 17 | SI1000 | 7.3e-9 | 5 % | 18 s, one thread |
| surface code, d = 25 | SI1000 | 2.3e-12 | 5 % | 4.2 minutes, 4 processes |
| surface code, d = 31 | uniform | 2.2e-17 | 4 % | 2.1 minutes, 4 processes |
| bicycle code [[144,12,12]] | uniform | 1.8e-8 | 24 % | 3.5 minutes, 4 processes |
| color code, d = 11 | uniform | 3.4e-6 | 20 % | 3.3 minutes, 4 processes |
| product code [[450,32,8]] | uniform | 7.5e-6 | 21 % | 3.5 minutes, 4 processes |

It is hardest where many patterns of faults fail and the decoder is slow: large qLDPC codes near their threshold get wide error bars in minutes, and need more time for narrow ones.
[More codes, noise and decoders, and what sets the limits](docs/scale.md)

## ScaLERQEC, Stim and sinter

ScaLERQEC stands on [Stim](https://github.com/quantumlib/Stim) and [PyMatching](https://github.com/oscarhiggott/PyMatching): their circuits, error models and decoders go straight in.

| | Stim | sinter | ScaLERQEC |
|---|---|---|---|
| Writes, reads and draws circuits | ● | | reads Stim's |
| Samples detectors | ● | ● | ● 5 to 43 times faster on one core |
| Counts failures with a decoder, on many cores | | ● | ● |
| Rates far below what counting can reach | | | ● |
| Checks a number with a second method | | | ● |
| Leakage and T gates | | | ● |
| Says why a circuit fails | the shortest error | | ● |
| A few thousand shots of a large circuit | ● is done first | | compiles first, for 2 ms to 0.2 s |
| Years in use | since 2021 | since 2022 | new: please report what surprises you |

[How the speed was measured](docs/speed.md)

## Can I trust the numbers?

Do not take our word for it:

* **Small numbers get a second opinion.** `logical_error_rate` compares with another method and tells you if they disagree, or if there was no time to compare. `rare.cross_check` runs all of them.
* **Published results come out again.** [1,601 logical error rates from 48 papers](docs/reproductions.md) are measured again, with the ratio and its error for each curve. Not every curve of these papers agrees yet, and the page says how many do not.
* **The sampler is proved.** One theorem in Lean leads from Born's rule to the C code of the inner loops. [What is proved, and what is only tested](docs/how_it_works.md#what-is-proved-and-what-is-only-tested)
* **The tests are independent.** More than 5,000 of them compare with exact sums, closed forms, Stim and Clifft, and cover 98 % of the lines, on three systems.
* **It says when it does not know.** Intervals become wide, and warnings name the reason.

If a number still looks wrong, [tell us](https://github.com/yezhuoyang/ScaLERQEC/issues/new/choose). Wrong numbers come first.

## Learn

| You want to | Read |
|---|---|
| start from zero | [the course](tutorials/README.md): thirteen short notebooks with pictures |
| repeat a paper, or learn how | [twenty notebooks about published results](tutorials/README.md#reproduce-published-results) |
| understand a rare-event method | [rare events](docs/rare_events.md), [the S-curve](docs/scurve.md) |
| know what works at which size | [large codes and qLDPC codes](docs/scale.md) |
| define codes, noise and circuits | [codes](docs/codes.md), [noise models](docs/noise_models.md), [StabCode and its intermediate representation](docs/qstabir_noise_and_schemes.md) |
| simulate leakage or T gates | [leakage and Clifford + T](docs/leakage.md) |
| get P<sub>L</sub>(p) as a polynomial | [general noise](docs/general_noise_usage.md), [exact values for small circuits](docs/toolbox.md) |
| look inside | [how it works](docs/how_it_works.md), [the engine](QEPG/engine/README.md), [the proofs](verified/README.md) |
| find a function | [API reference](https://yezhuoyang.github.io/ScaLERQEC/) |

## Take part

ScaLERQEC wants to become the place where the community measures and compares logical error rates. You can help today:

* **Ask or show something** in the [discussions](https://github.com/yezhuoyang/ScaLERQEC/discussions).
* **Report a number that looks wrong**, a crash, or a sentence that is hard to understand in the [issues](https://github.com/yezhuoyang/ScaLERQEC/issues/new/choose).
* **Add** a code family, a decoder, a noise model, or the results of your paper: [CONTRIBUTING.md](CONTRIBUTING.md) shows how. The [roadmap](docs/roadmap.md) has larger projects.

What changed is in the [changelog](CHANGELOG.md).

## Cite

If ScaLERQEC helps your research, please cite the paper:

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

ScaLERQEC is free software under the [MIT license](LICENSE).
