<p align="center">
  <img src="Figures/logo.png" alt="ScaLERQEC" width="480"/>
</p>
<h2 align="center">Scalable, faster, and reliable testing of quantum error correction circuits</h2>
<h3 align="center"><a href="#what-is-verified"><img src="Figures/verified.svg" alt="✅" width="44" align="middle"/></a>&nbsp; Verifiably correct: from Born's rule to the C code, the sampler is proved in Lean 4</h3>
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
  <a href="#what-is-verified">What is verified</a> ·
  <a href="#ai-native-ask-your-own-agent">For AI agents</a> ·
  <a href="tutorials/README.md">Tutorials</a> ·
  <a href="https://yezhuoyang.github.io/ScaLERQEC/">Documentation</a> ·
  <a href="docs/reproductions.md">Published results, measured again</a> ·
  <a href="https://github.com/yezhuoyang/ScaLERQEC/discussions">Discussions</a>
</p>

---

How often does your circuit fail, and why? A good code fails so rarely that nobody can wait for a failure. ScaLERQEC finds the logical error rate anyway, also when it is
10<sup>-17</sup>: it looks for the failures instead of waiting for them, and a second method checks the result.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/against_sinter-dark.svg">
    <img src="docs/images/against_sinter-light.svg" alt="Time to a 5 % error against the logical error rate, for surface codes from d = 3 to d = 31. Stim and sinter would count failures for 59 million years for the largest code; ScaLERQEC takes less than five minutes for each." width="860">
  </picture>
</p>
<p align="center"><sub>Surface codes with d rounds, p = 0.001, four processes on a desktop computer. The time of Stim + sinter is calculated from their measured speed. <a href="benchmark/against_sinter.py">Script</a></sub></p>

## Why ScaLERQEC

* **Verifiably correct.** Every result rests on random faults and shots. The way from quantum mechanics to the C code that draws them is proved in Lean. [What is verified, and what is not](#what-is-verified)
* **Programs with proofs.** Say what a code, a logical operation, a noise model or a decoder promises, and Lean proves it. Without a proof it does not run, unless you ask for it. [See it](#programs-with-proofs)
* **One call.** `logical_error_rate(circuit)` takes any [Stim](https://github.com/quantumlib/Stim) circuit with any noise, chooses the decoder and the method, gives an error bar, and checks itself.
* **Very small rates.** Six methods that work differently, from plain counting to following failures from strong to weak noise, and exact sums for small circuits. `cross_check` tests them against each other.
* **Not only surface codes.** Bicycle, product, color and Floquet codes, codes of your own, a fast BP+OSD decoder, or the decoder that you bring. SD6, SI1000, EM3 or noise from your own rules, leakage and T gates.
* **Logical operations, too.** Lattice surgery, transversal gates, magic state factories and cultivation are a few lines of Python, and every circuit is checked: it must do what the program says.
* **Feedback in the loop.** Circuits that decide with `if` and `while` on their own results: again until a check passes, more checks after a flag, or a gate that the decoder asks for in the middle of the circuit.
* **It tells you why.** Which noise matters, where on the chip, which patterns of faults, and what better hardware would give: as text, as JSON, and as an interactive page.
* **Fast.** On one core the sampler is 5 to 43 times faster than Stim built with AVX2 (median 16 over 35 circuits). With the same decoder, counting failures is 1.9 to 3.1 times faster than with Stim and sinter.
* **AI native.** Ask in plain words, right in your Jupyter notebook: your own Claude Code or Codex programs the cells, runs them, and explains what came out. [See how](#ai-native-ask-your-own-agent)

## What is verified

A logical error rate of 10<sup>-12</sup> cannot be checked by looking at it. So the part on which every result rests is proved in [Lean 4](https://lean-lang.org), a program that accepts a
proof only if every step follows from the axioms of mathematics.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/verified-dark.svg">
    <img src="docs/images/verified-light.svg" alt="Proved in Lean 4: the way from the noisy circuit to the faults, their rates, the shots and the C code of the inner loops. Also proved: what codes, logical operations, noise models and our own decoders promise. Tested, not proved: decoders from outside, logical error rates, the C++ and Python around the loops, and the random numbers." width="860">
  </picture>
</p>

**The main theorem.** Whatever you calculate from the shots of a run, every result has the probability that quantum mechanics predicts for the noisy circuit, up to the rounding error of the
tables (1.2 · 10<sup>-10</sup> for 1024 shots of the surface code with d = 5) and what your calculation can notice of the random number generator.

| Verified | What it means for you |
|---|---|
| ✅ What every error flips | A proved checker compares the compiled circuit with quantum mechanics: matrices, projections and Born's rule. Run it on your own circuit: `python verified/tools/certify.py my.stim` |
| ✅ The rates of the noise | Every noise channel is the same as the random faults that the sampler draws for it. |
| ✅ The shots | They have the law of the noise model, for short and for long circuits. The error is known and tiny. |
| ✅ The C code of the inner loops | Lean prints it. It stays inside its arrays, comes to an end, and computes what the theorems need. |
| ✅ The formulas for rare events | Stratified sampling, importance sampling and the ladder are unbiased, for every noise model and every decoder. |
| ✅ The sums for post-selection | They give the share of the kept shots and their logical error rate as quantum mechanics predicts them. |
| ✅ Codes, logical operations, noise models | What you write after `⊨` holds for the program that runs. The status says whether Lean has checked it, and for which sizes. |
| ✅ Our own decoders | What each one promises, for every graph that it takes, down to the machine code. `decoders.matching()` always finds a lightest correction. |

**Tested, not proved:** PyMatching and all other decoders from outside; how often a decoder fails, and so the logical error rates themselves; the C++ and Python around the inner loops; the C compiler; the random number generator; the rules for leakage and
T gates. For these there are more than 5,000 tests and 1,698 published results. [All theorems, and what each of them assumes](verified/README.md)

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

<p align="center">
  <img src="docs/images/one_call.gif" alt="A notebook: a few lines of Python are typed and run, and print the logical error rate of a surface code with distance 5, then with distance 17, with intervals and checks" width="860"/>
</p>
<p align="center"><sub>Recorded in JupyterLab. Only the waiting is cut short: the two cells took 5 s and 20 s.</sub></p>

If plain counting is good enough in the time that you give, it is used, because it assumes nothing. Otherwise a short pilot run decides which method is best for your circuit.
[How the choice works, and how it was tested](docs/automatic.md)

## What you can do

### Programs with proofs

Write after `⊨` what the program has to do. If it does something else, you see where, and for which results. If it is right, you can read its proof.

<p align="center">
  <img src="docs/images/logicalq.gif" alt="A notebook: the teleportation of a qubit is typed as a program with its specification, X(a) to X(b) and Z(a) to Z(b). One correction is missing, and the answer is NOT PROVED, for x = 0, z = 1: Z(a) becomes minus Z(b). With the correction, the proof appears line by line, with the rule of each step" width="860"/>
</p>
<p align="center"><sub>LogicalQ, the language of ScaLERQEC. Lean has checked this proof. The derivation is read from it, and Python checks every line again.</sub></p>

| You write | It can promise | In the library |
|---|---|---|
| [a code](docs/language.md#codes) | ⟦n, k, d⟧, its logical operators, the weight of its checks | surface, XZZX, toric and planar codes, for every size |
| [a program](docs/language.md) | what happens to every Pauli operator | rounds of checks and whole memories |
| [a noise model](docs/noise.md) | how large every probability is, and what is independent | SD6, SI1000 and the others |
| [a decoder](docs/decoders.md) | it always stops; its correction explains the syndrome; no other one weighs less | BP+OSD: the first; union-find: two; matching: all three |

You can also build all of them step by step in Python, as in Stim.

### See why a circuit fails

```python
from scalerqec import SD6NoiseModel, codes, diagnose

report = diagnose(codes.surface_code(5).memory(rounds=5), noise=SD6NoiseModel(0.002), seconds=10)
report.save("report.html")      # or print(report), or just `report` in a notebook
```

<p align="center">
  <img src="docs/images/diagnosis.gif" alt="A notebook: diagnose is typed and run, and the page of the report appears. A slider makes the CX gates better, the logical error rate falls at once, and a map shows where failures begin" width="860"/>
</p>
<p align="center"><sub>The report is the last line of the cell, so the page shows itself. The run took 6 s; only the waiting is cut short.</sub></p>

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

<p align="center">
  <img src="docs/images/threshold.gif" alt="A notebook: the family of toric codes is defined in two lines, threshold is run, and the page with the crossing curves appears" width="860"/>
</p>
<p align="center"><sub>The threshold of the toric code for bit flips, with its curves. The run took 13 s; only the waiting is cut short.</sub></p>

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

### Circuits that decide

**With `if` and `while`.** A circuit can use its own results: prepare a state again until its check passes, measure more after a flag, or let a decoder choose the next gate. You write Python's own `if` and `while` in a function
with `@dynamic`. ScaLERQEC follows the paths, and finds rare failures and their causes on all of them, as for every other circuit.

<p align="center">
  <img src="docs/images/dynamic.gif" alt="A notebook: a program with while is typed, which prepares a cat state again until its check passes. It is run and prints a logical error rate of 4.0e-5. Then diagnose is run, and its page shows the source with the lines that matter, and how often each question is answered with yes" width="860"/>
</p>

Stim applies a Pauli gate that depends on a result (`CX rec[-1] 3`), but it cannot repeat or leave out a part of a circuit. Here `c.decode(...)` even asks a decoder in the middle. The same works as text, with `IF` and `WHILE` in
Stim's language, on the command line and for your agent. [Dynamic circuits](docs/dynamic.md)

### AI native: ask your own agent

**In your notebook.** `pip install "scalerqec[notebook]"`, open JupyterLab, and click on **Ask**. Type a wish. Your own Claude Code or Codex writes real cells, runs them in your kernel, reads the results, and
answers in words. Your variables stay, every cell is yours to change, and the next question goes on from there.

<p align="center">
  <img src="docs/images/notebook_agent.gif" alt="A notebook in JupyterLab: Ask opens a bar, and somebody types: does lattice surgery between two distance-3 surface codes fail more often than waiting? Two cells appear and run, a page compares both, and Claude answers: 1.57 times as often, with intervals. The next question, what if the readout were twice as good, is answered in the same way" width="860"/>
</p>
<p align="center"><sub>Recorded in JupyterLab with Claude Code. Only the waiting is cut short: the two answers took 17 s and 20 s.</sub></p>

It is your agent, with your login, and it runs cells with your rights: it asks before a cell that uses the network, starts programs or changes files. Tested with Claude Code; Codex is connected as its documentation says, and not tested yet.
[How it works, and what it may do](docs/notebook_agent.md)

**In the window of your agent.** ScaLERQEC gives it the tools (an MCP server) and the knowledge (a skill with the workflow, the meaning of every number, and the common mistakes):

```bash
pip install "scalerqec[mcp]"
claude mcp add scalerqec -- scalerqec serve        # Claude Code
codex mcp add scalerqec -- scalerqec serve         # Codex
scalerqec skill --install .claude/skills           # the knowledge as a skill; without it, the server hands it out
```

> *Compare a lattice surgery between two surface codes with d = 3 and with d = 5, for SI1000 noise at p = 0.001. Which noise should we improve first?*

ScaLERQEC itself sends nothing anywhere; your agent talks to its own provider, as always. [For AI agents and pipelines](docs/agents.md)

### Work from the shell

```bash
scalerqec diagnose my.stim --html my.html                                     # why does it fail?
scalerqec compare my.stim "decoder=correlated"                                # is this better, or is it chance?
scalerqec sweep "surface_code(d)" --sizes 3,5,7 --p 0.001 --noise SD6 --target 1e-12   # how large must the code be?
```

Every command has `--json`, for scripts and pipelines. [The command line](docs/agents.md#the-command-line)

### Draw the curves of a paper, and see how large the code must be

```python
from scalerqec import SD6NoiseModel, codes, sweep

def memory(d, p):
    return codes.surface_code(d).memory(rounds=d)

curves = sweep(memory, sizes=(3, 5, 7, 9), ps=(5e-4, 1e-3, 2e-3, 4e-3), noise=SD6NoiseModel, target=1e-12, workers=4)
curves.save("curves.html")      # an interactive page; .plot() draws with matplotlib, and .json keeps the numbers
```

<p align="center">
  <img src="docs/images/curves.gif" alt="A notebook: sweep is typed and run for four distances and four strengths of the noise, and the page shows the curves, how fast larger codes get better, and the distance for a rate of 1e-12" width="860"/>
</p>
<p align="center"><sub>Every point gets the method that suits it: exact, counting, or a method for rare events. The run took 58 s; only the waiting is cut short.</sub></p>

[Diagnoses, comparisons and curves](docs/diagnosis.md)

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

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-dark.svg">
    <img src="docs/images/speed-light.svg" alt="Shots per second on one core for surface codes from d = 3 to d = 25. Drawing shots: ScaLERQEC is 27 to 65 times faster than Stim from PyPI. Drawing and decoding with the same decoder: 1.9 to 3.1 times faster than Stim and sinter." width="860">
  </picture>
</p>
<p align="center"><sub>The same circuits, the same decoder (PyMatching), one core, p = 0.001, and the same logical error rates within their errors. <a href="docs/speed.md">How it was measured</a> · <a href="benchmark/against_sinter.py">Script</a></sub></p>

| | Stim | sinter | ScaLERQEC |
|---|---|---|---|
| Writes, reads and draws circuits | ● | | reads Stim's |
| Samples detectors | ● | ● | ● 5 to 43 times faster on one core |
| Counts failures with a decoder, on many cores | | ● | ● 1.7 to 3.1 times faster with the same decoder |
| Rates far below what counting can reach | | | ● |
| Checks a number with a second method | | | ● |
| Leakage and T gates | | | ● |
| Circuits that decide with `if` and `while` | Pauli gates that depend on a result | | ● |
| Says why a circuit fails | the shortest error | | ● |
| A few thousand shots of a large circuit | ● is done first | | compiles first, for 2 ms to 0.2 s |
| Years in use | since 2021 | since 2022 | new: please report what surprises you |

[How the speed was measured](docs/speed.md)

## Can I trust the numbers?

Do not take our word for it:

* **Small numbers get a second opinion.** `logical_error_rate` compares with another method and tells you if they disagree, or if there was no time to compare. `rare.cross_check` runs all of them.
* **Published results come out again.** [1,698 numbers from 50 papers](docs/reproductions.md) are measured again, with the ratio and its error for each curve. [Every paper has a page with its curves and our points](https://yezhuoyang.github.io/ScaLERQEC/papers/). Not every curve of these papers agrees yet, and the pages say how many do not.
* **The sampler is proved.** One theorem in Lean leads from Born's rule to the C code of the inner loops. [What is verified](#what-is-verified)
* **The tests are independent.** More than 5,000 of them compare with exact sums, closed forms, Stim and Clifft, and cover 98 % of the lines, on three systems.
* **It says when it does not know.** Intervals become wide, and warnings name the reason.

If a number still looks wrong, [tell us](https://github.com/yezhuoyang/ScaLERQEC/issues/new/choose). Wrong numbers come first.

## Learn

| You want to | Read |
|---|---|
| start from zero | [the course](tutorials/README.md): fifteen short notebooks with pictures |
| repeat a paper, or learn how | [twenty notebooks about published results](tutorials/README.md#reproduce-published-results) |
| understand a rare-event method | [rare events](docs/rare_events.md), [the S-curve](docs/scurve.md) |
| claim a number, and have it confirmed or refuted | [claims](docs/claims.md) |
| know what works at which size | [large codes and qLDPC codes](docs/scale.md) |
| use measurement results in the circuit, with `if` and `while` | [dynamic circuits](docs/dynamic.md) |
| define codes, noise and circuits | [codes](docs/codes.md), [noise models](docs/noise_models.md) and [how to prove what they promise](docs/noise.md), [StabCode and its intermediate representation](docs/qstabir_noise_and_schemes.md) |
| write a circuit together with a proof that it does what it has to do | [LogicalQ](docs/language.md) |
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
