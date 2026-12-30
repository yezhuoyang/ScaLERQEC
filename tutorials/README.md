# Tutorials

<p align="center"><img src="figures/course.svg" width="820"></p>

Two parts, all as Jupyter notebooks with their results stored, so you can read them here without running anything:

* **[The basics](#the-basics):** nineteen short chapters, each about one part of the package, with drawings and small examples.
* **[Repeat published results](#repeat-published-results):** each notebook takes a paper, explains its experiment, programs it, and compares the numbers with the published ones.

Every notebook ends with exercises. Their answers are there, too: click on "Answer" to open one.

To run a notebook without installing anything, click on "Open in Colab" at its top. (Colab does not show the drawings. Keep the page on GitHub open for them.) To run all of them on your own computer:

```bash
pip install "scalerqec[ldpc]" jupyter
git clone https://github.com/yezhuoyang/ScaLERQEC.git
jupyter lab ScaLERQEC/tutorials
```

Most notebooks begin with a line like `SECONDS = 10`. It is the time for every result: make it larger for smaller errors.

## The basics

| Chapter | What it is about | Main names | Time |
|---|---|---|---|
| 0. [One example, from paper to proof](basics/00_one_example.ipynb) | three qubits by hand and as programs with proofs, then five qubits, and the steps for your own case | `code`, `program`, `noise`, `decoder`, `theorem` | 1 min |
| 1. [From stabilizers to a logical error rate](basics/01_surface_code.ipynb) | the three-qubit code: its circuit, its detectors, and three ways to its logical error rate | `StabCode`, `NoiseModel`, `MonteLERcalc`, `SymbolicLERcalc` | 1 min |
| 2. [One call for the logical error rate](basics/02_one_call.ipynb) | any circuit in, one number with its error out | `logical_error_rate`, `CompiledDetectorSampler` | 1 min |
| 3. [Codes and their circuits](basics/03_codes_and_circuits.ipynb) | families of codes, codes of your own, memory and stability experiments, Floquet codes | `codes`, `CheckMatrices`, `MeasurementCode` | 1 min |
| 4. [Noise models](basics/04_noise.ipynb) | SD6, SI1000, EM3, your own rates and channels, and models that keep their promises | `SD6NoiseModel`, `CustomNoiseModel`, `noise` | 1 min |
| 5. [Decoders](basics/05_decoders.ipynb) | your own decoder and its specification, matching, BP+OSD, fair comparisons | `decoders`, `decoding` | 1 min |
| 6. [Rare failures](basics/06_rare_failures.ipynb) | rates far below 10⁻⁶, and methods that check each other | `rare`, `Scaler` | 2 min |
| 7. [Curves and thresholds](basics/07_curves_and_thresholds.ipynb) | a whole curve from one run, thresholds with errors, and the size that a target needs | `LERProfile`, `threshold`, `sweep`, `needed` | 3 min |
| 8. [Is it the right experiment?](basics/08_right_experiment.ipynb) | test a circuit, compare it with a published one, find what makes it fail | `protects`, `same_experiment`, `HotspotAnalyzer` | 1 min |
| 9. [Leakage, T gates and post-selection](basics/09_leakage_and_t_gates.ipynb) | what Stim cannot simulate, and shots that are thrown away | `leakage`, `postselect=` | 1 min |
| 10. [Exact rates and a planned accuracy](basics/10_exact_and_certified.ipynb) | no statistical error, or an accuracy that you name before, and polynomials to keep in a file | `SymbolicLERcalc`, `LERPolynomial`, `LinearNoiseModel` | 1 min |
| 11. [Logical operations](basics/11_logical_operations.ipynb) | gates, lattice surgery and a factory in a few lines, and what is proved about them | `Program`, `distill` | 1 min |
| 12. [Measuring checks, and discarding shots](basics/12_measuring_checks.ipynb) | flags, cat states, gadgets of your own, post-selection, a cultivated T state | `scheme=`, `postselect=`, `cultivate` | 1 min |
| 13. [Why does it fail?](basics/13_why_does_it_fail.ipynb) | the noise, the qubits and the patterns behind the failures, and honest comparisons | `diagnose`, `compare` | 1 min |
| 14. [Ask your own agent](basics/14_ask_your_agent.ipynb) | a conversation with an AI agent that programs this notebook, and how to check what it says | `%%ask` | 2 min |
| 15. [Circuits that decide](basics/15_dynamic_circuits.ipynb) | `if` and `while` on results: trying again, flags, a decoder in the loop, and why such a program fails | `@dynamic` | 1 min |
| 16. [Programs with proofs](basics/16_programs_with_proofs.ipynb) | circuits that say what they have to do, and a proof that they do it | `program`, `code` | 1 min |
| 17. [Read a proof, and change it](basics/17_read_a_proof.ipynb) | open, explain and shorten a proof, and see what is left of it after a change | `view`, `say`, `fold`, `changes` | 1 min |
| 18. [Programs as pictures](basics/18_programs_as_pictures.ipynb) | codes, noise, decoders and experiments as diagrams, and errors that you make with a click | `diagram` | 1 min |

**In a hurry?** Read chapter 2, then the one that names your problem.

## Repeat published results

Begin with the first one: it shows which five things you have to find in a paper, and how to decide whether two numbers agree. The others can be read in any order.
Plots that compare with a paper show the published numbers as open circles. Where a published point does not agree, the notebook says so and gives the reason, if we know it.

| Notebook | You learn | Papers | Time |
|---|---|---|---|
| 1. [The toric code, step by step](papers/01_toric_code.ipynb) | how to repeat a published number and a threshold | [quant-ph/0207088](https://arxiv.org/abs/quant-ph/0207088) | 3 min |
| **Circuits** | | | |
| 2. [The honeycomb code](papers/02_honeycomb_code.ipynb) | a code that measures only pairs of qubits, on three kinds of hardware | [2108.10457](https://arxiv.org/abs/2108.10457), [2202.11845](https://arxiv.org/abs/2202.11845) | 3 min |
| 3. [One surface code, three circuits](papers/03_surface_code_circuits.ipynb) | what a detecting region is, and what makes a circuit good | [2302.02192](https://arxiv.org/abs/2302.02192), [2206.12780](https://arxiv.org/abs/2206.12780) | 2 min |
| 4. [Stability](papers/04_stability.ipynb) | errors that run through time, and whether to reset ancillas | [2204.13834](https://arxiv.org/abs/2204.13834), [2408.00758](https://arxiv.org/abs/2408.00758) | 1 min |
| 9. [Error models as a tool](papers/09_error_models_as_a_tool.ipynb) | what a circuit can correct, before any simulation | [2407.13826](https://arxiv.org/abs/2407.13826) | 3 min |
| 10. [Biased noise](papers/10_biased_noise.ipynb) | the XZZX code, noise models of your own, belief matching | [2009.07851](https://arxiv.org/abs/2009.07851), [2203.04948](https://arxiv.org/abs/2203.04948) | 4 min |
| 15. [Codes measured in small pieces](papers/15_subsystem_and_floquet_codes.ipynb) | subsystem codes and Floquet codes from their measurements | [2010.09626](https://arxiv.org/abs/2010.09626), [2308.03750](https://arxiv.org/abs/2308.03750) | 1 min |
| **Many logical qubits in one block** | | | |
| 5. [Yoked surface codes](papers/05_yoked_codes.ipynb) | a code on top of codes | [2312.04522](https://arxiv.org/abs/2312.04522) | 3 min |
| 11. [Bicycle codes](papers/11_bicycle_codes.ipynb) | codes from two polynomials, and what the decoder does to a logical error rate | [2308.07915](https://arxiv.org/abs/2308.07915), [2406.18655](https://arxiv.org/abs/2406.18655), [2406.19151](https://arxiv.org/abs/2406.19151) | 4 min |
| 13. [Product codes](papers/13_product_codes.ipynb) | hypergraph products and lifted products, and how to be sure that it is the right code | [2308.08648](https://arxiv.org/abs/2308.08648), [2407.18490](https://arxiv.org/abs/2407.18490) | 3 min |
| 13b. [Mitten codes](papers/13b_mitten_codes.ipynb) | products over a group that does not commute | [2607.28795](https://arxiv.org/abs/2607.28795) | 5 min |
| **Decoders** | | | |
| 7. [Color codes](papers/07_color_codes.ipynb) | a decoder of your own in 50 lines | [2404.07482](https://arxiv.org/abs/2404.07482), [2312.08813](https://arxiv.org/abs/2312.08813) | 3 min |
| 12. [Sliding windows](papers/12_sliding_windows.ipynb) | decoding while the experiment is still running | [2403.18901](https://arxiv.org/abs/2403.18901) | 3 min |
| **Logical operations and magic states** | | | |
| 8. [Logical gates](papers/08_logical_gates.ipynb) | which experiments test a gate | [2302.07395](https://arxiv.org/abs/2302.07395), [2312.11605](https://arxiv.org/abs/2312.11605), [2403.03272](https://arxiv.org/abs/2403.03272) | 3 min |
| 16. [Lattice surgery](papers/16_lattice_surgery.ipynb) | measuring two logical qubits together, and faults that halve the distance | [2603.01628](https://arxiv.org/abs/2603.01628) | 5 min |
| 17. [Transversal gates](papers/17_transversal_gates.ipynb) | gates in every round, and a decoder for one observable at a time | [2505.13599](https://arxiv.org/abs/2505.13599) | 3 min |
| 18. [Magic state factories](papers/18_magic_state_factories.ipynb) | fifteen bad states in, one good state out | [1905.06903](https://arxiv.org/abs/1905.06903) | 1 min |
| 6. [Magic state cultivation](papers/06_magic_state_cultivation.ipynb) | experiments without a decoder that discard every suspicious shot | [2409.17595](https://arxiv.org/abs/2409.17595) | 1 min |
| 19. [Exact cultivation](papers/19_exact_cultivation.ipynb) | error rates without sampling, the decision after the escape, and true T gates | [2409.17595](https://arxiv.org/abs/2409.17595), [2609.18922](https://arxiv.org/abs/2609.18922) | 3 min |
| **Methods** | | | |
| 14. [Rare events](papers/14_rare_events.ipynb) | splitting, failure spectra, and how to check a number that nobody can count | [1308.6270](https://arxiv.org/abs/1308.6270), [2511.15177](https://arxiv.org/abs/2511.15177) | 4 min |

Notebooks 10, 11 and 13 need the extra `ldpc` of the package (it is in the `pip install` line above), and notebook 8 a connection to the internet.

More papers are in [reproductions/](../reproductions): one short script for each of them, without explanations. The page
[Published results](../docs/reproductions.md) has all their numbers.

## Change a notebook

The results in a notebook must belong to its code, and the tests check this. So run a notebook again after a change:

```bash
python tutorials/store.py 07_curves     # every notebook whose path contains the word
python tutorials/store.py -j 4          # all of them, four at a time
python tutorials/figures/basics.py      # the drawings of the basic chapters
pytest tests/test_tutorials.py -m "not examples"   # quick checks. Without -m, all cells and answers run, too
```
