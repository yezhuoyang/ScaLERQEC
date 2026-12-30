# Contributing to ScaLERQEC

Thank you for your interest. Every kind of help is welcome: a bug report, a question, a better sentence in the docs, a
published number that you repeated, a new code family, a faster kernel.

| You want to … | Do this |
|---|---|
| ask how something works | open a [discussion](https://github.com/yezhuoyang/ScaLERQEC/discussions) |
| report a wrong number, a crash or a hang | open an [issue](https://github.com/yezhuoyang/ScaLERQEC/issues/new/choose); wrong numbers come first |
| propose a feature | open an issue before you write code, so that we can agree on the interface |
| fix something small | open a pull request |
| report a security problem | follow the [security policy](.github/SECURITY.md) |

Everyone who takes part follows the [code of conduct](CODE_OF_CONDUCT.md).

## Set up

You need Python 3.10 or newer and a compiler for C++20: Visual Studio 2022 Build Tools, the Xcode command-line tools, or a
recent GCC or Clang.

```bash
git clone https://github.com/yezhuoyang/ScaLERQEC.git
cd ScaLERQEC
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e ".[dev]"                              # again after every change in QEPG/
pre-commit install                                   # formats and checks every commit
```

`SCALERQEC_NATIVE=1 pip install -e .` compiles for the processor of your computer. It gains a few percent at most.

## Test

```bash
pytest tests/test_rare                    # the folder that belongs to your change
pytest tests -n auto -m "not examples"    # everything but the notebooks and the published results
pytest tests -n auto -m examples          # these, too: about an hour
```

The C++ tests need no Python. CI runs them with sanitizers:

```bash
cmake -S QEPG -B build/native -DSCALERQEC_SANITIZE=address,undefined
cmake --build build/native
ctest --test-dir build/native --output-on-failure
```

## What we expect of a change

**A number must be right, and its error bar honest.** This package is used for numbers in papers. So a change of a method
comes with a comparison against something that does not share its code: an exact value, Stim, a closed form, or another
method. If it changes an interval, show its coverage over at least 100 seeds.

* **A test that fails without your change.** Tests compare with known values, not with stored output. A test of a random
  number fails by chance in less than one run in a thousand, and has a fixed seed. A 95 % interval misses the truth in one of
  twenty runs: ask `tests.fair.covers(answer, truth)`, which allows twice its width, or count over many seeds.
* **Style is decided by tools.** `ruff format` and `ruff check` settle layout and imports, `mypy` checks the types. CI refuses what they
  refuse; `pre-commit run --all-files` and `mypy` show it before. `pyproject.toml` lists the modules whose types are not checked yet.
* **Public functions have type hints and a docstring** that says what goes in, what comes out, in which units, and which errors
  are raised. Bad arguments end in a `ValueError` or `TypeError` with one sentence that helps.
* **Compact, plain code.** No dead code and no options for later. Comments say why, not what.
* **Documentation in the same pull request**: the page in `docs/`, and one line in [CHANGELOG.md](CHANGELOG.md) if users notice the change.
  Examples in README.md and `docs/` are run by the tests.

A pull request does one thing. Its title says what changes for the user, with a tag in front: `[Fix]`, `[Feat]`, `[Perf]`, `[Docs]`, `[Test]`
or `[Refactor]`. All checks must pass, and one maintainer reviews it. If you used an AI tool, say so, and check every line yourself: you answer for it.

## Where things are

| Folder | What |
|---|---|
| `src/scalerqec/` | the Python package. `auto.py` holds `logical_error_rate`, `rare/` the methods for rare events, `QEC/` codes and circuits |
| `QEPG/engine/` | the sampling engine and the decoder in C++. [Its README](QEPG/engine/README.md) explains the algorithm |
| `QEPG/src/` | the first C++ core, kept as an independent second implementation for the tests |
| `verified/` | the Lean proofs. [Its README](verified/README.md) lists the theorems and what they assume |
| `src/scalerqec/written/` | our decoders as texts, and in `lean/` what is proved about them ([decoders.md](docs/decoders.md)) |
| `tests/` | the tests, in folders named as the parts of the package |
| `docs/`, `tutorials/`, `examples/` | the documentation site, the course, and short scripts |
| `reproductions/` | published logical error rates: their proofs, and what is measured |
| `benchmark/` | speed and accuracy measurements behind the numbers in the docs |

### If you change the inner loops

`QEPG/engine/scaler_kernel.h` and `scaler_gates.h` are printed by Lean. Do not edit them by hand. Change the Lean terms in `verified/core`, prove them again and
print them, as [verified/README.md](verified/README.md) describes. CI compares the files. Lean itself comes with [elan](https://github.com/leanprover/elan).

### If you change a decoder with a proof, or its Lean files

Run `scalerqec lean --build decoders`, and then `python verified/decoders/records.py`. Lean checks all of them again, and its answers are stored for people
who do not have Lean. A test fails if they do not belong to the files.

### If you change the theorems about logical error rates

The Lean files are in `src/scalerqec/certify/lean`. Run `scalerqec lean --build rates`, and then `python verified/rates/records.py SD6-d3`. Without a name it
proves all records of [the guide](docs/certify.md), which takes hours. `SCALERQEC_TEST_LEAN=1 pytest tests/test_certify` runs the tests that ask Lean.

### If you add a published result

`reproductions/` has one script for each paper. Copy a short one, put the published numbers with their source into
`reproductions/published/`, and run `python reproductions/run.py PAPER`. Choose the settings before you look at the comparison, and name every choice
that the paper leaves open. If the numbers do not agree, open a discussion: finding out why is as useful as a match.

## Versions and deprecation

Versions follow [semantic versioning](https://semver.org). Names that `import scalerqec` offers or that `docs/` describes are public. Before a public name is removed, it raises a
`DeprecationWarning` that says what to use, for at least one minor release. Names that begin with an underscore can change at any time. A bug fix may change
numbers; then CHANGELOG.md says which results to measure again.

We support the Python versions that are named in `pyproject.toml`, on Linux, macOS and Windows.

## Release

For maintainers: set the version in `pyproject.toml` and in `src/scalerqec/notebook/lab/package.json`, date the section in CHANGELOG.md, merge to `main` with all checks green, and publish a GitHub release with the tag `vX.Y.Z`.
The workflow *Build wheels and publish to PyPI* tests the source again, builds and tests all wheels, and uploads them.
