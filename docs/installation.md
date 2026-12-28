# Installation

```bash
pip install scalerqec
```

From version 1.2.0 on there are ready-made packages, so that no compiler is needed, for Python 3.10 to 3.14 on

| System | Processors |
|--------|------------|
| Linux with glibc 2.28 or newer (Ubuntu 20.04, Debian 10, RHEL 8 and later) | x86-64; ARM, where pip compiles Stim, because Stim has no package for it |
| macOS 11 or newer | Apple silicon and Intel |
| Windows 10 or newer | x86-64 |

To see that it works, and which version you have:

```bash
scalerqec --version
scalerqec ler "surface_code(3)" --rounds 3 --noise SD6 --p 0.001
```

## Extras

| Extra | For |
|-------|-----|
| `pip install "scalerqec[ldpc]"` | the decoders of the packages `ldpc` and `stimbposd`, to compare with the BP+OSD that is built in |
| `pip install "scalerqec[qiskit]"` | export to Qiskit |
| `pip install "scalerqec[search]"` | the decoder [`decoders.search()`](decoders_reference.md#a-program-that-checks-each-answer), an exact search for errors that flip more than two detectors, and [checks that no other set of errors with this syndrome weighs less](decoders_reference.md#decoders-from-outside) in every shot |
| `pip install "scalerqec[proofs]"` | to look for [proofs of error rates](certify_reference.md#other-circuits) that the package has no record of |
| `pip install "scalerqec[mcp]"` | the MCP server for AI agents (Python 3.11 or newer) |

The proofs of decoders, and of the programs in the [documentation](language.md#with-and-without-lean), come with a record, so nothing more is needed to
use them. To check them on your computer, or to prove a decoder or a program of your own, install [Lean 4](https://lean-lang.org/install) and call `scalerqec lean`. It says what is there, what is missing and how large it is, and it
downloads nothing.

## From source

The newest features are in the repository, and the package on PyPI may lag behind:

```bash
git clone https://github.com/yezhuoyang/ScaLERQEC.git
cd ScaLERQEC
pip install .
```

This needs a compiler for C++20: Visual Studio 2022 Build Tools, the Xcode command-line tools, or a recent GCC or Clang.
There are no other C++ libraries to install. The proofs are not needed to use the package.

`SCALERQEC_NATIVE=1 pip install .` compiles for the processor of your computer. It gains a few percent at most.

To work on ScaLERQEC itself, see [CONTRIBUTING.md](../CONTRIBUTING.md).

## If something goes wrong

| What you see | What to do |
|---|---|
| pip starts a compiler and fails | your system or Python version has no ready-made package: use one from the table, or install a compiler |
| `RuntimeError: An attempt has been made to start a new process` with `workers=4` | on Windows and macOS a script that uses several processes needs `if __name__ == "__main__":` around its main part |
| another problem | [open an issue](https://github.com/yezhuoyang/ScaLERQEC/issues/new/choose) with the output of `scalerqec --version` and your system |
