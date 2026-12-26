"""The compiled kernels of scaler_kernel.h against their semantics in Lean.

verified/core proves what the kernels compute as programs of a small language with an exact
semantics, and prints them as C. What is left for tests is that the header is what Lean prints
today, and that the compiled C does what the semantics says. For this, data/kernel_vectors.jsonl.gz
holds random small inputs with their results in the semantics, one per line: the output of `lake exe
emit --vectors 40` in verified/core. They were tried on 520 altered kernels, with one operator,
constant, variable or statement changed in each: only the 10 changes without any effect went
unnoticed.
"""

import gzip
import json
import pathlib
import shutil
import subprocess

import numpy as np
import pytest

from scalerqec import _engine

ROOT = pathlib.Path(__file__).resolve().parents[2]
CORE = ROOT / "verified" / "core"
VECTORS = pathlib.Path(__file__).with_name("data") / "kernel_vectors.jsonl.gz"
KERNELS = ["scatter", "draw", "sum", "dedupe", "apply", "weigh"]
WORD = 2**64 - 1


def vectors(name):
    with gzip.open(VECTORS, "rt", encoding="utf-8") as lines:
        found = [v for v in map(json.loads, lines) if v["fn"] == name]
    assert len(found) == 40
    return found


@pytest.mark.parametrize("name", KERNELS)
def test_compiled_kernels_do_what_lean_computes(name):
    for v in vectors(name):
        assert _engine.run_kernel(name, v["scalars"], v["arrays"]) == v["expect"], v


# ---- the same on larger inputs, where compilers use their unrolled and vectorised loops ----


def random_words(st):
    """xoshiro256++. Keeps its state in the list st."""
    while True:
        s0, s1, s2, s3 = st
        x = s0 + s3 & WORD
        word = (x << 23 | x >> 41) + s0 & WORD
        s2 ^= s0
        s3 ^= s1
        s1 ^= s2
        s0 ^= s3
        st[:] = s0, s1, s2 ^ st[1] << 17 & WORD, (s3 << 45 | s3 >> 19) & WORD
        yield word


def model(name, s, arrays):
    """What Model.lean says, written once more."""
    a = {key: list(value) for key, value in arrays.items()}

    def pick(tab, shift, word):
        slot = word >> shift
        return slot if (word & 2**40 - 1) < tab[slot] >> 24 else tab[slot] & 2**24 - 1

    def flip(row, c):
        for j in range(c * s["stride"], (c + 1) * s["stride"]):
            a["out"][row * s["words"] + a["wd"][j]] ^= a["mk"][j]

    if name in ("scatter", "draw"):
        words = random_words(a["st"])
    if name == "scatter":
        for _ in range(s["lo"] + pick(a["ctab"], s["cshift"], next(words))):
            word = next(words)
            flip(word >> 40 & s["smask"], pick(a["tab"], s["shift"], word))
    elif name == "draw":
        a["dst"] = [
            s["lo"] + pick(a["tab"], s["shift"], next(words)) & 2**32 - 1 for _ in range(s["n"])
        ]
    elif name == "sum":
        a["res"] = [sum(a["cnt"][: s["shots"]]) & WORD]
    else:
        e = 0
        for i in range(s["shots"]):
            events, seen = range(e, e + a["cnt"][i]), set()
            e += a["cnt"][i]
            if name == "weigh":
                a["res"][i] = sum(a["lw"][a["ev"][k]] for k in events) & WORD
            for k in events:
                if name == "apply":
                    flip(i, a["ev"][k])
                elif name == "dedupe":
                    g = a["grp"][a["ev"][k]]
                    a["stamp"][g] = s["epoch"] + i + 1 if g else 0
                    if g in seen:
                        a["ev"][k] = s["null"]
                    elif g:
                        seen.add(g)
    return a


def large(name, seed):
    """A call as the samplers make it, with their tables."""
    rng = np.random.default_rng(seed)
    columns, stride, words, shots, groups = 1500, int(rng.integers(1, 7)), 9, 1024, 700

    def u64(n):
        return rng.integers(0, WORD, n, np.uint64, endpoint=True).tolist()

    def below(end, n):
        return rng.integers(0, end, n).tolist()

    tab, shift, _ = _engine.alias_table(rng.exponential(size=columns))
    ctab, cshift, lo = _engine.poisson_table(3000)
    cnt = rng.poisson(2.5, shots).tolist()
    # one column more than the table: the empty one
    events, entries = sum(cnt), (columns + 1) * stride
    arrays = {
        "st": u64(4),
        "tab": tab.tolist(),
        "ctab": ctab.tolist(),
        "wd": below(words, entries),
        "mk": u64(entries),
        "out": u64(shots * words),
        "dst": below(2**32, events),
        "cnt": cnt,
        "ev": below(columns, events),
        "grp": below(groups + 1, columns),
        "stamp": below(5001, groups + 1),
        "lw": u64(columns),
        "res": u64(1 if name == "sum" else shots),
    }
    scalars = {
        "shift": shift,
        "cshift": cshift,
        "lo": lo,
        "smask": shots - 1,
        "words": words,
        "stride": stride,
        "shots": shots,
        "epoch": 5000,
        "null": columns,
        "n": events,
    }
    call = vectors(name)[0]
    return {key: scalars[key] for key in call["scalars"]}, {
        key: arrays[key] for key in call["arrays"]
    }


@pytest.mark.parametrize("name", KERNELS)
def test_larger_inputs(name):
    for v in vectors(name):
        assert model(name, v["scalars"], v["arrays"]) == v["expect"]
    for seed in range(3):
        scalars, arrays = large(name, seed)
        got, want = _engine.run_kernel(name, scalars, arrays), model(name, scalars, arrays)
        # pytest would take minutes to show how the lists differ
        wrong = [key for key in want if got[key] != want[key]]
        assert not wrong and any(want[key] != arrays[key] for key in want)


# ---- the tables ----


def check_table(slots, shift):
    """The condition `Table` of verified/core/ScalerCore/Spec.lean.

    Returns the possible outcomes and their weights.
    """
    assert 1 <= 64 - shift <= 23 and len(slots) == 2 ** (64 - shift)
    threshold, alias = slots >> np.uint64(24), (slots & np.uint64(2**24 - 1)).astype(np.int64)
    assert alias.max() < len(slots)
    weight = threshold.copy()
    np.add.at(weight, alias, np.uint64(2**40) - threshold)
    possible = np.union1d(np.flatnonzero(threshold), alias)
    np.testing.assert_array_equal(possible, np.flatnonzero(weight))
    return possible, weight


WEIGHTS = {
    "one": [1.0],
    "one, tiny": [5e-324],
    "zeros around": [0, 0, 1e300, 0],
    "extreme": [1e300, 1e-300, 0, 5e-324, 1],
    "all but one zero": np.eye(1, 3000, 1234)[0],
    "equal": np.ones(256),
    "full": np.arange(1, 4097),
    "one more": np.arange(4097),
    "wide": np.logspace(-300, 300, 700),
}


@pytest.mark.parametrize("case", WEIGHTS)
def test_alias_tables_give_exactly_the_outcomes_of_positive_weight(case):
    w = np.asarray(WEIGHTS[case], float)
    slots, shift, lo = _engine.alias_table(w)
    possible, weight = check_table(slots, shift)
    np.testing.assert_array_equal(possible, np.flatnonzero(w))
    assert lo == 0
    np.testing.assert_allclose(weight[: len(w)] / weight.sum(), w / w.sum(), rtol=0, atol=2.0**-40)


@pytest.mark.parametrize("mean", [0, 5e-324, 1e-18, 1e-3, 0.7, 1, 30.5, 1e3, 1e6, 1e9])
def test_poisson_tables(mean):
    slots, shift, lo = _engine.poisson_table(mean)
    possible, _ = check_table(slots, shift)
    assert 64 - shift >= 12 and lo <= mean and lo + possible.max() < 2**32


# ---- Lean ----


@pytest.fixture(scope="module")
def emit():
    if shutil.which("lake") is None or not (CORE / ".lake").exists():
        pytest.skip("this needs Lean and `lake build` in verified/core")

    def run(*args):
        return subprocess.run(
            ["lake", "exe", "emit", *args],
            cwd=CORE,
            check=True,
            capture_output=True,
            encoding="utf-8",
        ).stdout

    return run


def test_the_header_is_what_lean_prints(emit, tmp_path):
    emit(str(tmp_path / "kernel.h"))
    # Not read_bytes(): git may have changed the line ends of our copy.
    assert (tmp_path / "kernel.h").read_text() == (
        ROOT / "QEPG" / "engine" / "scaler_kernel.h"
    ).read_text()


def test_the_vectors_are_what_lean_computes(emit):
    with gzip.open(VECTORS, "rt", encoding="utf-8") as lines:
        assert emit("--vectors", "40") == lines.read()
